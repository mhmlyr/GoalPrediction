"""CNN on raw freeze-frames: image rendering, hybrid model and training loop.

Image: 40 x 40 cells of 1 yard in a shot-aligned frame. The ball is always at the same cell and
the centre of the goal is straight ahead, so `u` is the distance from the ball towards the goal
(-4 to 36) and `v` the sideways offset (-20 to 20). Channels:
  0 opposing goalkeeper, 1 opponents, 2 teammates   (a Gaussian blob of 1 yard per player)
  3 shooting cone (triangle ball - left post - right post)
The ball needs no channel because its cell never changes. Two constant coordinate channels
(u and v) are added inside the network, because the global pooling would otherwise lose
where a player stands.

Hybrid model: Conv blocks -> global average + max pooling -> concatenated with the tabular
features -> the same dense part as MLP-B (64, 32). So the only difference from MLP-B is the image.
"""
import copy

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import log_loss
from torch import nn

from common import DATA, SHOTS
from models import EPS, MAX_EPOCHS, PATIENCE

SIZE, U0, V0 = 40, -4.0, -20.0
CU = U0 + 0.5 + np.arange(SIZE)                   # cell centres
CV = V0 + 0.5 + np.arange(SIZE)
SIGMA = 1.0
CHANNEL_OF_ROLE = np.array([1, 2, 0])             # opponent, teammate, goalkeeper
IMAGES = DATA / "freeze_frame_images.npy"         # cache, not in git

# Smaller grid than the MLPs (4 instead of 20 configurations) because one CNN run takes minutes on
# a CPU. Without regularization the CNN overfits within a few epochs (seen on the validation
# loss), so the grid covers the two regularizers of the MLP experiments: dropout (0.3 as in MLP-C)
# and weight decay (1e-3, the value most MLPs selected). Learning rate and batch size are fixed.
CNN_GRID = [{"lr": 1e-3, "batch_size": 256, "weight_decay": wd, "dropout": dr}
            for dr in (0.0, 0.3) for wd in (0.0, 1e-3)]


def to_shot_frame(points, ball):
    """Pitch coordinates -> (u, v) of the shot-aligned frame."""
    d = np.array([120.0, 40.0]) - ball
    d = d / np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-9)
    r = points - ball
    return np.stack([(r * d).sum(-1), r[..., 1] * d[..., 0] - r[..., 0] * d[..., 1]], -1)


def render(ball, shot, xy, role):
    """uint8 images (n, 4, 40, 40) for n shots; shot/xy/role describe the players."""
    ball = np.asarray(ball, float)
    n = len(ball)
    img = np.zeros((n, 4, SIZE, SIZE), np.float32)
    uv = to_shot_frame(np.asarray(xy, float), ball[shot])
    gu = np.exp(-0.5 * ((uv[:, :1] - CU) / SIGMA) ** 2)
    gv = np.exp(-0.5 * ((uv[:, 1:] - CV) / SIGMA) ** 2)
    ch = CHANNEL_OF_ROLE[role]
    for s in range(0, len(shot), 50_000):
        k = slice(s, s + 50_000)
        blobs = (gu[k, :, None] * gv[k, None, :]).astype(np.float32)
        np.maximum.at(img, (shot[k], ch[k]), blobs)
    # cone: cell centre inside the triangle ball - posts
    left = to_shot_frame(np.broadcast_to([120.0, 36.0], (n, 2)), ball)
    right = to_shot_frame(np.broadcast_to([120.0, 44.0], (n, 2)), ball)
    U, V = np.meshgrid(CU, CV, indexing="ij")

    def side(a, b):                               # sign of the cross product, per shot and cell
        return ((b[:, 0] - a[:, 0])[:, None, None] * (V - a[:, 1][:, None, None])
                - (b[:, 1] - a[:, 1])[:, None, None] * (U - a[:, 0][:, None, None]))
    zero = np.zeros((n, 2))
    s1, s2, s3 = side(zero, left), side(left, right), side(right, zero)
    img[:, 3] = ((s1 >= 0) & (s2 >= 0) & (s3 >= 0)) | ((s1 <= 0) & (s2 <= 0) & (s3 <= 0))
    return np.round(img * 255).astype(np.uint8)


def load_images():
    """Images in the row order of data/shots.csv (rendered once, then memory-mapped)."""
    if not IMAGES.exists():
        ff = np.load(DATA / "freeze_frames.npz")
        ball = pd.read_csv(SHOTS, usecols=["x", "y"]).to_numpy()
        np.save(IMAGES, render(ball, ff["shot"], ff["xy"], ff["role"]))
    return np.load(IMAGES, mmap_mode="r")


class HybridCNN(nn.Module):
    def __init__(self, n_tab, dropout=0.0):
        super().__init__()
        u = torch.linspace(-1, 1, SIZE).view(1, 1, SIZE, 1).expand(1, 1, SIZE, SIZE)
        self.register_buffer("coords", torch.cat([u, u.transpose(2, 3)], 1).clone())
        # 40 x 40 -> 20 x 20 -> 10 x 10 -> 10 x 10
        self.conv = nn.Sequential(
            nn.Conv2d(6, 16, 5, stride=2, padding=2, bias=False), nn.BatchNorm2d(16), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU())
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * 32 + n_tab, 64), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(64, 32), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(32, 1))

    def forward(self, img, tab):
        x = torch.cat([img.float() / 255, self.coords.expand(len(img), -1, -1, -1)], 1)
        x = self.conv(x.contiguous(memory_format=torch.channels_last))
        return self.head(torch.cat([x.mean((2, 3)), x.amax((2, 3)), tab], 1)).squeeze(-1)


def predict_cnn(model, img, X):
    model.eval()
    X = torch.as_tensor(X, dtype=torch.float32)
    with torch.no_grad():
        return torch.cat([torch.sigmoid(model(img[i:i + 1024], X[i:i + 1024]))
                          for i in range(0, len(X), 1024)]).numpy()


def train_cnn(hp, Itr, Xtr, ytr, Iva, Xva, yva, seed, max_epochs=MAX_EPOCHS):
    """Same loop as models.train_mlp: BCE, Adam, early stopping on validation log loss."""
    torch.manual_seed(seed)
    model = HybridCNN(Xtr.shape[1], hp["dropout"]).to(memory_format=torch.channels_last)
    opt = torch.optim.Adam(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    loss_fn = nn.BCEWithLogitsLoss()
    Xt = torch.as_tensor(Xtr, dtype=torch.float32)
    yt = torch.tensor(np.asarray(ytr), dtype=torch.float32)
    gen = torch.Generator().manual_seed(seed)
    best_ll, best_state, best_epoch, wait = np.inf, None, 0, 0
    curve = {"train_loss": [], "val_loss": []}
    for epoch in range(1, max_epochs + 1):
        model.train()
        tot = 0.0
        for idx in torch.randperm(len(Xt), generator=gen).split(hp["batch_size"]):
            opt.zero_grad()
            loss = loss_fn(model(Itr[idx], Xt[idx]), yt[idx])
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        va_ll = log_loss(yva, np.clip(predict_cnn(model, Iva, Xva), EPS, 1 - EPS), labels=[0, 1])
        curve["train_loss"].append(tot / len(Xt))
        curve["val_loss"].append(va_ll)
        if va_ll < best_ll - 1e-6:
            best_ll, best_state, best_epoch, wait = va_ll, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return model, {"val_log_loss": best_ll, "best_epoch": best_epoch, "epochs_run": epoch}, curve
