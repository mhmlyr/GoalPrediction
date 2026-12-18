"""Preprocessing pipeline and model definitions (Phase 3.1-3.2 and Phase 4)."""
import copy

import numpy as np
import torch
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common import feature_columns

EPS = 1e-7


def make_preprocessor(use_freeze_frame: bool) -> ColumnTransformer:
    """Fitted on the training split only by the caller.

    Numeric: median imputation (goalkeeper features are missing for 32 shots; the
    gk_found indicator keeps that information) + standardization.
    Binary: passed through. Categorical: one-hot, unseen categories ignored.
    """
    num, binary, cat = feature_columns(use_freeze_frame)
    return ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), num),
        ("bin", "passthrough", binary),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
    ])


# ---------------- Logistic Regression ----------------
LR_GRID = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]


def fit_logistic(Xtr, ytr, Xva, yva):
    best = None
    for C in LR_GRID:
        # L2-penalized, unweighted; alpha = 1/C (scikit-learn >= 1.10 naming)
        m = LogisticRegression(alpha=1.0 / C, max_iter=5000)
        m.fit(Xtr, ytr)
        ll = log_loss(yva, m.predict_proba(Xva)[:, 1])
        if best is None or ll < best[0]:
            best = (ll, C, m)
    return best[2], {"C": best[1], "val_log_loss": best[0]}


# ---------------- MLPs ----------------
ARCHS = {
    "MLP-A": {"hidden": [32], "dropout": 0.0},
    "MLP-B": {"hidden": [64, 32], "dropout": 0.0},
    "MLP-C": {"hidden": [64, 32], "dropout": 0.3},
}
# identical tuning budget for every MLP
MLP_GRID = [{"lr": lr, "batch_size": bs, "weight_decay": wd}
            for lr in (1e-3, 3e-3) for bs in (256, 1024) for wd in (0.0, 1e-4, 1e-3, 3e-3, 1e-2)]
MAX_EPOCHS = 300
PATIENCE = 20


class MLP(torch.nn.Module):
    def __init__(self, n_in, hidden, dropout):
        super().__init__()
        layers, prev = [], n_in
        for h in hidden:
            layers += [torch.nn.Linear(prev, h), torch.nn.ReLU()]
            if dropout > 0:
                layers.append(torch.nn.Dropout(dropout))
            prev = h
        layers.append(torch.nn.Linear(prev, 1))      # sigmoid applied in the loss / predict
        self.net = torch.nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def predict_mlp(model, X):
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(torch.as_tensor(X, dtype=torch.float32))).numpy()


def train_mlp(arch, hp, Xtr, ytr, Xva, yva, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = MLP(Xtr.shape[1], ARCHS[arch]["hidden"], ARCHS[arch]["dropout"])
    # Adam with weight_decay = L2 penalty on the weights
    opt = torch.optim.Adam(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    loss_fn = torch.nn.BCEWithLogitsLoss()
    Xt = torch.as_tensor(Xtr, dtype=torch.float32)
    yt = torch.tensor(np.asarray(ytr), dtype=torch.float32)
    gen = torch.Generator().manual_seed(seed)
    best_ll, best_state, best_epoch, wait = np.inf, None, 0, 0
    curve = {"train_loss": [], "val_loss": []}
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        perm = torch.randperm(len(Xt), generator=gen)
        tot = 0.0
        for i in range(0, len(Xt), hp["batch_size"]):
            idx = perm[i:i + hp["batch_size"]]
            opt.zero_grad()
            loss = loss_fn(model(Xt[idx]), yt[idx])
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        tr_ll = tot / len(Xt)
        va_ll = log_loss(yva, np.clip(predict_mlp(model, Xva), EPS, 1 - EPS), labels=[0, 1])
        curve["train_loss"].append(tr_ll)
        curve["val_loss"].append(va_ll)
        if va_ll < best_ll - 1e-6:
            best_ll, best_state, best_epoch, wait = va_ll, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return model, {"val_log_loss": best_ll, "best_epoch": best_epoch, "epochs_run": epoch}, curve


def tune_mlp(arch, Xtr, ytr, Xva, yva, seed):
    best = None
    for hp in MLP_GRID:
        model, info, curve = train_mlp(arch, hp, Xtr, ytr, Xva, yva, seed)
        if best is None or info["val_log_loss"] < best[1]["val_log_loss"]:
            best = (model, {**hp, **info}, curve)
    return best
