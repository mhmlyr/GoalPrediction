"""CNN experiment, external test: final CNNs trained on all league data, evaluated once on the
6 tournaments. Same protocol as src/external_test.py (same 85/15 league split for early stopping,
most frequently selected configuration). Run src/train_cnn.py and src/external_test.py first.

Outputs: outputs/eval/external_cnn_*.csv and outputs/models/final/<variant>.pt (used by the GUI).
"""
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch

from cnn import load_images, predict_cnn, train_cnn
from common import OUT, load_shots
from metrics import bootstrap_diff, score
from models import make_preprocessor
from train_cnn import VARIANTS

FINAL_SEED = 2026
final = OUT / "models" / "final"
ev = OUT / "eval"


def pick(hp, variant):
    votes, losses = defaultdict(int), defaultdict(list)
    for s in hp:
        k = tuple(hp[s][variant][x] for x in ("lr", "batch_size", "weight_decay", "dropout"))
        votes[k] += 1
        losses[k].append(hp[s][variant]["val_log_loss"])
    best = max(votes, key=lambda k: (votes[k], -np.mean(losses[k])))
    return dict(zip(("lr", "batch_size", "weight_decay", "dropout"), best)), votes[best]


def fit(variant):
    torch.set_num_threads(4)
    df = load_shots()
    league = (df.subset == "league").to_numpy()
    rng = np.random.default_rng(FINAL_SEED)                         # as in external_test.py
    matches = rng.permutation(np.sort(df.match_id[league].unique()))
    val = df.match_id.isin(set(matches[: int(round(0.15 * len(matches)))])).to_numpy()
    images = load_images()
    pre = make_preprocessor(VARIANTS[variant]).fit(df[league & ~val])
    data = [(torch.from_numpy(images[np.flatnonzero(m)]), pre.transform(df[m]).astype(np.float32),
             df.is_goal[m].to_numpy()) for m in (league & ~val, league & val, ~league)]
    h, votes = pick(json.load(open(OUT / "models" / "cnn" / "hparams.json")), variant)
    model, info, _ = train_cnn(h, *data[0], *data[1], FINAL_SEED)
    torch.save({"pre": pre, "state": model.state_dict()}, final / f"{variant}.pt")
    return variant, {**h, "votes": votes, **info}, predict_cnn(model, *data[2][:2])


if __name__ == "__main__":
    final.mkdir(exist_ok=True)
    preds = pd.read_csv(OUT / "models" / "external_preds.csv")
    chosen = {}
    with ProcessPoolExecutor(max_workers=2) as ex:
        for v, info, p in ex.map(fit, VARIANTS):
            preds[v], chosen[v] = p, info
    preds[["match_id", "is_goal", *VARIANTS]].to_csv(OUT / "models" / "cnn" / "external_preds.csv", index=False)
    json.dump(chosen, open(ev / "external_cnn_hparams.json", "w"), indent=2, default=float)
    bref = score(preds.is_goal, preds.Constant)["brier"]
    models = ["LogReg", "MLP-A", "MLP-B", "MLP-C", *VARIANTS, "StatsBomb xG"]
    res = pd.DataFrame({m: score(preds.is_goal, preds[m], bref) for m in models}).T
    res.round(4).to_csv(ev / "external_cnn_metrics.csv")
    boot = [{"A": a, "B": b, "metric": metric, **v}
            for a, b in [("CNN-full", "LogReg"), ("CNN-full", "MLP-B"), ("CNN-base", "MLP-B"),
                         ("CNN-full", "CNN-base"), ("CNN-full", "StatsBomb xG")]
            for metric, v in bootstrap_diff(preds, a, b, seed=FINAL_SEED).items()]
    pd.DataFrame(boot).to_csv(ev / "external_cnn_bootstrap.csv", index=False)
    print(res.round(4).to_string(), "\n")
    print(pd.DataFrame(boot).round(5).to_string(), "\n", json.dumps(chosen, indent=1, default=float))
