"""Phase 5.5: final models trained on all league data, evaluated once on the 6 tournaments.

Hyper-parameters: for each model, the configuration selected most often across the 5 splits
(ties broken by mean validation log loss). League matches are split once (85/15, grouped by
match) so the MLPs still have a validation set for early stopping. Tournaments are never
used for training, tuning or early stopping.

The fitted models are also saved to outputs/models/final/tabular.pt for the GUI (src/export_gui.py).
"""
import json
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression

from common import OUT, load_shots
from metrics import binned_calibration, bootstrap_diff, score
from models import ARCHS, make_preprocessor, predict_mlp, train_mlp

torch.set_num_threads(4)
FINAL_SEED = 2026
ev = OUT / "eval"
ev.mkdir(parents=True, exist_ok=True)
hp = json.load(open(OUT / "models" / "full" / "hparams.json"))


def pick(model, keys):
    votes, losses = defaultdict(int), defaultdict(list)
    for s in hp:
        k = tuple(hp[s][model][x] for x in keys)
        votes[k] += 1
        losses[k].append(hp[s][model]["val_log_loss"])
    best = max(votes, key=lambda k: (votes[k], -np.mean(losses[k])))
    return dict(zip(keys, best)), votes[best]


df = load_shots()
lg = df[df.subset == "league"]
ext = df[df.subset == "external"].reset_index(drop=True)
rng = np.random.default_rng(FINAL_SEED)
matches = rng.permutation(np.sort(lg.match_id.unique()))
val_m = set(matches[: int(round(0.15 * len(matches)))])
tr, va = lg[~lg.match_id.isin(val_m)], lg[lg.match_id.isin(val_m)]
pre = make_preprocessor(True).fit(tr)
Xtr, Xva, Xex = (pre.transform(x).astype(np.float32) for x in (tr, va, ext))
ytr, yva = tr.is_goal.to_numpy(), va.is_goal.to_numpy()

preds = ext[["match_id", "competition", "season", "is_goal", "statsbomb_xg", "dist_bin", "angle_bin"]].copy()
preds["Constant"] = ytr.mean()
chosen = {}
c, votes = pick("LogReg", ["C"])
lr = LogisticRegression(alpha=1.0 / c["C"], max_iter=5000).fit(Xtr, ytr)
preds["LogReg"] = lr.predict_proba(Xex)[:, 1]
chosen["LogReg"] = {**c, "votes": votes}
states = {}
for arch in ARCHS:
    h, votes = pick(arch, ["lr", "batch_size", "weight_decay"])
    model, info, _ = train_mlp(arch, h, Xtr, ytr, Xva, yva, FINAL_SEED)
    preds[arch] = predict_mlp(model, Xex)
    chosen[arch] = {**h, "votes": votes, **info}
    states[arch] = model.state_dict()
(OUT / "models" / "final").mkdir(exist_ok=True)
torch.save({"pre": pre, "logreg": lr, "mlps": states}, OUT / "models" / "final" / "tabular.pt")
preds["StatsBomb xG"] = preds["statsbomb_xg"]
preds.to_csv(OUT / "models" / "external_preds.csv", index=False)
json.dump(chosen, open(ev / "external_final_hparams.json", "w"), indent=2, default=float)

models = ["Constant", "LogReg", "MLP-A", "MLP-B", "MLP-C", "StatsBomb xG"]
bref = score(preds.is_goal, preds.Constant)["brier"]
res = pd.DataFrame({m: score(preds.is_goal, preds[m], bref) for m in models}).T
res.round(4).to_csv(ev / "external_metrics.csv")
print("=== External test (6 tournaments, 7,508 shots) ===")
print(res.round(4).to_string())

per_comp = []
for (comp, season), d in preds.groupby(["competition", "season"]):
    for m in ["LogReg", "MLP-A", "MLP-B"]:
        s = score(d.is_goal, d[m])
        per_comp.append({"competition": f"{comp} {season}", "model": m, "log_loss": s["log_loss"],
                         "brier": s["brier"], "roc_auc": s["roc_auc"], "sum_xg_over_goals": s["sum_xg_over_goals"]})
pd.DataFrame(per_comp).round(4).to_csv(ev / "external_by_competition.csv", index=False)

boot = []
for a, b in [("MLP-B", "MLP-A"), ("MLP-B", "LogReg"), ("MLP-A", "LogReg")]:
    for metric, v in bootstrap_diff(preds, a, b, seed=FINAL_SEED).items():
        boot.append({"A": a, "B": b, "metric": metric, **v})
boot = pd.DataFrame(boot)
boot.to_csv(ev / "external_bootstrap.csv", index=False)
print("\n--- External: paired match-level bootstrap (A - B; negative = A better) ---")
print(boot.to_string())

t = pd.concat([binned_calibration(preds, m, "dist_bin").assign(model=m) for m in models[1:]])
t.round(4).to_csv(ev / "external_calibration_by_dist_bin.csv")
print("\nChosen hyper-parameters:", json.dumps(chosen, default=float, indent=1))
