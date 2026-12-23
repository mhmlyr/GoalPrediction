"""CNN experiment: compare the hybrid CNNs with the tabular models on the same test shots.

Usage: python src/evaluate_cnn.py     (after src/train_cnn.py)
Writes outputs/eval/cnn_*.csv and outputs/eval/cnn_*.png.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cnn import load_images
from common import OUT, SEEDS, SHOTS
from metrics import binned_calibration, bootstrap_diff, score

ev = OUT / "eval"
REF = "StatsBomb xG"
MODELS = ["LogReg-base", "MLP-B-base", "CNN-base", "LogReg", "MLP-A", "MLP-B", "MLP-C", "CNN-full", REF]
PAIRS = [("CNN-base", "MLP-B-base"), ("CNN-base", "MLP-B"), ("CNN-full", "LogReg"), ("CNN-full", "MLP-A"),
         ("CNN-full", "MLP-B"), ("CNN-full", "CNN-base"), ("CNN-full", REF)]

preds = {}
for s in SEEDS:
    full = pd.read_csv(OUT / "models" / "full" / f"preds_seed{s}.csv")
    noff = pd.read_csv(OUT / "models" / "noff" / f"preds_seed{s}.csv")
    cnn = pd.read_csv(OUT / "models" / "cnn" / f"preds_seed{s}.csv")
    assert (full.event_id == noff.event_id).all() and (full.event_id == cnn.event_id).all()
    full[["LogReg-base", "MLP-B-base"]] = noff[["LogReg", "MLP-B"]]
    full[["CNN-base", "CNN-full"]] = cnn[["CNN-base", "CNN-full"]]
    full[REF] = full.statsbomb_xg
    preds[s] = full

per_seed = pd.DataFrame([{"seed": s, "model": m, **score(d.is_goal, d[m], score(d.is_goal, d.Constant)["brier"])}
                         for s, d in preds.items() for m in MODELS])
per_seed.to_csv(ev / "cnn_metrics_per_seed.csv", index=False)
cols = ["log_loss", "brier", "brier_skill", "roc_auc", "pr_auc", "ece", "calib_slope", "sum_xg_over_goals"]
summ = per_seed.groupby("model", sort=False)[cols].agg(["mean", "std"])
summ.columns = ["_".join(c) for c in summ.columns]
summ.round(5).to_csv(ev / "cnn_metrics_summary.csv")
print(summ.round(4).to_string())

boot = pd.DataFrame([{"A": a, "B": b, "seed": s, "metric": k, **v} for a, b in PAIRS for s, d in preds.items()
                     for k, v in bootstrap_diff(d, a, b, seed=s).items()])
boot.to_csv(ev / "cnn_bootstrap.csv", index=False)
bs = boot.assign(A_sig=boot.ci_high < 0, B_sig=boot.ci_low > 0).groupby(["A", "B", "metric"], sort=False).agg(
    mean_diff=("diff", "mean"), min_diff=("diff", "min"), max_diff=("diff", "max"),
    splits_A_better=("A_sig", "sum"), splits_B_better=("B_sig", "sum"))
bs.to_csv(ev / "cnn_bootstrap_summary.csv")
print("\nPaired match-level bootstrap, A - B (negative = A better)")
print(bs.round(5).to_string())

for by in ("dist_bin", "angle_bin"):
    t = pd.concat([binned_calibration(d, m, by).reset_index().assign(model=m)
                   for d in preds.values() for m in ("LogReg", "MLP-B", "CNN-base", "CNN-full")])
    t["pred_minus_obs"] = t.predicted_rate - t.observed_rate
    t = t.groupby([by, "model"])["pred_minus_obs"].mean().unstack()
    t.round(4).to_csv(ev / f"cnn_calibration_by_{by}.csv")
    print("\n", t.round(4).to_string())

# ---- figure: log loss of every model relative to MLP-B, split by split ----
d = per_seed.pivot(index="seed", columns="model", values="log_loss")
show = ["LogReg-base", "MLP-B-base", "CNN-base", "LogReg", "MLP-A", "MLP-B", "MLP-C", "CNN-full", REF]
delta = d[show].sub(d["MLP-B"], axis=0)
fig, ax = plt.subplots(figsize=(8, 4.4))
for i, m in enumerate(show[::-1]):
    c = "#d1495b" if m.startswith("CNN") else "#6b7785" if m != REF else "#2a9d8f"
    ax.plot(delta[m], [i] * len(delta), "o", color=c, alpha=0.4, ms=6, mec="none")
    ax.plot(delta[m].mean(), i, "|", color=c, ms=20, mew=3)
labels = {"LogReg-base": "LogReg, base features", "MLP-B-base": "MLP-B, base features",
          "CNN-base": "CNN: image + base features", "CNN-full": "CNN: image + all features",
          "LogReg": "LogReg, all features", "MLP-A": "MLP-A, all features", "MLP-B": "MLP-B, all features",
          "MLP-C": "MLP-C, all features", REF: "StatsBomb xG (reference)"}
ax.set_yticks(range(len(show)), [labels[m] for m in show[::-1]])
ax.axvline(0, color="grey", lw=1, ls=":")
ax.set_xlabel("Test log loss minus MLP-B on the same split (left = better)")
ax.set_title("Dots: 5 splits. Bars: mean.", fontsize=10, loc="left")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(ev / "cnn_comparison.png", dpi=150)

# ---- figure: what the network sees, for shots of the first test set ----
t = preds[SEEDS[0]]
row_of = {e: i for i, e in enumerate(pd.read_csv(SHOTS, usecols=["event_id"]).event_id)}
t = t[(t.shot_type == "Open Play") & t.distance_m.between(6, 22)]
gain = t["CNN-full"] - t["MLP-B"]
picks = [("CNN much higher than MLP-B", gain.idxmax()), ("CNN much lower than MLP-B", gain.idxmin()),
         ("Highest CNN xG", t["CNN-full"].idxmax()), ("Typical shot", (t["CNN-full"] - t["CNN-full"].median()).abs().idxmin())]
images = load_images()
fig, axes = plt.subplots(1, 4, figsize=(13, 4.3))
for ax, (title, i) in zip(axes, picks):
    im = images[row_of[t.event_id[i]]].astype(float) / 255
    rgb = np.ones((40, 40, 3))
    for ch, col, strength in [(3, (0.98, 0.86, 0.55), 0.8), (2, (0.23, 0.43, 0.65), 1), (1, (0.82, 0.29, 0.36), 1), (0, (0.1, 0.1, 0.1), 1)]:
        a = (im[ch] * strength)[..., None]
        rgb = rgb * (1 - a) + np.array(col) * a
    ax.imshow(rgb, origin="lower", extent=[-20, 20, -4, 36])
    ax.plot(0, 0, "o", color="white", mec="black", ms=7)
    ax.set_title(f"{title}\nMLP-B {t['MLP-B'][i]:.2f}   CNN {t['CNN-full'][i]:.2f}   "
                 f"{'goal' if t.is_goal[i] else 'no goal'}", fontsize=9)
    ax.set_xlabel("sideways (yards)")
axes[0].set_ylabel("towards the goal (yards)")
fig.suptitle("CNN input: goalkeeper (black), opponents (red), teammates (blue), shooting cone (yellow), ball (white)", fontsize=10)
fig.tight_layout(); fig.savefig(ev / "cnn_input_examples.png", dpi=150)
json.dump({k: t.event_id[i] for k, i in picks}, open(ev / "cnn_input_examples.json", "w"), indent=1)
