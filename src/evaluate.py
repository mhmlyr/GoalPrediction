"""Phase 5.1-5.4, 5.6-5.7: evaluate test predictions of the 5 repeated splits.

Usage: python src/evaluate.py
Reads outputs/models/{full,noff}/ and writes outputs/eval/.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import OUT, SEEDS
from metrics import binned_calibration, bootstrap_diff, score

ev = OUT / "eval"
ev.mkdir(parents=True, exist_ok=True)
REF = "StatsBomb xG"
COLORS = {"Constant": "#9aa5b1", "LogReg": "#3b6ea5", "MLP-A": "#e08e45", "MLP-B": "#d1495b",
          "MLP-C": "#6a4c93", REF: "#2a9d8f"}


def load(fs):
    out = {}
    for s in SEEDS:
        d = pd.read_csv(OUT / "models" / fs / f"preds_seed{s}.csv")
        d[REF] = d["statsbomb_xg"]
        out[s] = d
    return out


def models_in(d):
    return [m for m in ["Constant", "LogReg", "MLP-A", "MLP-B", "MLP-C", REF] if m in d.columns]


def fmt(mean, std, nd=4):
    return f"{mean:.{nd}f} ± {std:.{nd}f}"


report = {}
for fs in ("full", "noff"):
    preds = load(fs)
    models = models_in(preds[SEEDS[0]])
    rows = []
    for s, d in preds.items():
        bref = score(d.is_goal, d["Constant"])["brier"]
        for m in models:
            rows.append({"featureset": fs, "seed": s, "model": m, **score(d.is_goal, d[m], bref)})
    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(ev / f"metrics_per_seed_{fs}.csv", index=False)
    cols = ["log_loss", "brier", "brier_skill", "roc_auc", "pr_auc", "ece", "calib_slope",
            "calib_intercept", "sum_xg_over_goals"]
    agg = per_seed.groupby("model", sort=False)[cols].agg(["mean", "std"])
    agg.to_csv(ev / f"metrics_summary_{fs}.csv")
    pretty = pd.DataFrame({c: [fmt(agg.loc[m, (c, "mean")], agg.loc[m, (c, "std")], 3 if c in ("calib_slope", "calib_intercept", "sum_xg_over_goals") else 4)
                               for m in agg.index] for c in cols}, index=agg.index)
    pretty.to_csv(ev / f"metrics_summary_pretty_{fs}.csv")
    print(f"\n=== {fs}: test metrics, mean ± std over {len(SEEDS)} grouped splits ===")
    print(pretty.to_string())
    report[fs] = per_seed

    # bootstrap comparisons per seed
    pairs = [("MLP-B", "MLP-A"), ("MLP-B", "LogReg"), ("MLP-A", "LogReg")]
    if "MLP-C" in models:
        pairs += [("MLP-C", "MLP-B"), ("MLP-C", "LogReg")]
    brows = []
    for a, b in pairs:
        for s, d in preds.items():
            r = bootstrap_diff(d, a, b, seed=s)
            for metric, v in r.items():
                brows.append({"featureset": fs, "A": a, "B": b, "seed": s, "metric": metric, **v})
    boot = pd.DataFrame(brows)
    boot.to_csv(ev / f"bootstrap_{fs}.csv", index=False)
    summ = boot.groupby(["A", "B", "metric"], sort=False).agg(
        mean_diff=("diff", "mean"), seeds_A_better_sig=("significant", lambda x: int(((boot.loc[x.index, "ci_high"] < 0)).sum())),
        seeds_B_better_sig=("significant", lambda x: int(((boot.loc[x.index, "ci_low"] > 0)).sum())),
        seeds_not_sig=("significant", lambda x: int((~x).sum())))
    summ.to_csv(ev / f"bootstrap_summary_{fs}.csv")
    print(f"\n--- {fs}: paired match-level bootstrap (A - B; negative = A better), per-seed 95% CI ---")
    print(summ.to_string())

# ---------- the rest uses the main (full) feature set ----------
preds = load("full")
models = models_in(preds[SEEDS[0]])
pooled = pd.concat([d.assign(seed=s) for s, d in preds.items()], ignore_index=True)

# calibration by distance and angle bins (averaged over seeds)
for by in ("dist_bin", "angle_bin"):
    parts = []
    for s, d in preds.items():
        for m in models:
            t = binned_calibration(d, m, by).reset_index()
            t["model"], t["seed"] = m, s
            parts.append(t)
    t = pd.concat(parts).groupby([by, "model"], sort=False)[["shots", "observed_rate", "predicted_rate"]].mean()
    t["pred_minus_obs"] = t.predicted_rate - t.observed_rate
    order = {"dist_bin": ["0-6 m", "6-12 m", "12-18 m", "18-25 m", ">25 m"],
             "angle_bin": ["0-10", "10-20", "20-30", "30-45", "45-60", ">60"]}[by]
    t = t.reset_index()
    t[by] = pd.Categorical(t[by], order, ordered=True)
    t = t.sort_values([by, "model"]).round(4)
    t.to_csv(ev / f"calibration_by_{by}.csv", index=False)
    print(f"\n--- calibration by {by} (mean over seeds) ---")
    print(t.pivot(index=by, columns="model", values="pred_minus_obs").round(4).to_string())

# reliability diagram (pooled test predictions of all seeds, 10 quantile bins)
fig, ax = plt.subplots(figsize=(6, 6))
ax.plot([0, 0.8], [0, 0.8], "k--", lw=1, label="Perfect calibration")
for m in models:
    if m == "Constant":
        continue
    q = pd.qcut(pooled[m].rank(method="first"), 10, labels=False)
    g = pooled.groupby(q).agg(p=(m, "mean"), o=("is_goal", "mean"))
    ax.plot(g.p, g.o, "o-", label=m, color=COLORS[m], ms=4)
ax.set_xlabel("Mean predicted xG (decile)"); ax.set_ylabel("Observed goal rate")
ax.set_title("Reliability diagram (pooled test sets, 5 splits)"); ax.legend()
fig.tight_layout(); fig.savefig(ev / "reliability_diagram.png", dpi=150)

# calibration by distance figure
t = pd.read_csv(ev / "calibration_by_dist_bin.csv")
fig, ax = plt.subplots(figsize=(8, 4.5))
bins = ["0-6 m", "6-12 m", "12-18 m", "18-25 m", ">25 m"]
x = np.arange(len(bins)); w = 0.13
obs = t[t.model == "LogReg"].set_index("dist_bin").loc[bins, "observed_rate"]
ax.bar(x - 2.5 * w, obs, w, color="black", label="Observed")
for i, m in enumerate([m for m in models if m != "Constant"]):
    v = t[t.model == m].set_index("dist_bin").loc[bins, "predicted_rate"]
    ax.bar(x + (i - 1.5) * w, v, w, color=COLORS[m], label=m)
ax.set_xticks(x, bins); ax.set_ylabel("Goal rate"); ax.set_title("Observed vs predicted goal rate by distance")
ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(ev / "calibration_by_distance.png", dpi=150)

# learning curves (seed of the first split)
curves = json.load(open(OUT / "models" / "full" / f"curves_seed{SEEDS[0]}.json"))
fig, axes = plt.subplots(1, len(curves), figsize=(4.5 * len(curves), 3.8), sharey=True)
for ax, (m, c) in zip(np.atleast_1d(axes), curves.items()):
    ax.plot(c["train_loss"], label="train"); ax.plot(c["val_loss"], label="validation")
    best = int(np.argmin(c["val_loss"]))
    ax.axvline(best, color="grey", ls=":", lw=1)
    ax.set_title(f"{m} (seed {SEEDS[0]})"); ax.set_xlabel("epoch")
np.atleast_1d(axes)[0].set_ylabel("log loss"); np.atleast_1d(axes)[0].legend()
fig.tight_layout(); fig.savefig(ev / "learning_curves.png", dpi=150)

# error analysis with MLP-B (pooled test predictions)
# a shot can be in the test set of several splits: average its predictions over those splits
info = ["competition", "match_id", "distance_m", "angle_deg", "body_part", "shot_type", "is_goal"]
per_shot = pooled.groupby("event_id").agg(**{c: (c, "first") for c in info},
                                          n_splits=("seed", "size"),
                                          **{m: (m, "mean") for m in ["MLP-B", "LogReg", REF]})
per_shot.query("is_goal == 0").nlargest(15, "MLP-B").round(3).to_csv(ev / "errors_high_xg_misses.csv")
per_shot.query("is_goal == 1").nsmallest(15, "MLP-B").round(3).to_csv(ev / "errors_low_xg_goals.csv")
pooled["MLP-B_band"] = pd.cut(pooled["MLP-B"], [0, 0.05, 0.1, 0.2, 0.4, 1.0])
band = pooled.groupby("MLP-B_band", observed=True).agg(shots=("is_goal", "size"), goals=("is_goal", "sum"),
                                                       mean_pred=("MLP-B", "mean"), observed=("is_goal", "mean"))
band.round(4).to_csv(ev / "mlpb_prediction_bands.csv")
print("\n--- MLP-B prediction bands (pooled) ---\n", band.round(4).to_string())

# hyper-parameters chosen
hp = json.load(open(OUT / "models" / "full" / "hparams.json"))
rows = [{"seed": s, "model": m, **{k: v for k, v in d.items()}} for s, ms in hp.items() for m, d in ms.items()]
pd.DataFrame(rows).to_csv(ev / "hparams_full.csv", index=False)
print("\nEvaluation outputs written to", ev)
