"""Data-size experiment: does more training data help?

In every split the models are trained on 25%, 50%, 75% and 100% of the training matches
(sampled by match, nested: the 25% subset is contained in the 50% subset, and so on).
Validation and test sets never change. Same grids and early stopping as src/train.py.
The 100% point is the main experiment itself (outputs/models/full), so it is not retrained.

Usage: python src/learning_curve.py          train, then evaluate
       python src/learning_curve.py eval     evaluate saved predictions only
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from common import OUT, SEEDS, SPLITS, load_shots
from metrics import bootstrap_diff, score
from models import fit_logistic, make_preprocessor, predict_mlp, tune_mlp

FRACTIONS = [0.25, 0.50, 0.75]            # 1.00 comes from outputs/models/full
MODELS = ["LogReg", "MLP-A", "MLP-B"]
COLORS = {"LogReg": "#3b6ea5", "MLP-A": "#e08e45", "MLP-B": "#d1495b"}
out = OUT / "models" / "data_size"
ev = OUT / "eval"


def training_subset(train_matches, fraction, seed):
    """Nested random subset of the training matches."""
    perm = np.random.default_rng(1000 + seed).permutation(np.sort(train_matches))
    return perm[: int(round(fraction * len(perm)))]


def split_data(seed):
    df = load_shots()
    d = df[df.subset == "league"].merge(pd.read_csv(SPLITS / f"split_seed{seed}.csv"), on="match_id")
    return (d[d.set == s] for s in ("train", "val", "test"))


def run(seed, fraction):
    torch.set_num_threads(1)
    tr, va, te = split_data(seed)
    keep = training_subset(tr.match_id.unique(), fraction, seed)
    tr = tr[tr.match_id.isin(keep)]
    pre = make_preprocessor(True).fit(tr)                      # the training subset only
    Xtr, Xva, Xte = (pre.transform(x).astype(np.float32) for x in (tr, va, te))
    ytr, yva = tr.is_goal.to_numpy(), va.is_goal.to_numpy()
    preds = te[["match_id", "event_id", "is_goal"]].copy()
    lr, info = fit_logistic(Xtr, ytr, Xva, yva)
    preds["LogReg"] = lr.predict_proba(Xte)[:, 1]
    hp = {"n_matches": len(keep), "n_shots": len(tr), "LogReg": info}
    for arch in ("MLP-A", "MLP-B"):
        model, info, _ = tune_mlp(arch, Xtr, ytr, Xva, yva, seed)
        preds[arch] = predict_mlp(model, Xte)
        hp[arch] = info
    tag = f"seed{seed}_frac{int(fraction * 100)}"
    preds.to_csv(out / f"preds_{tag}.csv", index=False)
    json.dump(hp, open(out / f"hparams_{tag}.json", "w"), indent=2, default=float)
    return tag


def evaluate():
    rows, boot = [], []
    for seed in SEEDS:
        tr, _, te = split_data(seed)
        full = pd.read_csv(OUT / "models" / "full" / f"preds_seed{seed}.csv")
        const = full["Constant"]
        by_frac = {100: full}
        size = {100: (tr.match_id.nunique(), len(tr))}
        for f in FRACTIONS:
            k = int(f * 100)
            by_frac[k] = pd.read_csv(out / f"preds_seed{seed}_frac{k}.csv")
            hp = json.load(open(out / f"hparams_seed{seed}_frac{k}.json"))
            size[k] = (hp["n_matches"], hp["n_shots"])
            assert (by_frac[k].event_id == full.event_id).all()        # identical test shots
        bref = score(full.is_goal, const)["brier"]
        for k, d in sorted(by_frac.items()):
            for m in MODELS:
                rows.append({"seed": seed, "percent": k, "n_matches": size[k][0], "n_shots": size[k][1],
                             "model": m, **score(d.is_goal, d[m], bref)})
        for a, b in [(100, 75), (75, 50), (50, 25), (100, 25)]:
            for m in MODELS:
                pair = full[["match_id", "is_goal"]].assign(A=by_frac[a][m], B=by_frac[b][m])
                for metric, v in bootstrap_diff(pair, "A", "B", seed=seed).items():
                    boot.append({"model": m, "A": f"{a}%", "B": f"{b}%", "seed": seed, "metric": metric, **v})
    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(ev / "data_size_per_seed.csv", index=False)
    cols = ["n_shots", "log_loss", "brier", "roc_auc", "ece", "calib_slope"]
    summ = per_seed.groupby(["percent", "model"], sort=False)[cols].agg(["mean", "std"])
    summ.columns = ["_".join(c) for c in summ.columns]
    summ.to_csv(ev / "data_size_summary.csv")
    boot = pd.DataFrame(boot)
    boot.to_csv(ev / "data_size_bootstrap.csv", index=False)
    bs = boot.assign(better=boot.ci_high < 0, worse=boot.ci_low > 0).groupby(
        ["metric", "model", "A", "B"], sort=False).agg(mean_diff=("diff", "mean"),
                                                       splits_A_better=("better", "sum"),
                                                       splits_B_better=("worse", "sum"))
    bs.to_csv(ev / "data_size_bootstrap_summary.csv")
    print(summ.round(4).to_string())
    print("\nPaired match-level bootstrap, A - B (negative = more data is better)")
    print(bs.round(5).to_string())

    # The level of the test loss differs a lot between splits (std 0.011), which hides the
    # trend. The right panel removes it by comparing every run with the 100% run of its split.
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    base = per_seed[per_seed.percent == 100].set_index(["seed", "model"]).log_loss
    per_seed["delta"] = per_seed.log_loss - [base[(s, m)] for s, m in zip(per_seed.seed, per_seed.model)]
    for i, m in enumerate(MODELS):
        g = per_seed[per_seed.model == m].groupby("percent")
        x = g.n_shots.mean()
        axes[0].plot(x, g.log_loss.mean(), "o-", color=COLORS[m], label=m)
        axes[1].errorbar(x + (i - 1) * 250, g.delta.mean(), yerr=g.delta.std(), fmt="o-", capsize=3,
                         color=COLORS[m], label=m)
    axes[1].axhline(0, color="grey", lw=1, ls=":")
    axes[0].set_ylabel("Test log loss (mean of 5 splits)")
    axes[1].set_ylabel("Log loss minus log loss at 100% (± std)")
    axes[0].set_title("Test log loss"); axes[1].set_title("Loss from using less data (same split)")
    for ax in axes:
        sizes = per_seed.groupby("percent").n_shots.mean()
        ax.set_xticks(sizes, [f"{n / 1000:.1f}k\n({k}%)" for k, n in sizes.items()])
        ax.set_xlabel("Training shots (share of the training matches)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False)
    fig.tight_layout(); fig.savefig(ev / "learning_curve_data_size.png", dpi=150)


if __name__ == "__main__":
    out.mkdir(parents=True, exist_ok=True)
    if "eval" not in sys.argv[1:]:
        with ProcessPoolExecutor(max_workers=5) as ex:
            jobs = [ex.submit(run, s, f) for f in sorted(FRACTIONS, reverse=True) for s in SEEDS]
            for j in as_completed(jobs):
                print("finished", j.result(), flush=True)
    evaluate()
