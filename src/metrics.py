"""Metric helpers: probability scores, calibration and match-level bootstrap."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

EPS = 1e-7


def _clip(p):
    return np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)


def ece(y, p, n_bins=10):
    """Expected Calibration Error with equal-mass (quantile) bins, suited to skewed xG values."""
    p = np.asarray(p, float); y = np.asarray(y, float)
    order = np.argsort(p)
    total = 0.0
    for idx in np.array_split(order, n_bins):
        total += len(idx) * abs(p[idx].mean() - y[idx].mean())
    return total / len(p)


def calibration_slope_intercept(y, p):
    """Logistic recalibration y ~ a + b*logit(p). Ideal: slope b = 1, intercept a = 0."""
    p = _clip(p)
    z = np.log(p / (1 - p)).reshape(-1, 1)
    m = LogisticRegression(alpha=1e-8, max_iter=1000).fit(z, y)   # practically unpenalized
    return float(m.coef_[0, 0]), float(m.intercept_[0])


def score(y, p, brier_ref=None):
    y = np.asarray(y); p = _clip(p)
    out = {
        "log_loss": log_loss(y, p, labels=[0, 1]),
        "brier": brier_score_loss(y, p),
        "roc_auc": roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan,
        "pr_auc": average_precision_score(y, p),
        "ece": ece(y, p),
        "sum_xg_over_goals": p.sum() / y.sum(),
    }
    out["calib_slope"], out["calib_intercept"] = calibration_slope_intercept(y, p)
    if brier_ref is not None:
        out["brier_skill"] = 1 - out["brier"] / brier_ref
    return out


def binned_calibration(df, model, by):
    g = df.groupby(by, observed=True)
    return pd.DataFrame({"shots": g.size(), "observed_rate": g["is_goal"].mean(),
                         "predicted_rate": g[model].mean()})


def bootstrap_diff(df, model_a, model_b, n_boot=2000, seed=0):
    """Paired match-level bootstrap of (A - B) for mean log loss and Brier score.
    Negative values mean model A is better."""
    y = df["is_goal"].to_numpy()
    pa, pb = _clip(df[model_a]), _clip(df[model_b])
    ll_d = -(y * np.log(pa) + (1 - y) * np.log(1 - pa)) + (y * np.log(pb) + (1 - y) * np.log(1 - pb))
    br_d = (pa - y) ** 2 - (pb - y) ** 2
    per = pd.DataFrame({"m": df["match_id"].to_numpy(), "ll": ll_d, "br": br_d, "n": 1}).groupby("m").sum()
    S = per.to_numpy()                       # columns: ll, br, n
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(S), size=(n_boot, len(S)))
    sums = S[idx].sum(axis=1)                # (n_boot, 3)
    ll_bs, br_bs = sums[:, 0] / sums[:, 2], sums[:, 1] / sums[:, 2]
    res = {}
    for name, point, bs in (("log_loss", ll_d.mean(), ll_bs), ("brier", br_d.mean(), br_bs)):
        lo, hi = np.percentile(bs, [2.5, 97.5])
        res[name] = {"diff": point, "ci_low": lo, "ci_high": hi,
                     "significant": bool(hi < 0 or lo > 0)}
    return res
