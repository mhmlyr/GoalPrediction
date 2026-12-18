"""Phase 3.3: repeated match-grouped 70/15/15 splits of the league data.

One CSV per seed (match_id -> train/val/test). The external tournaments are never split.
"""
import numpy as np
import pandas as pd

from common import SEEDS, SPLITS, load_shots

SPLITS.mkdir(parents=True, exist_ok=True)
df = load_shots()
lg = df[df.subset == "league"]
matches = np.sort(lg.match_id.unique())

for seed in SEEDS:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(matches)
    n = len(perm)
    n_tr, n_va = int(round(0.70 * n)), int(round(0.15 * n))
    part = pd.DataFrame({"match_id": perm})
    part["set"] = ["train"] * n_tr + ["val"] * n_va + ["test"] * (n - n_tr - n_va)
    part.to_csv(SPLITS / f"split_seed{seed}.csv", index=False)

    # leakage check: every match in exactly one subset, every shot assigned
    assert part.match_id.is_unique
    merged = lg.merge(part, on="match_id", how="left")
    assert merged["set"].notna().all()
    assert merged.groupby("match_id")["set"].nunique().max() == 1
    s = merged.groupby("set").agg(matches=("match_id", "nunique"), shots=("is_goal", "size"),
                                  goals=("is_goal", "sum"))
    s["goal_rate"] = (s.goals / s.shots).round(4)
    print(f"seed {seed}\n{s}\n")

print("Splits written to", SPLITS)
