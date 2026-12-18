"""Phase 2: exploratory data analysis. Writes tables and figures to outputs/eda/."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from common import OUT, load_shots, feature_columns

out = OUT / "eda"
out.mkdir(parents=True, exist_ok=True)
df = load_shots()
lg = df[df.subset == "league"]


def rate_table(data, by):
    t = data.groupby(by, observed=True).agg(shots=("is_goal", "size"), goals=("is_goal", "sum"))
    t["goal_rate"] = (t.goals / t.shots).round(4)
    return t


# 2.1 per competition
comp = df.groupby(["subset", "competition", "season"]).agg(
    matches=("match_id", "nunique"), shots=("is_goal", "size"), goals=("is_goal", "sum"))
comp["goal_rate"] = (comp.goals / comp.shots).round(4)
comp.to_csv(out / "competitions.csv")
print(comp, "\n")

# 2.2 goal rate by distance/angle/categories (league data only)
tables = {}
for col in ["dist_bin", "angle_bin", "body_part", "shot_type", "technique", "play_pattern",
            "under_pressure", "first_time", "one_on_one", "open_goal", "gk_found", "n_opp_in_cone"]:
    t = rate_table(lg, col)
    tables[col] = t
    t.to_csv(out / f"rate_by_{col}.csv")
    print(t, "\n")

# 2.3 numeric summary and missing values
num, binary, cat = feature_columns(True)
lg[num + binary].describe().T.round(3).to_csv(out / "numeric_summary.csv")
miss = lg[num + binary + cat].isna().sum()
miss = miss[miss > 0]
miss.to_csv(out / "missing_values.csv", header=["missing"])
print("Missing values (league):\n", miss, "\n")

# figures
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, col, title in [(axes[0], "dist_bin", "Distance to goal"), (axes[1], "angle_bin", "Shooting angle (deg)")]:
    t = tables[col]
    ax.bar(t.index.astype(str), t.goal_rate, color="#3b6ea5")
    for i, (r, n) in enumerate(zip(t.goal_rate, t.shots)):
        ax.text(i, r, f"n={n}", ha="center", va="bottom", fontsize=8)
    ax.set_title(f"Goal rate by {title.lower()}")
    ax.set_ylabel("Goal rate")
    ax.set_xlabel(title)
fig.tight_layout()
fig.savefig(out / "goal_rate_distance_angle.png", dpi=150)

fig, ax = plt.subplots(figsize=(7, 5))
s = lg.sample(min(len(lg), 15000), random_state=0)
ax.scatter(s.x[s.is_goal == 0], s.y[s.is_goal == 0], s=2, alpha=0.25, label="No goal", color="#9aa5b1")
ax.scatter(s.x[s.is_goal == 1], s.y[s.is_goal == 1], s=4, alpha=0.6, label="Goal", color="#d1495b")
ax.set_xlim(60, 120); ax.set_ylim(80, 0)
ax.set_title("Shot locations (league sample, attacking right)")
ax.legend(markerscale=4)
fig.tight_layout()
fig.savefig(out / "shot_map.png", dpi=150)
print("EDA outputs written to", out)
