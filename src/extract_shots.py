"""Extract non-penalty shots from StatsBomb Open Data event files into a flat CSV.

Usage:
    python src/extract_shots.py data/statsbomb data/shots.csv

Only information available at the moment of the shot is turned into features.
`is_goal` is the label. `statsbomb_xg` is kept ONLY as an external reference column
and must never be used as a feature, target or for model selection.
Coordinates follow the StatsBomb pitch (120 x 80 units, attacking towards x = 120).
"""
import csv
import json
import math
import os
import sys
from collections import defaultdict

DATA = sys.argv[1] if len(sys.argv) > 1 else "data/statsbomb"
OUT = sys.argv[2] if len(sys.argv) > 2 else "data/shots.csv"

GOAL_X = 120.0
POST_L = (GOAL_X, 36.0)
POST_R = (GOAL_X, 44.0)
GOAL_C = (GOAL_X, 40.0)

LEAGUES = {("Premier League", "2015/2016"), ("La Liga", "2015/2016"),
           ("Serie A", "2015/2016"), ("Ligue 1", "2015/2016")}
EXTERNAL = {("FIFA World Cup", "2018"), ("FIFA World Cup", "2022"), ("UEFA Euro", "2020"),
            ("UEFA Euro", "2024"), ("African Cup of Nations", "2023"), ("Copa America", "2024")}

FIELDS = [
    # identifiers / grouping (not features)
    "match_id", "event_id", "competition", "season", "subset", "period", "minute", "second",
    # base features
    "x", "y", "distance", "angle_rad", "body_part", "shot_type", "technique", "play_pattern",
    "first_time", "under_pressure", "follows_dribble", "aerial_won", "open_goal", "one_on_one",
    # freeze-frame features
    "ff_available", "ff_n_players", "gk_found", "gk_x", "gk_y", "gk_dist_to_shot",
    "gk_dist_to_goal_line", "gk_dist_to_goal_centre", "nearest_opp_dist", "n_opp_in_cone",
    "n_team_in_cone",
    # label and reference
    "is_goal", "statsbomb_xg",
]


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def shot_angle(p):
    """Angle (radians) subtended by the goal mouth at point p."""
    a1 = math.atan2(POST_L[1] - p[1], POST_L[0] - p[0])
    a2 = math.atan2(POST_R[1] - p[1], POST_R[0] - p[0])
    ang = abs(a2 - a1)
    return 2 * math.pi - ang if ang > math.pi else ang


def in_triangle(p, a, b, c):
    def sign(p1, p2, p3):
        return (p1[0] - p3[0]) * (p2[1] - p3[1]) - (p2[0] - p3[0]) * (p1[1] - p3[1])
    d1, d2, d3 = sign(p, a, b), sign(p, b, c), sign(p, c, a)
    neg = d1 < 0 or d2 < 0 or d3 < 0
    pos = d1 > 0 or d2 > 0 or d3 > 0
    return not (neg and pos)


def flag(d, key):
    return int(bool(d.get(key, False)))


def main():
    comps = json.load(open(os.path.join(DATA, "competitions.json"), encoding="utf-8"))
    rows, seen = [], set()
    dropped = defaultdict(int)
    for c in comps:
        key = (c["competition_name"], c["season_name"])
        if key in LEAGUES:
            subset = "league"
        elif key in EXTERNAL:
            subset = "external"
        else:
            continue
        mpath = os.path.join(DATA, "matches", str(c["competition_id"]), f"{c['season_id']}.json")
        if not os.path.exists(mpath):
            continue
        for m in json.load(open(mpath, encoding="utf-8")):
            mid = m["match_id"]
            events = json.load(open(os.path.join(DATA, "events", f"{mid}.json"), encoding="utf-8"))
            for e in events:
                if e.get("type", {}).get("name") != "Shot":
                    continue
                s = e.get("shot", {})
                stype = s.get("type", {}).get("name")
                if e.get("period") == 5:
                    dropped["shootout"] += 1
                    continue
                if stype == "Penalty":
                    dropped["penalty"] += 1
                    continue
                if e["id"] in seen:
                    dropped["duplicate"] += 1
                    continue
                loc = e.get("location")
                if not loc or len(loc) < 2 or not (0 <= loc[0] <= 120 and 0 <= loc[1] <= 80):
                    dropped["invalid_location"] += 1
                    continue
                seen.add(e["id"])
                p = (float(loc[0]), float(loc[1]))

                ff = s.get("freeze_frame") or []
                gk = None
                opp, team = [], []
                for pl in ff:
                    pl_loc = pl.get("location")
                    if not pl_loc:
                        continue
                    q = (float(pl_loc[0]), float(pl_loc[1]))
                    is_gk = pl.get("position", {}).get("name") == "Goalkeeper"
                    if pl.get("teammate"):
                        if not is_gk:
                            team.append(q)
                    elif is_gk:
                        gk = q
                    else:
                        opp.append(q)

                row = {
                    "match_id": mid, "event_id": e["id"], "competition": key[0], "season": key[1],
                    "subset": subset, "period": e.get("period"), "minute": e.get("minute"),
                    "second": e.get("second"),
                    "x": p[0], "y": p[1], "distance": round(dist(p, GOAL_C), 4),
                    "angle_rad": round(shot_angle(p), 6),
                    "body_part": s.get("body_part", {}).get("name", ""),
                    "shot_type": stype or "",
                    "technique": s.get("technique", {}).get("name", ""),
                    "play_pattern": e.get("play_pattern", {}).get("name", ""),
                    "first_time": flag(s, "first_time"),
                    "under_pressure": flag(e, "under_pressure"),
                    "follows_dribble": flag(s, "follows_dribble"),
                    "aerial_won": flag(s, "aerial_won"),
                    "open_goal": flag(s, "open_goal"),
                    "one_on_one": flag(s, "one_on_one"),
                    "ff_available": int(len(ff) > 0),
                    "ff_n_players": len(ff),
                    "gk_found": int(gk is not None),
                    "gk_x": gk[0] if gk else "", "gk_y": gk[1] if gk else "",
                    "gk_dist_to_shot": round(dist(p, gk), 4) if gk else "",
                    "gk_dist_to_goal_line": round(GOAL_X - gk[0], 4) if gk else "",
                    "gk_dist_to_goal_centre": round(dist(gk, GOAL_C), 4) if gk else "",
                    "nearest_opp_dist": round(min(dist(p, q) for q in opp), 4) if opp else "",
                    "n_opp_in_cone": sum(in_triangle(q, p, POST_L, POST_R) for q in opp) if ff else "",
                    "n_team_in_cone": sum(in_triangle(q, p, POST_L, POST_R) for q in team) if ff else "",
                    "is_goal": int(s.get("outcome", {}).get("name") == "Goal"),
                    "statsbomb_xg": s.get("statsbomb_xg", ""),
                }
                rows.append(row)

    os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

    # ---- summary ----
    print(f"Wrote {len(rows)} shots to {OUT}")
    print("Dropped:", dict(dropped))
    groups = defaultdict(list)
    for r in rows:
        groups[(r["subset"], r["competition"], r["season"])].append(r)

    def describe(label, rs):
        n = len(rs)
        matches = len({r["match_id"] for r in rs})
        goals = sum(r["is_goal"] for r in rs)
        ff = sum(r["ff_available"] for r in rs)
        gk = sum(r["gk_found"] for r in rs)
        with_ff = [r for r in rs if r["ff_available"]]
        no_ff = [r for r in rs if not r["ff_available"]]
        gr_ff = sum(r["is_goal"] for r in with_ff) / len(with_ff) if with_ff else float("nan")
        gr_noff = sum(r["is_goal"] for r in no_ff) / len(no_ff) if no_ff else float("nan")
        print(f"{label:45s} matches={matches:5d} shots={n:6d} goals={goals:5d} "
              f"goal_rate={goals/n:.3f} ff={ff/n:.3f} gk_found={gk/n:.3f} "
              f"goal_rate(ff)={gr_ff:.3f} goal_rate(no ff)={gr_noff:.3f} (n_no_ff={len(no_ff)})")

    for k in sorted(groups):
        describe(f"{k[0]} | {k[1]} {k[2]}", groups[k])
    for sub in ("league", "external"):
        describe(f"TOTAL {sub}", [r for r in rows if r["subset"] == sub])

    lg = [r for r in rows if r["subset"] == "league"]
    print("\nBody part (league):", dict(sorted(_count(lg, "body_part").items())))
    print("Shot type (league):", dict(sorted(_count(lg, "shot_type").items())))
    print("Opponents in cone, league, with ff:", dict(sorted(_count([r for r in lg if r["ff_available"]], "n_opp_in_cone").items())))


def _count(rs, k):
    d = defaultdict(int)
    for r in rs:
        d[r[k]] += 1
    return d


if __name__ == "__main__":
    main()
