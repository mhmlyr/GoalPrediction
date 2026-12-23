"""Extract the raw player positions of every shot's freeze-frame (input of the CNN experiment).

Usage: python src/extract_freeze_frames.py [data/statsbomb]
Needs the raw StatsBomb files. Writes data/freeze_frames.npz, one row per player:
  shot   row number of the shot in data/shots.csv
  xy     player location on the StatsBomb pitch (120 x 80), float32
  role   0 = opponent (outfield), 1 = teammate (outfield), 2 = opposing goalkeeper
         (a teammate goalkeeper is dropped, as in src/extract_shots.py)
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from common import DATA, ROOT, SHOTS

OPP, TEAM, GK = 0, 1, 2


def read_match(path):
    out = {}
    for e in json.loads(Path(path).read_text(encoding="utf-8")):
        if e.get("type", {}).get("name") != "Shot":
            continue
        rows = []
        for pl in e["shot"].get("freeze_frame") or []:
            if not pl.get("location"):
                continue
            is_gk = pl.get("position", {}).get("name") == "Goalkeeper"
            if pl.get("teammate"):
                if is_gk:
                    continue
                role = TEAM
            else:
                role = GK if is_gk else OPP
            rows.append((float(pl["location"][0]), float(pl["location"][1]), role))
        out[e["id"]] = rows
    return out


if __name__ == "__main__":
    raw = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "statsbomb"
    shots = pd.read_csv(SHOTS)
    files = [str(raw / "events" / f"{m}.json") for m in shots.match_id.unique()]
    frames = {}
    with ProcessPoolExecutor(max_workers=4) as ex:
        for part in ex.map(read_match, files, chunksize=20):
            frames.update(part)
    shot, xy, role = [], [], []
    for i, eid in enumerate(shots.event_id):
        for x, y, r in frames[eid]:
            shot.append(i); xy.append((x, y)); role.append(r)
    shot, xy, role = np.array(shot, np.int32), np.array(xy, np.float32), np.array(role, np.int8)

    # consistency checks against the tabular features extracted earlier
    n = len(shots)
    has_gk = np.bincount(shot[role == GK], minlength=n) > 0
    assert (has_gk == (shots.gk_found == 1)).all()
    p = shots[["x", "y"]].to_numpy()[shot]
    d = np.hypot(*(xy - p).T)
    nearest = np.full(n, np.inf)
    np.minimum.at(nearest, shot[role == OPP], d[role == OPP])
    known = shots.nearest_opp_dist.notna().to_numpy()
    assert np.allclose(nearest[known], shots.nearest_opp_dist[known], atol=1e-3)
    assert np.isinf(nearest[~known]).all()

    np.savez_compressed(DATA / "freeze_frames.npz", shot=shot, xy=xy, role=role)
    print(f"{len(shot)} players in {n} shots -> {DATA / 'freeze_frames.npz'}")
