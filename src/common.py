"""Shared paths, feature lists and helpers for the xG project."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SHOTS = DATA / "shots.csv"
SPLITS = DATA / "splits"
OUT = ROOT / "outputs"

SEEDS = [11, 22, 33, 44, 55]          # one seed per repeated grouped split
YARD_TO_M = 0.9144                    # StatsBomb pitch units are (approximately) yards

# ---- features (G column of the proposal) ----
BASE_NUM = ["x", "y", "distance", "angle_rad"]
BASE_BIN = ["first_time", "under_pressure", "follows_dribble", "aerial_won", "open_goal", "one_on_one"]
BASE_CAT = ["body_part", "shot_type", "technique", "play_pattern"]

FF_NUM_ALWAYS = ["ff_n_players", "n_opp_in_cone", "n_team_in_cone", "nearest_opp_dist"]
FF_NUM_GK = ["gk_x", "gk_y", "gk_dist_to_shot", "gk_dist_to_goal_line", "gk_dist_to_goal_centre"]
FF_BIN = ["gk_found"]

# Never used as features (identifiers, label, reference model output)
NOT_FEATURES = ["match_id", "event_id", "competition", "season", "subset", "period", "minute",
                "second", "is_goal", "statsbomb_xg"]

DIST_BINS_M = [0, 6, 12, 18, 25, np.inf]
DIST_LABELS = ["0-6 m", "6-12 m", "12-18 m", "18-25 m", ">25 m"]
ANGLE_BINS_DEG = [0, 10, 20, 30, 45, 60, 180]
ANGLE_LABELS = ["0-10", "10-20", "20-30", "30-45", "45-60", ">60"]


def feature_columns(use_freeze_frame: bool = True):
    num = BASE_NUM + (FF_NUM_ALWAYS + FF_NUM_GK if use_freeze_frame else [])
    binary = BASE_BIN + (FF_BIN if use_freeze_frame else [])
    return num, binary, BASE_CAT


def load_shots() -> pd.DataFrame:
    df = pd.read_csv(SHOTS)
    for c in BASE_CAT:
        df[c] = df[c].fillna("Unknown").astype(str)
    df["distance_m"] = df["distance"] * YARD_TO_M
    df["angle_deg"] = np.degrees(df["angle_rad"])
    df["dist_bin"] = pd.cut(df["distance_m"], DIST_BINS_M, labels=DIST_LABELS, right=False)
    df["angle_bin"] = pd.cut(df["angle_deg"], ANGLE_BINS_DEG, labels=ANGLE_LABELS, right=False)
    return df
