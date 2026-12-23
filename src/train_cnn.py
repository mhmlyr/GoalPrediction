"""CNN experiment: train the hybrid CNN on the 5 repeated grouped splits.

Two variants (ablation):
  CNN-base : image + base features only. The hand-crafted freeze-frame features are NOT given,
             so the network has to learn the positional information from the image.
             (The goalkeeper-missing case is visible as an empty channel.)
  CNN-full : image + all features. Does the image add anything to the hand-crafted features?

Same splits, preprocessing and early stopping as src/train.py. The configuration with the lowest
validation log loss is selected per split. Every run is saved, so an interrupted experiment
continues where it stopped.

Usage: python src/train_cnn.py [workers]
Outputs (outputs/models/cnn/): preds_seed<s>.csv, hparams.json, curves.json
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import torch

from cnn import CNN_GRID, load_images, predict_cnn, train_cnn
from common import OUT, SEEDS, SPLITS, load_shots
from models import make_preprocessor

VARIANTS = {"CNN-base": False, "CNN-full": True}      # use the hand-crafted freeze-frame features?
out = OUT / "models" / "cnn"
runs = out / "runs"                                   # per-run files, not in git


def run(seed, variant, k):
    path = runs / f"{variant}_seed{seed}_cfg{k}.json"
    if path.exists():
        return path.stem, 0.0
    t0 = time.time()
    torch.set_num_threads(1)
    df = load_shots()                                 # row order = row order of the images
    part = pd.read_csv(SPLITS / f"split_seed{seed}.csv").set_index("match_id")["set"]
    which = df.match_id.map(part).where(df.subset == "league")
    images = load_images()
    pre = make_preprocessor(VARIANTS[variant]).fit(df[which == "train"])      # training data only
    data = {}
    for s in ("train", "val", "test"):
        rows = np.flatnonzero(which == s)
        d = df.iloc[rows]
        data[s] = (torch.from_numpy(images[rows]), pre.transform(d).astype(np.float32),
                   d.is_goal.to_numpy(), d.event_id.tolist())
    model, info, curve = train_cnn(CNN_GRID[k], *data["train"][:3], *data["val"][:3], seed)
    p = predict_cnn(model, *data["test"][:2])
    path.write_text(json.dumps({"seed": seed, "variant": variant, **CNN_GRID[k], **info, "curve": curve,
                                "event_id": data["test"][3], "pred": p.tolist()}, default=float))
    return path.stem, (time.time() - t0) / 60


def collect():
    hparams, curves = {}, {}
    for seed in SEEDS:
        preds = pd.read_csv(OUT / "models" / "full" / f"preds_seed{seed}.csv", usecols=["match_id", "event_id", "is_goal"])
        hparams[seed], curves[seed] = {}, {}
        for v in VARIANTS:
            all_runs = [json.loads((runs / f"{v}_seed{seed}_cfg{k}.json").read_text()) for k in range(len(CNN_GRID))]
            best = min(all_runs, key=lambda r: r["val_log_loss"])
            preds[v] = preds.event_id.map(dict(zip(best["event_id"], best["pred"])))
            assert preds[v].notna().all()
            hparams[seed][v] = {x: best[x] for x in ("lr", "batch_size", "weight_decay", "dropout", "val_log_loss", "best_epoch", "epochs_run")}
            curves[seed][v] = best["curve"]
        preds.to_csv(out / f"preds_seed{seed}.csv", index=False)
    json.dump(hparams, open(out / "hparams.json", "w"), indent=2)
    json.dump(curves, open(out / "curves.json", "w"))


if __name__ == "__main__":
    runs.mkdir(parents=True, exist_ok=True)
    load_images()                                     # render the cache once, before the workers start
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        jobs = [ex.submit(run, s, v, k) for k in range(len(CNN_GRID)) for s in SEEDS for v in VARIANTS]
        for i, j in enumerate(as_completed(jobs), 1):
            name, minutes = j.result()
            print(f"{i}/{len(jobs)} {name} {minutes:.1f} min (total {(time.time() - t0) / 60:.0f} min)", flush=True)
    collect()
    print("done")
