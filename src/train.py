"""Phase 4: train all models on the 5 repeated grouped splits.

Usage: python src/train.py [full|noff]
  full : base + freeze-frame features (main experiment)
  noff : base features only (sensitivity analysis, Phase 5.4)
Outputs (outputs/models/<featureset>/):
  preds_seed<s>.csv   test-set predictions of every model (+ StatsBomb xG as reference)
  hparams.json        selected hyper-parameters per seed and model
  curves_seed<s>.json MLP training/validation loss curves of the selected configuration
"""
import json
import sys
import time

import numpy as np
import pandas as pd
import torch

from common import OUT, SEEDS, SPLITS, load_shots
from models import ARCHS, fit_logistic, make_preprocessor, predict_mlp, tune_mlp

FEATURESET = sys.argv[1] if len(sys.argv) > 1 else "full"
use_ff = FEATURESET == "full"
mlps = list(ARCHS) if use_ff else ["MLP-A", "MLP-B"]
out = OUT / "models" / FEATURESET
out.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(4)

df = load_shots()
lg = df[df.subset == "league"].reset_index(drop=True)
hparams = {}
t0 = time.time()
for seed in SEEDS:
    part = pd.read_csv(SPLITS / f"split_seed{seed}.csv")
    d = lg.merge(part, on="match_id")
    tr, va, te = (d[d.set == s] for s in ("train", "val", "test"))
    pre = make_preprocessor(use_ff).fit(tr)                    # training data only
    Xtr, Xva, Xte = (pre.transform(x).astype(np.float32) for x in (tr, va, te))
    ytr, yva = tr.is_goal.to_numpy(), va.is_goal.to_numpy()

    preds = te[["match_id", "event_id", "is_goal", "statsbomb_xg", "distance_m", "angle_deg",
                "dist_bin", "angle_bin", "body_part", "shot_type", "competition"]].copy()
    preds["Constant"] = ytr.mean()
    hp = {"Constant": {"goal_rate": float(ytr.mean())}}

    lr, info = fit_logistic(Xtr, ytr, Xva, yva)
    preds["LogReg"] = lr.predict_proba(Xte)[:, 1]
    hp["LogReg"] = info

    curves = {}
    for arch in mlps:
        model, info, curve = tune_mlp(arch, Xtr, ytr, Xva, yva, seed)
        preds[arch] = predict_mlp(model, Xte)
        hp[arch] = info
        curves[arch] = curve
        print(f"[{FEATURESET}] seed {seed} {arch}: {info}  ({(time.time()-t0)/60:.1f} min)", flush=True)

    preds.to_csv(out / f"preds_seed{seed}.csv", index=False)
    json.dump(curves, open(out / f"curves_seed{seed}.json", "w"))
    hparams[seed] = hp
    print(f"[{FEATURESET}] seed {seed} LogReg: {hp['LogReg']}", flush=True)

json.dump(hparams, open(out / "hparams.json", "w"), indent=2, default=float)
print("done in", round((time.time() - t0) / 60, 1), "min")
