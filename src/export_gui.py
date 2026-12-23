"""Export the final models to gui/models.js, so that the GUI runs in any browser without Python.

Run src/external_test.py and src/external_cnn.py first (they save the fitted models).
Writes gui/models.js (weights, preprocessing, example shots) and gui/test_vectors.js
(300 tournament shots with the Python predictions, checked by gui/test.html).
"""
import base64
import json

import numpy as np
import pandas as pd
import torch

from cnn import HybridCNN, load_images, predict_cnn
from common import DATA, OUT, ROOT, feature_columns, load_shots
from models import ARCHS, MLP, predict_mlp

FINAL = OUT / "models" / "final"
GUI = ROOT / "gui"
# Real tournament shots (never used for training) offered as starting points in the GUI
EXAMPLES = [
    ("ef86f4d9-7acd-4ed0-a5ec-9129079e8fbe", "World Cup 2022 final: Argentina 2-0 France, 36'"),
    ("03fb2918-e1e7-4ec8-89ff-7bc5531e853d", "World Cup 2022 final: France 2-2 Argentina, 81'"),
    ("8b3b883a-7cca-4677-bfde-e4f9c3ce8aac", "World Cup 2018 final: France 4-1 Croatia, 65'"),
    ("a221a567-b43e-45d6-97f2-07b1cab75d21", "Euro 2020 final: Italy 1-1 England, 67'"),
    ("b4249c3f-4c32-4d2c-bb40-102b5334b3ad", "Euro 2024 final: England 1-1 Spain, 73'"),
    ("2ee94795-57a4-499f-addc-6587c61f7d5e", "AFCON 2023 final: Nigeria header, 38'"),
    ("2243dac2-e1c3-47a3-87b7-5b398c68cf07", "World Cup 2022: Mexico free kick v Saudi Arabia, 52'"),
    ("4f4b1082-2b10-4302-a247-bb1f702f3690", "World Cup 2022: Switzerland chance v Serbia, 57'"),
    ("c8a3baeb-6a18-4b13-a1ba-07bd5b1f9bc5", "World Cup 2022: Canada header v Morocco, 71'"),
]


def arr(a):
    a = np.asarray(a.detach() if torch.is_tensor(a) else a, dtype="<f4")
    return {"shape": list(a.shape), "data": base64.b64encode(a.tobytes()).decode()}


def dense(state, prefix):
    keys = sorted((k for k in state if k.startswith(prefix) and k.endswith(".weight")),
                  key=lambda k: int(k.split(".")[1]))
    return [{"w": arr(state[k]), "b": arr(state[k[:-6] + "bias"])} for k in keys]


def conv(state):
    """Conv + BatchNorm folded into a single convolution with bias."""
    layers = []
    for i, stride in ((0, 2), (3, 2), (6, 1)):
        w, g = state[f"conv.{i}.weight"], state[f"conv.{i + 1}.weight"]
        scale = g / torch.sqrt(state[f"conv.{i + 1}.running_var"] + 1e-5)
        layers.append({"w": arr(w * scale[:, None, None, None]), "stride": stride, "pad": w.shape[-1] // 2,
                       "b": arr(state[f"conv.{i + 1}.bias"] - state[f"conv.{i + 1}.running_mean"] * scale)})
    return layers


def scene(df, i, ff):
    r, k = df.loc[i], ff["shot"] == i
    num, binary, cat = feature_columns(False)
    return {"x": r.x, "y": r.y, **{c: int(r[c]) for c in binary}, **{c: r[c] for c in cat},
            "players": [[round(float(x), 2), round(float(y), 2), int(role)]
                        for (x, y), role in zip(ff["xy"][k], ff["role"][k])],
            "is_goal": int(r.is_goal), "statsbomb_xg": round(float(r.statsbomb_xg), 4)}


if __name__ == "__main__":
    df = load_shots()
    ff = np.load(DATA / "freeze_frames.npz")
    tab = torch.load(FINAL / "tabular.pt", weights_only=False)
    cnns = {v: torch.load(FINAL / f"{v}.pt", weights_only=False) for v in ("CNN-base", "CNN-full")}
    num, binary, cat = feature_columns(True)
    base_num, base_bin, _ = feature_columns(False)
    pre = tab["pre"]
    imputer, scaler = pre.named_transformers_["num"].named_steps.values()
    cats = [list(c) for c in pre.named_transformers_["cat"].categories_]
    names = num + binary + [f"{c}={v}" for c, vs in zip(cat, cats) for v in vs]
    base_idx = [i for i, n in enumerate(names) if n in base_num + base_bin or "=" in n]

    # every final model must have been fitted with the same preprocessing
    probe = df.sample(500, random_state=0)
    assert np.allclose(pre.transform(probe), cnns["CNN-full"]["pre"].transform(probe))
    assert np.allclose(pre.transform(probe)[:, base_idx], cnns["CNN-base"]["pre"].transform(probe))

    models = {
        "num": num, "binary": binary, "cat": dict(zip(cat, cats)), "base_idx": base_idx,
        "median": imputer.statistics_.tolist(), "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
        "logreg": {"w": arr(tab["logreg"].coef_), "b": arr(tab["logreg"].intercept_)},
        "mlps": {a: dense(tab["mlps"][a], "net.") for a in ARCHS},
        "cnns": {v: {"conv": conv(c["state"]), "head": dense(c["state"], "head.")} for v, c in cnns.items()},
        "examples": [{"label": label, **scene(df, df.index[df.event_id == e][0], ff)} for e, label in EXAMPLES],
    }
    (GUI / "models.js").write_text("window.XG_MODELS = " + json.dumps(models) + ";\n", encoding="utf-8")

    # test vectors; shots with a teammate goalkeeper in the frame are skipped (not stored in the npz)
    count = pd.Series(np.bincount(ff["shot"], minlength=len(df)), index=df.index)
    ext = df[(df.subset == "external") & (count == df.ff_n_players)].sample(300, random_state=1)
    X = pre.transform(ext).astype(np.float32)
    img = torch.from_numpy(load_images()[np.sort(ext.index)][np.argsort(np.argsort(ext.index))])
    expected = {"LogReg": tab["logreg"].predict_proba(X)[:, 1]}
    for a in ARCHS:
        m = MLP(X.shape[1], ARCHS[a]["hidden"], ARCHS[a]["dropout"])
        m.load_state_dict(tab["mlps"][a])
        expected[a] = predict_mlp(m, X)
    for v, c in cnns.items():
        Xv = X if v == "CNN-full" else X[:, base_idx]
        m = HybridCNN(Xv.shape[1])
        m.load_state_dict(c["state"])
        expected[v] = predict_cnn(m, img, Xv)
    tests = [{**scene(df, i, ff), "expected": {m: float(p[j]) for m, p in expected.items()}}
             for j, i in enumerate(ext.index)]
    (GUI / "test_vectors.js").write_text("window.XG_TESTS = " + json.dumps(tests) + ";\n", encoding="utf-8")
    print("wrote", GUI / "models.js", (GUI / "models.js").stat().st_size // 1024, "KB")
