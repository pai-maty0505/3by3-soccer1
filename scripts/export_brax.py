#!/usr/bin/env python3
"""kicker_and_keeper の Brax（JAX）の方策を、numpy だけで動かせる形（npz）にする。kicker_and_keeper の .venv で動かす。
    ../kicker_and_keeper/.venv/bin/python scripts/export_brax.py ../kicker_and_keeper/models/getup_k3 models/getup_k3.npz
中身：観測の正規化（mean・std）と、方策の層（W0・b0 …）。活性化は swish、出力の前半（行動の数）が平均。"""
import json
import sys
from pathlib import Path

import numpy as np
from brax.io import model as brax_model

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
params = brax_model.load_params(str(src / "params.pkl"))
norm, pol = params[0], params[1]
layers = pol["params"]
names = sorted(layers, key=lambda n: int(n.split("_")[1]))
out = dict(mean=np.asarray(norm.mean["state"] if isinstance(norm.mean, dict) else norm.mean),
           std=np.asarray(norm.std["state"] if isinstance(norm.std, dict) else norm.std))
for i, n in enumerate(names):
    out[f"W{i}"], out[f"b{i}"] = np.asarray(layers[n]["kernel"]), np.asarray(layers[n]["bias"])
out["activation"] = np.array(json.loads((src / "config.json").read_text())["network"].get("activation", "swish"))
np.savez(dst, **out)
print(dst, {k: v.shape for k, v in out.items()})
