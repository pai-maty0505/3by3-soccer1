#!/usr/bin/env python3
"""biped-pass-shoot の方策（走りながら蹴る run_kick。左右対称の包みつき）を、numpy だけで動かせる形（npz）にする。biped-pass-shoot の .venv で動かす。
    cd ../biped-pass-shoot && .venv/bin/python ../3by3-soccer/scripts/export_pps.py pass12 ../3by3-soccer/models/pps_pass12.npz
中身：観測の正規化（mean・std）、方策の層（W・b）、観測と行動の左右反転（s_perm・s_sign・a_perm・a_sign）、学習の設定の一部、
確かめ用の観測と、元の方策（JAX）の出力（test_obs・test_act）。"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts/rl")
import policy as pl  # noqa: E402
import t1  # noqa: E402
from brax.io import model as brax_model  # noqa: E402

name, dst = sys.argv[1], Path(sys.argv[2])
pol, cfg, env = pl.load(name)
params = brax_model.load_params(str(pl.ROOT / "models" / name / "params.pkl"))
norm, layers = params[0], params[1]["params"]
names = sorted(layers, key=lambda n: int(n.split("_")[1]))
out = dict(mean=np.asarray(norm.mean["state"]), std=np.asarray(norm.std["state"]))
for i, n in enumerate(names):
    out[f"W{i}"], out[f"b{i}"] = np.asarray(layers[n]["kernel"]), np.asarray(layers[n]["bias"])
sp, ss = env.obs_mirror()["state"]
ap, as_ = t1.act_mirror(env.mj_model)
out.update(s_perm=np.asarray(sp), s_sign=np.asarray(ss, np.float32), a_perm=np.asarray(ap), a_sign=np.asarray(as_, np.float32))
tm = t1.build_model()
out["ctrl0"] = t1.home_qpos()[7:7 + tm.nu][t1.ACT0:t1.ACT0 + t1.N_ACT]
c = json.loads((pl.ROOT / "models" / name / "config.json").read_text())["env"]
for k in ("duty", "action_scale", "kick_lead", "kick_vt_obs"):
    out[k] = np.array(c[k])
out["kick_vy"], out["kick_wz"] = np.array(c["kick_vy"]), np.array(c["kick_wz"])
rng = np.random.default_rng(0)
out["test_obs"] = (out["mean"] + out["std"] * rng.normal(size=(8, out["mean"].shape[0]))).astype(np.float32)
out["test_act"] = np.stack([pol(o) for o in out["test_obs"]])
np.savez(dst, **out)
print(dst, {k: np.shape(v) for k, v in out.items()})
