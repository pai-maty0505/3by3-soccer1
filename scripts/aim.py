#!/usr/bin/env python3
"""1 体の試験：狙う所を変えられるか。方策に「ゴールの位置」として、本当のゴールではない点 T を渡し、ボールが T へ行くかを見る。

場面（14 m × 9 m の競技場、相手なし）：ボールは真ん中のそば（x, y とも −1〜1 m）。T はボールから 4 m、向き α（部屋の +x から 0・±45・±90・±135・180°）。
ロボットはボールから 1.5〜3 m のどこか、向きはばらばら。ボールは目で測る。T に印は置かない（方策は T を数として受け取るだけ）。
終わり：ボールが T から 1 m 以内を通った・倒れた・20 秒。

測るもの：
  初めの蹴り：足がボールに当たって 0.25 秒後に 2 m/s 以上になった最初の当たり。その時のボールの進む向きと、当たった所から T への向きの差
  T に届いた：ボールが T から 1 m 以内を通った
  --frame world：胴の向きは部屋の向きのまま渡す。kick：ボールから T への向きを +x と見なして回して渡す（tsinghua.TsinghuaKicker）
    .venv/bin/python scripts/aim.py --frame kick --seeds 1 48 --name aim_kick
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scene  # noqa: E402
import solo  # noqa: E402
import tsinghua  # noqa: E402

ANGLES = [0, 45, -45, 90, -90, 135, -135, 180]
DIST_T, REACH, SECONDS, KICK_V = 4.0, 1.0, 20.0, 2.0


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def run(seed, model, ball_mode, frame, frame_cb=None):
    rng = np.random.default_rng(seed)
    _, m = scene.build(ball_pos=(0.0, 0.0), field=True, n_robots=1, wall_h=solo.WALL_H, goal_h=solo.GOAL_H)
    q0, c0 = scene.stand_state(m, ("",))
    d = mujoco.MjData(m)
    d.qpos[:], d.ctrl[:] = q0, c0
    bxy = rng.uniform(-1, 1, 2)
    alpha = float(np.radians(ANGLES[int(rng.integers(len(ANGLES)))]))
    T = bxy + DIST_T * np.array([np.cos(alpha), np.sin(alpha)])
    r, br = rng.uniform(1.5, 3.0), rng.uniform(-np.pi, np.pi)
    rxy = bxy + r * np.array([np.cos(br), np.sin(br)])
    yaw = rng.uniform(-np.pi, np.pi)
    k = tsinghua.TsinghuaKicker(m, model, "", goal=T, ball=ball_mode, frame=frame)
    d.qpos[k.qadr] = tsinghua.DEFAULT
    d.qpos[k.tq:k.tq + 2] = rxy
    d.qpos[k.tq + 3:k.tq + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    ball = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "ball")
    bq, bv = m.jnt_qposadr[m.body_jntadr[ball]], m.jnt_dofadr[m.body_jntadr[ball]]
    d.qpos[bq:bq + 3] = [bxy[0], bxy[1], scene.BALL_R]
    mujoco.mj_forward(m, d)
    k.engage()
    feet = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f) for f in scene.FEET}
    end, was, pend, kick, dmin = "time", False, [], None, 1e9
    while d.time < SECONDS:
        bp = d.qpos[bq:bq + 3].copy()
        dmin = min(dmin, float(np.hypot(*(bp[:2] - T))))
        if dmin <= REACH:
            end = "reach"
            break
        if d.xpos[k.trunk, 2] < solo.FALL_Z:
            end = "fall"
            break
        k.step(d, ball_true=bp)
        if frame_cb is not None and abs(d.time / 0.02 - round(d.time / 0.02)) < 1e-6:
            frame_cb(m, d, k, T)
        scene.step(m, d)
        now = any(ball in {m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]} and
                  {m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]} & feet for c in d.contact[:d.ncon])
        if now and not was:
            pend.append((float(d.time), d.qpos[bq:bq + 2].copy()))
        was = now
        while pend and d.time >= pend[0][0] + 0.25:
            t0, p0 = pend.pop(0)
            v = d.qvel[bv:bv + 2].copy()
            if kick is None and np.linalg.norm(v) >= KICK_V:
                err = wrap(np.arctan2(v[1], v[0]) - np.arctan2(*(T - p0)[::-1]))
                kick = dict(t=round(t0, 2), v=round(float(np.linalg.norm(v)), 2), err=round(float(np.degrees(err)), 1))
    return dict(seed=seed, frame=frame, ball_mode=ball_mode, alpha=round(float(np.degrees(alpha))), end=end, t=round(float(d.time), 2),
                dmin=round(dmin, 2), kick=kick, ball=bxy.round(2).tolist(), target=T.round(2).tolist(), robot=rxy.round(2).tolist(),
                yaw=round(float(yaw), 3))


def summary(recs, name):
    n = len(recs)
    lines = [f"# {name}", "",
             f"狙う所を変える試験（清華大学の方策・1 体）。胴の向き：{recs[0]['frame']}。ボール：{recs[0]['ball_mode']}。"
             f"T はボールから {DIST_T:.0f} m。種 {recs[0]['seed']}〜{recs[-1]['seed']}（{n} 回）", "",
             "| T の向き（部屋の +x から） | 回数 | T に届いた（1 m 以内） | 倒れた | 初めの蹴りの向きの差（中央値の大きさ） | 差が 20° 以内 |",
             "|---|---|---|---|---|---|"]
    groups = [("0°", [0]), ("45°", [45, -45]), ("90°", [90, -90]), ("135°", [135, -135]), ("180°", [180, -180])]
    for lab, al in groups + [("全部", None)]:
        g = [r for r in recs if al is None or r["alpha"] in al]
        if not g:
            continue
        e = [abs(r["kick"]["err"]) for r in g if r["kick"]]
        lines.append(f"| {lab} | {len(g)} | {sum(r['end'] == 'reach' for r in g)} | {sum(r['end'] == 'fall' for r in g)} | "
                     + (f"{np.median(e):.0f}°（{len(e)} 回蹴った） | {sum(x <= 20 for x in e)}/{len(e)} |" if e else "なし | — |"))
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs=2, type=int, default=[1, 48])
    ap.add_argument("--ball", choices=["eyes", "truth"], default="eyes")
    ap.add_argument("--frame", choices=["world", "kick"], default="kick")
    ap.add_argument("--name", default=None)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--weights", default=None, help="重みのファイル（なければ清華大学の重み）")
    a = ap.parse_args()
    name = a.name or f"aim_{a.frame}_{a.ball}"
    outd = scene.ROOT / "out" / "eval" / name
    if a.merge:
        recs = sorted((r for f in outd.glob("runs_*.json") for r in json.load(open(f))), key=lambda r: r["seed"])
        txt = summary(recs, name)
        (outd / "summary.md").write_text(txt)
        print(txt)
        sys.exit(0)
    torch.set_num_threads(1)
    model = tsinghua.load_model(a.weights)
    outd.mkdir(parents=True, exist_ok=True)
    recs = []
    for s in range(a.seeds[0], a.seeds[1] + 1):
        r = run(s, model, a.ball, a.frame)
        recs.append(r)
        print(r, flush=True)
    json.dump(recs, open(outd / f"runs_{a.seeds[0]}_{a.seeds[1]}.json", "w"))
    print(summary(recs, name))
