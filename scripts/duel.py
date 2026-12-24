#!/usr/bin/env python3
"""1 対 1 の試験：清華大学の方策のロボットを 2 体（青・赤）置き、同じボールを取り合わせる。青は +x のゴール、赤は −x のゴールへ蹴り込む。
キーパーはいない。どちらもボールは自分の目で測る（相手の体でボールが隠れることもある）。方策は相手の位置を受け取らない（学習の時は 1 体だけだった）。
胴の向きは、ボールから狙うゴールへの向きを +x と見なして回して渡す（tsinghua.TsinghuaKicker の frame='kick'）。

1 つの種で 1 回：ボールは真ん中のそば（x −0.5〜0.5、y −1〜1 m）。青は x −4〜−2、赤は x 2〜4（y −2〜2）に、ボールの方を向いて（±0.5 rad）立つ。
どちらかのゴール・どちらかが倒れた・30 秒のどれかで終わる（この方策は起き上がれないので、倒れたら終わり）。
倒れた時、その前 1 秒の間に 2 体が触れていれば「ぶつかって倒れた」、触れていなければ「自分だけで倒れた」と数える。
    .venv/bin/python scripts/duel.py --seeds 1 48 --name duel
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

SECONDS = 30.0
TEAM = {"": ("blue", (0.12, 0.30, 0.85, 1), scene.FIELD_X), scene.PREFIX_B: ("red", (0.80, 0.05, 0.20, 1), -scene.FIELD_X)}
NEAR = 0.6                       # 2 体の胴がこれより近い時間を数える


def paint(m, prefix, rgba):
    """ロボットの見た目だけをチームの色に塗る（2-by-2-soccer の match.paint と同じ。当たりの形は変えない）。"""
    for g in range(m.ngeom):
        b = m.geom_bodyid[g]
        n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ""
        if b != 0 and n != "ball" and scene.PREFIXES[scene.robot_index(n)] == prefix and m.geom_contype[g] == 0:
            m.geom_matid[g] = -1
            m.geom_rgba[g] = rgba


def run(seed, model, ball_mode="eyes", frame_cb=None):
    rng = np.random.default_rng(seed)
    _, m = scene.build(ball_pos=(0.0, 0.0), field=True, n_robots=2, wall_h=solo.WALL_H, goal_h=solo.GOAL_H)
    for pre, (_, rgba, _) in TEAM.items():
        paint(m, pre, rgba)
    q0, c0 = scene.stand_state(m, tuple(TEAM))
    d = mujoco.MjData(m)
    d.qpos[:], d.ctrl[:] = q0, c0
    bxy = np.array([rng.uniform(-0.5, 0.5), rng.uniform(-1, 1)])
    ks = {}
    for pre, (_, _, gx) in TEAM.items():
        sx = -1 if gx > 0 else 1                                    # 青は左（x < 0）から
        rxy = np.array([sx * rng.uniform(2, 4), rng.uniform(-2, 2)])
        yaw = float(np.arctan2(*(bxy - rxy)[::-1]) + rng.uniform(-0.5, 0.5))
        k = tsinghua.TsinghuaKicker(m, model, pre, goal=(gx, 0.0), ball=ball_mode, frame="kick")
        d.qpos[k.qadr] = tsinghua.DEFAULT
        d.qpos[k.tq:k.tq + 2] = rxy
        d.qpos[k.tq + 3:k.tq + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        ks[pre] = k
    ball = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "ball")
    bq = m.jnt_qposadr[m.body_jntadr[ball]]
    d.qpos[bq:bq + 3] = [bxy[0], bxy[1], scene.BALL_R]
    mujoco.mj_forward(m, d)
    for k in ks.values():
        k.engage()
    root = {pre: m.body_rootid[k.trunk] for pre, k in ks.items()}
    feet = {pre: {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, pre + f) for f in scene.FEET} for pre in ks}
    end, who, t_contact, near_t, contacts, was_c = "time", None, -1e9, 0.0, 0, False
    touches = {TEAM[p][0]: 0 for p in ks}
    was_t = {p: False for p in ks}
    while d.time < SECONDS:
        bp = d.qpos[bq:bq + 3].copy()
        if abs(bp[1]) < scene.GOAL_Y and abs(bp[0]) > scene.FIELD_X + scene.BALL_R:
            end, who = "goal", "blue" if bp[0] > 0 else "red"
            break
        fallen = [p for p, k in ks.items() if d.xpos[k.trunk, 2] < solo.FALL_Z]
        if fallen:
            end = "fall_contact" if d.time - t_contact <= 1.0 else "fall_self"
            who = "+".join(TEAM[p][0] for p in fallen)
            break
        for k in ks.values():
            k.step(d, ball_true=bp)
        if frame_cb is not None and abs(d.time / 0.02 - round(d.time / 0.02)) < 1e-6:
            frame_cb(m, d, ks)
        scene.step(m, d)
        c_now, t_now = False, {p: False for p in ks}
        for c in d.contact[:d.ncon]:
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            r1, r2 = m.body_rootid[b1], m.body_rootid[b2]
            if {r1, r2} == set(root.values()):
                c_now = True
            for p in ks:
                if ball in (b1, b2) and {b1, b2} & feet[p]:
                    t_now[p] = True
        if c_now:
            t_contact = d.time
            if not was_c:
                contacts += 1
        was_c = c_now
        for p in ks:
            if t_now[p] and not was_t[p]:
                touches[TEAM[p][0]] += 1
            was_t[p] = t_now[p]
        dist = np.hypot(*(d.xpos[ks[""].trunk, :2] - d.xpos[ks[scene.PREFIX_B].trunk, :2]))
        near_t += m.opt.timestep * (dist < NEAR)
    return dict(seed=seed, end=end, who=who, t=round(float(d.time), 2), contacts=contacts, near_s=round(float(near_t), 2),
                touches=touches, ball=bxy.round(2).tolist())


def summary(recs, name):
    n = len(recs)
    g = lambda w: sum(r["end"] == "goal" and r["who"] == w for r in recs)
    fs = [r for r in recs if r["end"] == "fall_self"]
    fc = [r for r in recs if r["end"] == "fall_contact"]
    lines = [f"# {name}", "",
             f"1 対 1（清華大学の方策 2 体、キーパーなし、目で測る）。{SECONDS:.0f} 秒まで。種 {recs[0]['seed']}〜{recs[-1]['seed']}（{n} 回）", "",
             "| 数字 | 値 |", "|---|---|",
             f"| ゴール（青・赤） | {g('blue') + g('red')}/{n}（{g('blue')}・{g('red')}） |",
             f"| ぶつかって倒れた（倒れる前 1 秒に 2 体が触れていた） | {len(fc)}/{n} |",
             f"| 自分だけで倒れた | {len(fs)}/{n} |",
             f"| 時間切れ | {sum(r['end'] == 'time' for r in recs)}/{n} |",
             f"| 終わるまでの時間（中央値） | {np.median([r['t'] for r in recs]):.1f} 秒 |",
             f"| 2 体が触れた回数（中央値・合計） | {np.median([r['contacts'] for r in recs]):.0f}・{sum(r['contacts'] for r in recs)} |",
             f"| 2 体の胴が {NEAR} m より近かった時間（中央値） | {np.median([r['near_s'] for r in recs]):.1f} 秒 |",
             f"| 1 回あたりの足でボールに当たった回数（青・赤、中央値） | {np.median([r['touches']['blue'] for r in recs]):.0f}・{np.median([r['touches']['red'] for r in recs]):.0f} |"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs=2, type=int, default=[1, 48])
    ap.add_argument("--name", default="duel")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--weights", default=None, help="重みのファイル（なければ清華大学の重み）")
    a = ap.parse_args()
    outd = scene.ROOT / "out" / "eval" / a.name
    if a.merge:
        recs = sorted((r for f in outd.glob("runs_*.json") for r in json.load(open(f))), key=lambda r: r["seed"])
        txt = summary(recs, a.name)
        (outd / "summary.md").write_text(txt)
        print(txt)
        sys.exit(0)
    torch.set_num_threads(1)
    model = tsinghua.load_model(a.weights)
    outd.mkdir(parents=True, exist_ok=True)
    recs = []
    for s in range(a.seeds[0], a.seeds[1] + 1):
        r = run(s, model)
        recs.append(r)
        print(r, flush=True)
    json.dump(recs, open(outd / f"runs_{a.seeds[0]}_{a.seeds[1]}.json", "w"))
    print(summary(recs, a.name))
