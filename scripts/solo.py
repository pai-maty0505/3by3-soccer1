#!/usr/bin/env python3
"""1 体の試験：競技場（14 m × 9 m、高さ 1.2 m の板、ゴールの横木 1.5 m）に、清華大学の方策のロボットを 1 体だけ置き、
+x のゴール（x = 7、幅 2.6 m）へ蹴り込ませる。相手・味方・キーパーはいない。

1 つの種で 1 回：ロボットとボールを競技場に置き（場所・向きは種で決める。ゴールの柱から 0.5 m 以内には置かない）、
ゴール・自分のゴール・倒れた・時間切れのどれかまで動かす。ボールは板で跳ね返り、外へは出ない。
  --ball eyes   ボールは目とカルマンフィルタで求める（決まりどおり）
  --ball truth  調べるためだけ：正解の位置を、カメラの視野に入っている時だけ渡す（論文のコードと同じ渡し方）
  --stand       助走なしの蹴りの試験（2-by-2-soccer の README 1.3。measure_clear.py --stand と同じ置き方）：胴は x −3〜0・y −2〜2、
                向き ±0.5 rad。ボールは胴の前 0.3〜0.5 m、左右どちらかの足の線（横 0.106 m ± 3 cm）。ゴールは +x（x = 7）。
                方策は始めから動く（「蹴ると決めた」時刻 = 0 秒）。足がボールに当たるごとに、その 0.25 秒後のボールの速さを測る。
                この方策は、初めは軽く当てて運び、あとで強く蹴ることが多いので、「初めて当てた時」と「初めて強く蹴った時
                （0.25 秒後に 5 m/s 以上）」の両方を数える。強く蹴って 3 秒・倒れた・10 秒の時間切れで終わる
    .venv/bin/python scripts/solo.py --seeds 1 48 --ball eyes --name solo_eyes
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
import tsinghua  # noqa: E402

WALL_H, GOAL_H = 1.2, 1.5
FALL_Z = 0.45
POST_CLEAR = 0.5
FOOT_Y = 0.106                      # 2-by-2-soccer の match.SHOOT["foot_y"]
STAND_AFTER, STAND_MAX = 3.0, 10.0


def stand_place(rng):
    """measure_clear.stand_place と同じ（乱数の使い方も同じ）。"""
    px, py, yaw = rng.uniform(-3.0, 0.0), rng.uniform(-2.0, 2.0), rng.uniform(-0.5, 0.5)
    side = int(rng.integers(2))
    fwd, lat = rng.uniform(0.3, 0.5), (1 if side == 0 else -1) * FOOT_Y + rng.uniform(-0.03, 0.03)
    c, s_ = np.cos(yaw), np.sin(yaw)
    return np.array([px + c * fwd - s_ * lat, py + s_ * fwd + c * lat]), np.array([px, py]), yaw


def place(rng):
    while True:
        xy = np.array([rng.uniform(-scene.FIELD_X + 1, scene.FIELD_X - 1), rng.uniform(-scene.FIELD_Y + 1, scene.FIELD_Y - 1)])
        if all(np.hypot(xy[0] - sx * scene.FIELD_X, xy[1] - sy * scene.GOAL_Y) > POST_CLEAR for sx in (1, -1) for sy in (1, -1)):
            return xy


def run(seed, model, ball_mode, seconds, frame_cb=None, stand=False):
    rng = np.random.default_rng(seed)
    _, m = scene.build(ball_pos=(0.0, 0.0), field=True, n_robots=1, wall_h=WALL_H, goal_h=GOAL_H)
    q0, c0 = scene.stand_state(m, ("",))
    d = mujoco.MjData(m)
    d.qpos[:], d.ctrl[:] = q0, c0
    k = tsinghua.TsinghuaKicker(m, model, "", ball=ball_mode)
    d.qpos[k.qadr] = tsinghua.DEFAULT
    if stand:
        bxy, rxy, yaw = stand_place(rng)
        seconds = STAND_MAX
    else:
        rxy, bxy, yaw = place(rng), place(rng), rng.uniform(-np.pi, np.pi)
    d.qpos[k.tq:k.tq + 2] = rxy
    d.qpos[k.tq + 3:k.tq + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    ball = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "ball")
    bq, bv = m.jnt_qposadr[m.body_jntadr[ball]], m.jnt_dofadr[m.body_jntadr[ball]]
    d.qpos[bq:bq + 3] = [bxy[0], bxy[1], scene.BALL_R]
    mujoco.mj_forward(m, d)
    k.engage()
    feet = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f) for f in scene.FEET}
    end, touch_t, vmax, touches = "time", None, 0.0, 0
    was_touch, fell_after, hits, pend = False, False, [], []
    strong = lambda: next((h for h in hits if h[1] >= 5.0), None)
    while d.time < seconds:
        if stand and strong() is not None and d.time >= strong()[0] + STAND_AFTER:
            end = "kicked"
            break
        bp = d.qpos[bq:bq + 3].copy()
        if bp[0] > scene.FIELD_X + scene.BALL_R and abs(bp[1]) < scene.GOAL_Y:
            end = "goal"
            break
        if bp[0] < -scene.FIELD_X - scene.BALL_R and abs(bp[1]) < scene.GOAL_Y:
            end = "own_goal"
            break
        if d.xpos[k.trunk, 2] < FALL_Z:
            end = "fall"
            fell_after = touch_t is not None
            break
        k.step(d, ball_true=bp)
        if frame_cb is not None and abs(d.time / 0.02 - round(d.time / 0.02)) < 1e-6:
            frame_cb(m, d, k)
        scene.step(m, d)
        t_now = False
        for c in d.contact[:d.ncon]:
            bb = {m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]}
            if ball in bb and bb & feet:
                t_now = True
        if t_now and not was_touch:
            touches += 1
            touch_t = touch_t if touch_t is not None else round(float(d.time), 2)
            pend.append(round(float(d.time), 2))
        was_touch = t_now
        while pend and d.time >= pend[0] + 0.25:
            hits.append((pend.pop(0), round(float(np.linalg.norm(d.qvel[bv:bv + 2])), 2)))
        vmax = max(vmax, float(np.linalg.norm(d.qvel[bv:bv + 2])))
    lg = k.log
    seen = float(np.mean([r[1] for r in lg])) if lg else 0.0
    err = [np.hypot(r[2][0] - r[3][0], r[2][1] - r[3][1]) for r in lg if r[1] > 0]
    return dict(seed=seed, ball_mode=ball_mode, end=end, t=round(float(d.time), 2), first_touch=touch_t, touches=touches,
                ball_vmax=round(vmax, 2), v_kick=hits[0][1] if hits else None, hits=hits[:20],
                strong_t=strong()[0] if strong() else None, strong_v=strong()[1] if strong() else None, fell_after=fell_after, stand=stand, seen=round(seen, 3), ball_err_med=round(float(np.median(err)), 3) if err else None,
                robot=rxy.round(2).tolist(), ball=bxy.round(2).tolist(), yaw=round(float(yaw), 3))


def summary_stand(recs, name, ball_mode):
    n = len(recs)
    v = [r["v_kick"] for r in recs if r["v_kick"] is not None]
    t = [r["first_touch"] for r in recs if r["first_touch"] is not None]
    fell = [r for r in recs if r["end"] == "fall"]
    st = [r["strong_t"] for r in recs if r.get("strong_t") is not None]
    sv = [r["strong_v"] for r in recs if r.get("strong_v") is not None]
    nb = [sum(h[0] < r["strong_t"] for h in r["hits"]) for r in recs if r.get("strong_t") is not None]
    lines = [f"# {name}", "",
             f"助走なしの蹴りの試験（清華大学の方策・1 体）。ボール：{ball_mode}。種 {recs[0]['seed']}〜{recs[-1]['seed']}（{n} 回）", "",
             "| 項目 | 結果 |", "|---|---|",
             f"| 足がボールに当たった | {len(t)}/{n} |",
             f"| 当てた 0.25 秒後のボールの速さ（基準：中央値 5 m/s 以上） | 中央値 {np.median(v):.2f} m/s（{min(v):.1f}〜{max(v):.1f}） |" if v else "| 当てた 0.25 秒後のボールの速さ | なし |",
             f"| 始めてから当てるまで（基準：中央値 1.0 秒以下） | 中央値 {np.median(t):.2f} 秒（{min(t):.2f}〜{max(t):.2f}） |" if t else "| 始めてから当てるまで | なし |",
             f"| 強く蹴った（0.25 秒後に 5 m/s 以上）| {len(st)}/{n} |",
             f"| 始めてから強く蹴るまで | 中央値 {np.median(st):.2f} 秒（{min(st):.2f}〜{max(st):.2f}） |" if st else "| 始めてから強く蹴るまで | なし |",
             f"| 強く蹴った 0.25 秒後のボールの速さ | 中央値 {np.median(sv):.2f} m/s |" if sv else "| 強く蹴った 0.25 秒後のボールの速さ | なし |",
             f"| 強く蹴るまでに当てた回数（中央値） | {np.median(nb):.0f} 回 |" if nb else "| 強く蹴るまでに当てた回数 | なし |",
             f"| 倒れた（基準：5 % 以下） | {len(fell)}/{n}（当てる前 {sum(not r['fell_after'] for r in fell)}・当てた後 {sum(r['fell_after'] for r in fell)}） |",
             f"| 強く蹴って 3 秒たった・時間切れ | {sum(r['end'] == 'kicked' for r in recs)}・{sum(r['end'] == 'time' for r in recs)} |",
             f"| そのままゴールに入った | {sum(r['end'] == 'goal' for r in recs)} |"]
    return "\n".join(lines) + "\n"


def summary(recs, name, ball_mode, seconds):
    n = len(recs)
    c = lambda e: sum(r["end"] == e for r in recs)
    tg = [r["t"] for r in recs if r["end"] == "goal"]
    ft = [r["first_touch"] for r in recs if r["first_touch"] is not None]
    lines = [f"# {name}", "",
             f"清華大学の方策・1 体・14 m × 9 m の競技場。ボール：{ball_mode}。1 回 {seconds:.0f} 秒まで。種 {recs[0]['seed']}〜{recs[-1]['seed']}（{n} 回）", "",
             "| 数字 | 値 |", "|---|---|",
             f"| ゴール | {c('goal')}/{n} |",
             f"| 自分のゴールへ | {c('own_goal')}/{n} |",
             f"| 倒れた | {c('fall')}/{n} |",
             f"| 時間切れ | {c('time')}/{n} |",
             f"| ゴールまでの時間（中央値） | {np.median(tg):.1f} 秒 |" if tg else "| ゴールまでの時間（中央値） | なし |",
             f"| 初めてボールに触れるまで（中央値） | {np.median(ft):.1f} 秒 |" if ft else "| 初めてボールに触れるまで（中央値） | なし |",
             f"| ボールの速さの最大（中央値） | {np.median([r['ball_vmax'] for r in recs]):.2f} m/s |",
             f"| ボールが見えていた割合（中央値） | {np.median([r['seen'] for r in recs]) * 100:.0f} % |"]
    errs = [r["ball_err_med"] for r in recs if r["ball_err_med"] is not None]
    if errs:
        lines.append(f"| 渡したボールの位置の誤差（中央値） | {np.median(errs) * 100:.1f} cm |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs=2, type=int, default=[1, 48])
    ap.add_argument("--ball", choices=["eyes", "truth"], default="eyes")
    ap.add_argument("--seconds", type=float, default=40.0)
    ap.add_argument("--name", default=None)
    ap.add_argument("--stand", action="store_true")
    ap.add_argument("--merge", action="store_true", help="out/eval/<name>/runs_*.json を合わせて summary.md を書く")
    ap.add_argument("--weights", default=None, help="重みのファイル（なければ清華大学の重み）")
    a = ap.parse_args()
    name = a.name or f"solo_{a.ball}"
    outd = scene.ROOT / "out" / "eval" / name
    if a.merge:
        recs = sorted((r for f in outd.glob("runs_*.json") for r in json.load(open(f))), key=lambda r: r["seed"])
        txt = (summary_stand(recs, name, recs[0]["ball_mode"]) if recs[0].get("stand")
               else summary(recs, name, recs[0]["ball_mode"], a.seconds))
        (outd / "summary.md").write_text(txt)
        print(txt)
        sys.exit(0)
    torch.set_num_threads(1)
    model = tsinghua.load_model(a.weights)
    outd.mkdir(parents=True, exist_ok=True)
    recs = []
    for s in range(a.seeds[0], a.seeds[1] + 1):
        r = run(s, model, a.ball, a.seconds, stand=a.stand)
        recs.append(r)
        print(r, flush=True)
    json.dump(recs, open(outd / f"runs_{a.seeds[0]}_{a.seeds[1]}.json", "w"))
    print(summary_stand(recs, name, a.ball) if a.stand else summary(recs, name, a.ball, a.seconds))
