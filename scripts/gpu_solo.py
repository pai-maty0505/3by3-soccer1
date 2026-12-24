#!/usr/bin/env python3
"""GPU の MuJoCo（MuJoCo Warp）で、1 体の試験（solo.py の --ball truth と同じ）を、種の数だけの場面を同時に動かす。

学習し直す前の確かめ：GPU の MuJoCo でも、清華大学の方策が CPU の MuJoCo と同じくらいゴールできるかを見る。
- 置き方・終わり方（ゴール・自分のゴール・倒れた・40 秒）・ボールの床での減速は solo.py・scene.step と同じ。
- ボールは、正解の位置を、カメラの視野に入っている時だけ渡す（solo.py の truth。調べるためだけ。GPU では目の画像はまだ使わない）。
- 方策も GPU の PyTorch でまとめて動かす。
    .venv-gpu/bin/python scripts/gpu_solo.py --seeds 1 48 --name gpu_solo_truth
"""
import argparse
import json
import sys
import time
from pathlib import Path

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scene  # noqa: E402
import solo  # noqa: E402
import tsinghua  # noqa: E402

DECIM = 10                                        # 方策 1 回あたりの物理のステップ（0.02 秒 ÷ 0.002 秒）


def quat2mat(q):
    """(n, 4) の四元数（w, x, y, z）→ (n, 3, 3) の回転行列。"""
    w, x, y, z = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).view(-1, 3, 3)


def run(seeds, seconds, nconmax, njmax, trace=None, weights=None):
    """trace：リストを渡すと、1 つ目の場面の胴の位置 (時刻, x, y, z) を方策 1 回ごとに入れる（CPU と比べるため）。"""
    dev = "cuda"
    _, m = scene.build(ball_pos=(0.0, 0.0), field=True, n_robots=1, wall_h=solo.WALL_H, goal_h=solo.GOAL_H)
    q0, c0 = scene.stand_state(m, ("",))
    k = tsinghua.TsinghuaKicker(m, None, "", ball="truth")
    k.engage()                                    # 15 関節の強さ（全部の場面で同じ）
    n = len(seeds)
    ball = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "ball")
    bq, bv = m.jnt_qposadr[m.body_jntadr[ball]], m.jnt_dofadr[m.body_jntadr[ball]]
    qinit = np.tile(q0, (n, 1))
    for i, s in enumerate(seeds):                 # solo.run と同じ乱数の使い方
        rng = np.random.default_rng(s)
        rxy, bxy, yaw = solo.place(rng), solo.place(rng), rng.uniform(-np.pi, np.pi)
        qinit[i, k.qadr] = tsinghua.DEFAULT
        qinit[i, k.tq:k.tq + 2] = rxy
        qinit[i, k.tq + 3:k.tq + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        qinit[i, bq:bq + 3] = [bxy[0], bxy[1], scene.BALL_R]
    d0 = mujoco.MjData(m)
    d0.qpos[:], d0.ctrl[:] = q0, c0
    mujoco.mj_forward(m, d0)
    wm = mjw.put_model(m)
    wd = mjw.put_data(m, d0, nworld=n, nconmax=nconmax, njmax=njmax)
    qpos, qvel, ctrl = wp.to_torch(wd.qpos), wp.to_torch(wd.qvel), wp.to_torch(wd.ctrl)
    xpos, xquat, xfrc = wp.to_torch(wd.xpos), wp.to_torch(wd.xquat), wp.to_torch(wd.xfrc_applied)
    qpos.copy_(torch.tensor(qinit, dtype=qpos.dtype, device=dev))
    mjw.forward(wm, wd)

    model = tsinghua.load_model(weights).to(dev)
    f32 = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=dev)
    qadr, dadr, act = (torch.tensor(a, device=dev) for a in (k.qadr, k.dadr, k.act))
    default, goal = f32(tsinghua.DEFAULT), f32([scene.FIELD_X, 0.0])
    cam_off = f32([0.07, 0.0, 0.11])
    nobs = model.nobs                            # p1c（59）：最後は蹴る強さ kick_v / 8（シュートの強さ。p1c・p1d は 8、p1e は 4.5）
    stacked = torch.zeros(n, tsinghua.NUM_STACK, nobs, device=dev)
    ball_buf = torch.zeros(n, tsinghua.DELAY, 3, device=dev)
    actions = torch.zeros(n, 15, device=dev)
    targets = default.expand(n, 15).clone()
    end = ["time"] * n
    t_end = torch.full((n,), seconds, device=dev)
    alive = torch.ones(n, dtype=torch.bool, device=dev)
    vmax = torch.zeros(n, device=dev)
    seen_sum, seen_n = torch.zeros(n, device=dev), torch.zeros(n, device=dev)
    mass, dt = float(m.body_mass[ball]), float(m.opt.timestep)
    nsteps = int(round(seconds / dt))
    t0 = time.time()
    with wp.ScopedStream(wp.stream_from_torch()):
        for it in range(nsteps):
            t = it * dt
            bp = qpos[:, bq:bq + 3]
            tz = xpos[:, k.trunk, 2]
            goal_now = (bp[:, 0] > scene.FIELD_X + scene.BALL_R) & (bp[:, 1].abs() < scene.GOAL_Y)
            own_now = (bp[:, 0] < -scene.FIELD_X - scene.BALL_R) & (bp[:, 1].abs() < scene.GOAL_Y)
            fall_now = tz < solo.FALL_Z
            done = alive & (goal_now | own_now | fall_now)
            if done.any():
                for i in done.nonzero().flatten().tolist():
                    end[i] = "goal" if goal_now[i] else "own_goal" if own_now[i] else "fall"
                t_end[done] = t
                alive &= ~done
                if not alive.any():
                    break
            if it % DECIM == 0:                       # tsinghua.TsinghuaKicker.step と同じ観測
                p = qpos[:, k.tq:k.tq + 3]
                q = qpos[:, k.tq + 3:k.tq + 7]
                yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
                cy, sy = torch.cos(yaw), torch.sin(yaw)
                Ryaw = torch.stack([cy, sy, -sy, cy], -1).view(n, 2, 2)
                R = quat2mat(q)
                Rh = quat2mat(xquat[:, k.head])
                cam = xpos[:, k.head] + Rh @ cam_off
                v = (Rh.transpose(1, 2) @ (bp - cam).unsqueeze(-1)).squeeze(-1)
                rel = (bp[:, :2] - p[:, :2]).norm(dim=-1)
                seen = ((v[:, 0] > 0) & (rel < 11) & (torch.atan2(v[:, 1], v[:, 0]).abs() < np.radians(87) / 2)
                        & (torch.atan2(v[:, 2], v[:, 0]).abs() < np.radians(58) / 2)).float()
                obs = torch.zeros(n, nobs, device=dev)
                if nobs == tsinghua.NOBS + 1:
                    obs[:, tsinghua.NOBS] = getattr(model, "shot_v", 8.0) / 8.0
                obs[:, 0:3] = -R[:, 2, :]
                obs[:, 3:6] = qvel[:, k.tv + 3:k.tv + 6]
                obs[:, 6:9] = ball_buf[:, -1]
                obs[:, 9:11] = (Ryaw @ (goal - p[:, :2]).unsqueeze(-1)).squeeze(-1)
                obs[:, 11], obs[:, 12] = cy, sy
                obs[:, 13:28] = qpos[:, qadr] - default
                obs[:, 28:43] = qvel[:, dadr] * 0.1
                obs[:, 43:58] = actions
                if it == 0:
                    stacked[:] = obs.unsqueeze(1)
                stacked = torch.cat([obs.unsqueeze(1), stacked[:, :-1]], 1)
                ball_buf = torch.cat([ball_buf[:, :1], ball_buf[:, :-1]], 1)
                if (it // DECIM) % 2 == 0:
                    ball_buf[:, 0, 0:2] = seen.unsqueeze(-1) * (Ryaw @ (bp[:, :2] - p[:, :2]).unsqueeze(-1)).squeeze(-1)
                    ball_buf[:, 0, 2] = seen
                with torch.no_grad():
                    a = model(obs, stacked)
                actions = a.clamp(-1.0, 1.0)
                targets = default + actions
                seen_sum += seen * alive
                seen_n += alive
                if trace is not None:
                    trace.append((round(t, 2), *qpos[0, k.tq:k.tq + 3].tolist()))
            ctrl[:, act] = targets
            # scene.ball_floor_friction：床の上のボールに、進む向きと逆の一定の減速
            vb = qvel[:, bv:bv + 2]
            sp = vb.norm(dim=-1)
            on = (bp[:, 2] < scene.BALL_R + 0.002) & (sp > 1e-9)
            F = mass * torch.clamp(sp / dt, max=scene.ROLL_DECEL)
            xfrc[:, ball] = 0.0
            xfrc[:, ball, :2] = torch.where(on.unsqueeze(-1), -F.unsqueeze(-1) * vb / sp.clamp(min=1e-9).unsqueeze(-1), 0.0)
            mjw.step(wm, wd)
            qpos[:, bq + 2] = scene.BALL_R
            qvel[:, bv + 2] = 0.0
            vmax = torch.where(alive, torch.maximum(vmax, qvel[:, bv:bv + 2].norm(dim=-1)), vmax)
    torch.cuda.synchronize()
    wall = time.time() - t0
    seen_r = (seen_sum / seen_n.clamp(min=1)).cpu().numpy()
    recs = [dict(seed=s, ball_mode="truth", end=end[i], t=round(float(t_end[i]), 2), first_touch=None,
                 ball_vmax=round(float(vmax[i]), 2), seen=round(float(seen_r[i]), 3), ball_err_med=None)
            for i, s in enumerate(seeds)]
    return recs, wall, int(wp.to_torch(wd.nacon).max()) if hasattr(wd, "nacon") else None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs=2, type=int, default=[1, 48])
    ap.add_argument("--seconds", type=float, default=40.0)
    ap.add_argument("--name", default="gpu_solo_truth")
    ap.add_argument("--nconmax", type=int, default=64)
    ap.add_argument("--njmax", type=int, default=512)
    ap.add_argument("--weights", default=None, help="重みのファイル（なければ清華大学の重み）")
    a = ap.parse_args()
    seeds = list(range(a.seeds[0], a.seeds[1] + 1))
    recs, wall, ncon = run(seeds, a.seconds, a.nconmax, a.njmax, weights=a.weights)
    for r in recs:
        print(r)
    outd = scene.ROOT / "out" / "eval" / a.name
    outd.mkdir(parents=True, exist_ok=True)
    json.dump(recs, open(outd / "runs.json", "w"))
    txt = solo.summary(recs, a.name, "truth（GPU の MuJoCo Warp）", a.seconds)
    txt += f"\n同時に動かした場面：{len(seeds)}。かかった時間：{wall:.0f} 秒\n"
    (outd / "summary.md").write_text(txt)
    print(txt, "接触の数（最大）:", ncon)
