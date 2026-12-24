#!/usr/bin/env python3
# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# Copyright (c) 2026, Tsinghua University and ByteDance Ltd.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# 3by3-soccer：清華大学の upstream/code/play_mujoco.py を写し、画面を出す所を除いて直したもの。
# 条件の文はリポジトリの LICENSE-tsinghua にある。
"""清華大学の方策（upstream/code/logs/model.pth）を、論文のコードと同じ場面（resources/T1.xml・14 m × 9 m・ゴールは x = 7、幅 2.6 m）で
画面なしに動かす。upstream/code/play_mujoco.py の中身をそのまま写し、画面を出す所だけを除いた。
ボールは play_mujoco.py と同じく、シミュレーターの正解の位置をカメラの視野で見えた時だけ渡す（この試験は論文の場面の確かめ。
2 対 2 の場面へ入れる時は、目で求めた位置に替える）。

1 つの種で 1 回：ロボットとボールを競技場に置いて（向きも種で決める）、ゴール・外へ出た・倒れた・時間切れのどれかまで動かす。
    .venv/bin/python scripts/play_upstream.py --seeds 1 48 --seconds 30
"""
import argparse
import json
import os
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch
import yaml

UP = Path(__file__).resolve().parent.parent / "upstream" / "code"
sys.path.insert(0, str(UP / "utils"))
from model import ActorCritic  # noqa: E402


def quat_rotate_inverse(q, v):
    q_w = q[-1]
    q_vec = q[:3]
    a = v * (2.0 * q_w**2 - 1.0)
    b = np.cross(q_vec, v) * (q_w * 2.0)
    c = q_vec * (np.dot(q_vec, v) * 2.0)
    return a - b + c


def quat_mul(q1, q2):
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array([w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2])


def load():
    cfg = yaml.load(open(UP / "envs" / "T1.yaml", encoding="utf-8").read(), Loader=yaml.FullLoader)
    model = ActorCritic(cfg)
    model.load_state_dict(torch.load(UP / "logs" / "model.pth", map_location="cpu", weights_only=True)["model"], strict=False)
    model.eval()
    return cfg, model


def run(seed, cfg, model, seconds):
    rng = np.random.default_rng(seed)
    m = mujoco.MjModel.from_xml_path(str(UP / cfg["asset"]["mujoco_file"]))
    m.opt.timestep = cfg["sim"]["dt"]
    d = mujoco.MjData(m)
    mujoco.mj_resetData(m, d)
    default = np.zeros(m.nu, np.float32)
    kp = np.zeros(m.nu, np.float32)
    kd = np.zeros(m.nu, np.float32)
    for i in range(m.nu):
        an = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
        default[i] = next((v for k, v in cfg["init_state"]["default_joint_angles"].items() if k in an),
                          cfg["init_state"]["default_joint_angles"]["default"])
        k = next(k for k in cfg["control"]["stiffness"] if k in an)
        kp[i], kd[i] = cfg["control"]["stiffness"][k], cfg["control"]["damping"][k]
    nobs, fov = cfg["env"]["num_observations"], cfg["asset"]["camera_fov"]
    actions = np.zeros(cfg["env"]["num_actions"], np.float32)
    stacked = np.zeros((cfg["runner"]["num_stack"], nobs), np.float32)
    targets = default.copy()
    ball_buf = np.zeros((cfg["randomization"]["ball_delay_step"]["range"][0], 3), np.float32)

    yaw = rng.uniform(0, 2 * np.pi)
    d.qpos[0:7] = [rng.uniform(-7, 7), rng.uniform(-4.5, 4.5), 0.72, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    d.qpos[7:22] = default
    d.qpos[22:29] = [rng.uniform(-7, 7), rng.uniform(-4.5, 4.5), 0.1, 1, 0, 0, 0]
    mujoco.mj_forward(m, d)
    start = dict(robot=d.qpos[0:2].tolist(), ball=d.qpos[22:24].tolist(), yaw=float(yaw))
    end, it, touch_t = "time", 0, None
    feet = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in cfg["asset"]["foot_names"]]
    ball_b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "ball")
    vmax = 0.0
    with torch.no_grad():
        while d.time < seconds:
            dof_pos = d.qpos.astype(np.float32)[7:22]
            dof_vel = d.qvel.astype(np.float32)[6:21]
            base_pos = d.sensor("position").data.astype(np.float32)
            base_quat = d.sensor("orientation").data[[1, 2, 3, 0]].astype(np.float32)
            ang_vel = d.sensor("angular-velocity").data.astype(np.float32)
            cam_pos = d.sensor("camera_position").data.astype(np.float32)
            cam_quat = d.sensor("camera_orientation").data[[1, 2, 3, 0]].astype(np.float32)
            grav = quat_rotate_inverse(base_quat, np.array([0.0, 0.0, -1.0]))
            ball_pos = d.qpos.astype(np.float32)[22:25]
            if base_pos[2] < cfg["rewards"]["terminate_height"]:
                end = "fall"
                break
            if abs(ball_pos[0]) > 7 or abs(ball_pos[1]) > 4.5:
                end = "goal" if ball_pos[0] > 7 and abs(ball_pos[1]) < 1.3 else "out"
                break
            sy = 2.0 * (base_quat[3] * base_quat[2] + base_quat[0] * base_quat[1])
            cy = base_quat[3] ** 2 + base_quat[0] ** 2 - base_quat[1] ** 2 - base_quat[2] ** 2
            byaw = np.arctan2(sy, cy)
            R = np.array([[cy, sy], [-sy, cy]])
            rel_ball = R @ (ball_pos - base_pos)[0:2]
            rel_goal = R @ (np.array([7, 0]) - base_pos[0:2])
            b2c = quat_rotate_inverse(quat_mul(cam_quat, [0.5, 0.5, 0.5, 0.5]), ball_pos - cam_pos)
            seen = float((b2c[2] > 0) & (np.linalg.norm(rel_ball) < 11)
                         & (abs(np.arctan2(b2c[0], b2c[2])) < 0.5 * fov[0] / 180 * np.pi)
                         & (abs(np.arctan2(b2c[1], b2c[2])) < 0.5 * fov[1] / 180 * np.pi))
            if it % cfg["control"]["decimation"] == 0:
                obs = np.zeros(nobs, np.float32)
                obs[0:3] = grav * cfg["normalization"]["gravity"]
                obs[3:6] = ang_vel * cfg["normalization"]["ang_vel"]
                obs[6:9] = ball_buf[-1, :]
                obs[9:11] = rel_goal
                obs[11], obs[12] = np.cos(byaw), np.sin(byaw)
                obs[13:28] = (dof_pos - default) * cfg["normalization"]["dof_pos"]
                obs[28:43] = dof_vel * cfg["normalization"]["dof_vel"]
                obs[43:58] = actions
                if it == 0:
                    stacked[:] = obs[np.newaxis, :]
                stacked[1:, :] = stacked[:-1, :]
                stacked[0, :] = obs
                ball_buf[1:, :] = ball_buf[:-1, :]
                if (it // cfg["control"]["decimation"]) % 2 == 0:
                    ball_buf[0, 0:2] = seen * rel_ball
                    ball_buf[0, 2] = seen
                actions[:] = model(torch.tensor(obs).unsqueeze(0), torch.tensor(stacked).unsqueeze(0)).numpy()
                actions[:] = np.clip(actions, -cfg["normalization"]["clip_actions"], cfg["normalization"]["clip_actions"])
                targets[:] = default + cfg["control"]["action_scale"] * actions
            d.ctrl = np.clip(kp * (targets - dof_pos) - kd * dof_vel, m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1])
            mujoco.mj_step(m, d)
            if touch_t is None:
                for c in d.contact[:d.ncon]:
                    bb = {m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]}
                    if ball_b in bb and bb & set(feet):
                        touch_t = float(d.time)
            vmax = max(vmax, float(np.linalg.norm(d.qvel[21:23])))
            it += 1
    return dict(seed=seed, end=end, t=round(float(d.time), 2), first_touch=touch_t, ball_vmax=round(vmax, 2), **start)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs=2, type=int, default=[1, 48])
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--out", default="out/eval/upstream/runs.json")
    a = ap.parse_args()
    torch.set_num_threads(1)
    cfg, model = load()
    recs = []
    for s in range(a.seeds[0], a.seeds[1] + 1):
        r = run(s, cfg, model, a.seconds)
        recs.append(r)
        print(r, flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(recs, open(a.out, "w"))
    n = len(recs)
    c = lambda e: sum(r["end"] == e for r in recs)
    tg = [r["t"] for r in recs if r["end"] == "goal"]
    ft = [r["first_touch"] for r in recs if r["first_touch"] is not None]
    txt = "\n".join([
        "# upstream", "",
        f"清華大学の方策・1 体・論文のコードの場面（14 m × 9 m、板なし）。ボールは正解の位置を視野に入っている時だけ渡す（play_mujoco.py と同じ）。"
        f"1 回 {a.seconds:.0f} 秒まで。種 {recs[0]['seed']}〜{recs[-1]['seed']}（{n} 回）", "",
        "| 数字 | 値 |", "|---|---|",
        f"| ゴール | {c('goal')}/{n} |", f"| 外へ出た | {c('out')}/{n} |", f"| 倒れた | {c('fall')}/{n} |", f"| 時間切れ | {c('time')}/{n} |",
        f"| ゴールまでの時間（中央値） | {np.median(tg):.1f} 秒 |" if tg else "| ゴールまでの時間（中央値） | なし |",
        f"| 初めてボールに触れるまで（中央値） | {np.median(ft):.1f} 秒 |" if ft else "| 初めてボールに触れるまで（中央値） | なし |",
        f"| ボールの速さの最大（中央値） | {np.median([r['ball_vmax'] for r in recs]):.2f} m/s |"]) + "\n"
    (Path(a.out).parent / "summary.md").write_text(txt)
    print(txt)
