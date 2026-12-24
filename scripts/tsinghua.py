#!/usr/bin/env python3
# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# Copyright (c) 2026, Tsinghua University and ByteDance Ltd.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# 3by3-soccer：観測の作り方などを清華大学の upstream/code/play_mujoco.py から写して直したもの。
# S1 の方策（観測 71 個：ほかのロボット・蹴る強さ・行って待つの合図・自分の位置を足したもの）も動かせるようにした（2026-12-14）。
# 条件の文はリポジトリの LICENSE-tsinghua にある。
"""清華大学の方策（upstream/code/logs/model.pth）を、2-by-2-soccer の T1（MuJoCo Menagerie の t1.xml、腕も関節あり）で動かす。

方策は 1 秒に 50 回、首 2・腰 1・脚 12 の 15 関節の目標角度を出す（腕は使わない。立つ姿勢に保つ）。観測は 58 個：
  胴から見た重力の向き 3・胴の角速度 3・ボール（胴から見た前・横 m、見えているか 0/1）3・ゴール（胴から見た前・横 m）2・
  胴の向き cos/sin 2・15 関節の角度（立つ姿勢から）・15 関節の速さ × 0.1・前回の出力 15
と、その 50 回分の記録。観測の作り方は upstream/code/play_mujoco.py に合わせた（ボールは 2 回に 1 回だけ新しくし、5 回分遅らせて渡す）。

ボールの位置は、目（track_ball.Eyes：左右のカメラの画像で橙色の塊を探す）とカルマンフィルタ（track_ball.BallFilter）で求める。
どちらかの目にボールが映っていれば「見えている」とし、フィルタの推定を渡す。シミュレーターの正解は審判と記録にだけ使う。
自分の位置と向き（ゴールの向きを出すため）はシミュレーターから取る（2-by-2-soccer の頭脳と同じ）。
"""
import os
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch
import yaml

import scene
import track_ball

UP = scene.ROOT / "upstream" / "code"
sys.path.insert(0, str(UP / "utils"))
from model import ActorCritic  # noqa: E402

JOINTS = ["AAHead_yaw", "Head_pitch", "Waist"] + [f"{s}_{j}" for s in ("Left", "Right")
                                                  for j in ("Hip_Pitch", "Hip_Roll", "Hip_Yaw", "Knee_Pitch", "Ankle_Pitch", "Ankle_Roll")]
DEFAULT = np.array([0, 0, 0] + [-0.2, 0, 0, 0.4, -0.25, 0] * 2, np.float32)
KP = np.array([50, 50, 200] + [200, 200, 200, 200, 50, 50] * 2, np.float32)
KD = np.array([1, 1, 5] + [5, 5, 5, 5, 1, 1] * 2, np.float32)
DT_POLICY = 0.02
NUM_STACK, NOBS, DELAY = 50, 58, 6
FOV_H = float(os.environ.get("M0_FOV", 87))   # truth の時（調べるためだけ）の横の視野（度）。目のカメラは横 約 90°（scene.EYE_FOVY 60°・2208×1242）


def load_model(weights=None):
    """weights：重みのファイル（リポジトリの根からの場所）。なければ清華大学の重み（upstream/code/logs/model.pth）。
    観測の数は重みから決める（58 なら清華大学の T1.yaml、ほかは configs/team.yaml に観測の数を入れて作る）。model.nobs に入れて返す。"""
    path = scene.ROOT / weights if weights else UP / "logs" / "model.pth"
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck["model"]
    shot_v = 8.0                                  # p1e など、学習の設定に shot_speed があれば、その真ん中をシュートの強さの決まりにする
    if isinstance(ck.get("cfg"), str) and (scene.ROOT / ck["cfg"]).exists():
        e = yaml.load(open(scene.ROOT / ck["cfg"], encoding="utf-8").read(), Loader=yaml.FullLoader).get("env", {})
        if "shot_speed" in e:
            shot_v = float(sum(e["shot_speed"]) / 2)
    cfg = yaml.load(open(UP / "envs" / "T1.yaml", encoding="utf-8").read(), Loader=yaml.FullLoader)
    nobs = sd["encoder.0.weight"].shape[1] // cfg["runner"]["num_stack"]
    if nobs != NOBS:
        cfg = yaml.load(open(scene.ROOT / "configs" / "team.yaml", encoding="utf-8").read(), Loader=yaml.FullLoader)
        cfg["env"]["num_observations"] = nobs
    model = ActorCritic(cfg)
    ms = model.state_dict()
    sd = {k: v for k, v in sd.items() if k not in ms or ms[k].shape == v.shape}   # 形の合わないもの（学習でしか使わない critic）は読まない
    model.load_state_dict(sd, strict=False)
    model.eval()
    model.nobs = nobs
    model.shot_v = shot_v
    return model


class TsinghuaKicker:
    """1 体ぶん。prefix：ロボットの名前の頭。goal：蹴り込むゴールの真ん中（部屋の座標 x, y）。狙う所を変える時は goal に別の点を入れる。
    frame：方策に渡す胴の向き（cos/sin）の基準。
      'world'  部屋の向きのまま（学習の時と同じく、ゴールが +x にある時に合う）
      'kick'   ボールから goal へ向かう向きを +x と見なして、胴の向きをその分回して渡す（ゴールの位置は胴から見た値なので変わらない）。
               学習の時の「ゴールは +x の向きにある」と食い違わないようにするため
      'team'   攻める向きを +x とした向き（S1 の学習の場と同じ。attack = −1 のチームは π 回す）
    extra：S1 の方策（観測が 58 より多い）の時、足した観測を返す関数 extra(d, p, yaw) → (others, tail)。
      others：ほかのロボット（味方が先、相手は近い順）の (胴から見た前・横 m、見えたか) を並べたもの。ボールと同じく 2 回に 1 回新しくし、遅らせて渡す
      tail：蹴る強さ ÷ 8（行って待つ時は 0）・行って待つの合図・自分の位置（チームの座標、7 m・4.5 m で割る）
    ball：'eyes'（目とフィルタ）か 'truth'（調べるためだけ：正解の位置を、カメラの視野に入っている時だけ渡す。play_mujoco.py と同じ）"""

    def __init__(self, m, model, prefix="", goal=(scene.FIELD_X, 0.0), ball="eyes", renderer=None, frame="world", attack=1.0, extra=None):
        self.m, self.model, self.prefix, self.goal, self.ball_mode = m, model, prefix, np.array(goal, float), ball
        self.frame, self.attack, self.extra = frame, attack, extra
        self.nobs = getattr(model, "nobs", NOBS)
        self.kick_v = getattr(model, "shot_v", 8.0)   # p1c（観測 59）：蹴る強さ m/s。観測の最後に kick_v / 8 を入れる（決まりはシュートの強さ：p1c・p1d は 8、p1e は 4.5）
        jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, prefix + n) for n in JOINTS]
        self.qadr = np.array([m.jnt_qposadr[j] for j in jid])
        self.dadr = np.array([m.jnt_dofadr[j] for j in jid])
        self.act = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, prefix + n) for n in JOINTS])
        self.trunk = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, prefix + scene.TORSO)
        tj = m.body_jntadr[self.trunk]
        self.tq, self.tv = m.jnt_qposadr[tj], m.jnt_dofadr[tj]
        self.head = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, prefix + scene.HEAD)
        self.eyes = track_ball.Eyes(m, prefix, renderer=renderer) if ball == "eyes" else None
        self.kf = track_ball.BallFilter()
        self.saved = None
        self.reset()

    def reset(self):
        self.actions = np.zeros(15, np.float32)
        self.stacked = np.zeros((NUM_STACK, self.nobs), np.float32)
        self.ball_buf = np.zeros((DELAY, 3), np.float32)
        self.others_buf = None
        self.targets = DEFAULT.copy()
        self.t_next, self.n = None, 0
        self.log = []                                           # 記録：(時刻, 見えたか, 渡したボールの位置（部屋）, 正解)

    def engage(self):
        """15 関節の強さを、方策を学習した時の値にする（元の値は覚えておく）。"""
        m = self.m
        self.saved = (m.actuator_gainprm[self.act].copy(), m.actuator_biasprm[self.act].copy())
        m.actuator_gainprm[self.act, 0] = KP
        m.actuator_biasprm[self.act, 1] = -KP
        m.actuator_biasprm[self.act, 2] = -KD

    def release(self):
        if self.saved is not None:
            self.m.actuator_gainprm[self.act], self.m.actuator_biasprm[self.act] = self.saved
            self.saved = None

    def pose(self, d):
        q = d.qpos[self.tq + 3:self.tq + 7]
        yaw = np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
        return d.qpos[self.tq:self.tq + 3].copy(), float(yaw)

    def see_ball(self, d, p, yaw, ball_true):
        """(見えたか, 部屋の座標のボールの位置 x, y)。"""
        if self.ball_mode == "truth":
            hq = d.xquat[self.head]
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, hq)
            cam = d.xpos[self.head] + R.reshape(3, 3) @ np.array([0.07, 0.0, 0.11])
            v = R.reshape(3, 3).T @ (ball_true - cam)                       # 頭の座標（+x 前・+y 左・+z 上）
            fwd, left, up = v
            rel = np.hypot(*(ball_true[:2] - p[:2]))
            ok = fwd > 0 and rel < 11 and abs(np.arctan2(left, fwd)) < np.radians(getattr(self, "fov_h", FOV_H)) / 2 and abs(np.arctan2(up, fwd)) < np.radians(58) / 2
            return float(ok), ball_true[:2]
        e = self.eyes.look(d)
        if e["pos"] is not None:
            self.kf.update(d.time, e["pos"], float(np.linalg.norm(e["pos"] - d.xpos[self.head])))
        else:
            self.kf.predict(d.time)
        seen = (e["det"]["left_eye"] is not None or e["det"]["right_eye"] is not None) and self.kf.x is not None
        return float(seen), (self.kf.x[:2].copy() if self.kf.x is not None else np.zeros(2))

    def step(self, d, ball_true=None):
        """毎ステップ呼ぶ。0.02 秒ごとに方策を動かし、15 関節の目標を d.ctrl に入れる。ball_true は 'truth' の時と記録にだけ使う。"""
        if self.t_next is None or d.time >= self.t_next - 1e-9:
            self.t_next = d.time + DT_POLICY
            p, yaw = self.pose(d)
            cy, sy = np.cos(yaw), np.sin(yaw)
            Ryaw = np.array([[cy, sy], [-sy, cy]])
            q = d.qpos[self.tq + 3:self.tq + 7]
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, q)
            seen, bxy = self.see_ball(d, p, yaw, ball_true)
            self.saw = bool(seen)                                          # 記録・方策の切り替え用（match3v3.py の mixsee）
            obs = np.zeros(self.nobs, np.float32)
            obs[0:3] = R.reshape(3, 3).T @ np.array([0.0, 0.0, -1.0])
            obs[3:6] = d.qvel[self.tv + 3:self.tv + 6]
            obs[6:9] = self.ball_buf[-1]
            obs[9:11] = Ryaw @ (self.goal - p[:2])
            ref = 0.0 if self.attack > 0 or self.frame != "team" else -np.pi
            if self.frame == "kick":                                       # ボール（見えていなければ自分）から goal への向き
                base = bxy if self.kf.x is not None or self.ball_mode == "truth" else p[:2]
                ref = float(np.arctan2(*(self.goal - base)[::-1]))
            obs[11], obs[12] = np.cos(yaw - ref), np.sin(yaw - ref)
            obs[13:28] = d.qpos[self.qadr] - DEFAULT
            obs[28:43] = d.qvel[self.dadr] * 0.1
            obs[43:58] = self.actions
            if self.nobs == NOBS + 1:
                obs[NOBS] = self.kick_v / 8.0
            elif self.nobs == NOBS + 4:                                    # p2：p1 の 59 個＋いちばん近い相手 1 体の [前, 横, 見えたか]（opp_fn が返す。なければ 0）
                obs[NOBS] = self.kick_v / 8.0
                opp = np.asarray(self.opp_fn(d, p, yaw), np.float32) if getattr(self, "opp_fn", None) is not None else np.zeros(3, np.float32)
                if self.others_buf is None:
                    self.others_buf = np.zeros((DELAY, 3), np.float32)
                obs[NOBS + 1:NOBS + 4] = self.others_buf[-1]
                self.others_buf[1:] = self.others_buf[:-1]
                self.others_buf[0] = opp if self.n % 2 == 0 else self.others_buf[1]
            elif self.nobs > NOBS:
                others, tail = self.extra(d, p, yaw)
                if self.others_buf is None:
                    self.others_buf = np.zeros((DELAY, len(others)), np.float32)
                obs[58:58 + len(others)] = self.others_buf[-1]
                obs[58 + len(others):] = tail
                self.others_buf[1:] = self.others_buf[:-1]
                if self.n % 2 == 0:
                    self.others_buf[0] = others
                else:
                    self.others_buf[0] = self.others_buf[1]
            if self.n == 0:
                self.stacked[:] = obs[np.newaxis]
            self.stacked[1:] = self.stacked[:-1]
            self.stacked[0] = obs
            self.ball_buf[1:] = self.ball_buf[:-1]
            if self.n % 2 == 0:
                self.ball_buf[0, 0:2] = seen * (Ryaw @ (bxy - p[:2]))
                self.ball_buf[0, 2] = seen
            with torch.no_grad():
                a = self.model(torch.tensor(obs).unsqueeze(0), torch.tensor(self.stacked).unsqueeze(0)).numpy()[0]
            self.actions[:] = np.clip(a, -1.0, 1.0)
            self.targets = DEFAULT + self.actions
            self.n += 1
            if ball_true is not None:
                self.log.append((round(float(d.time), 2), seen, bxy.round(3).tolist(), np.asarray(ball_true[:2]).round(3).tolist()))
        d.ctrl[self.act] = self.targets
