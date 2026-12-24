# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# Copyright (c) 2026, Tsinghua University and ByteDance Ltd.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# 3by3-soccer：清華大学の upstream/code/envs/t1.py・utils/motion.py・utils/wrapper.py を、Isaac Gym から GPU の MuJoCo（MuJoCo Warp）へ
# 移して直したもの（2026-12-12）。直した所：
#   - 場面は 3by3-soccer の競技場（scripts/scene.py：14 m × 9 m・板 1.2 m・ゴール 2.6 m × 1.5 m）と T1（MuJoCo Menagerie、腕も関節あり）。
#     床は平ら（元はでこぼこの地面）。ボールは板で跳ね返り、外へ出ない（元は外へ出たら終わり）。自分のゴールに入ったら終わり
#   - ボールは跳ねず床を転がり、一定の減速（scene.ball_floor_friction）。元のボールの摩擦の力のゆさぶりの代わりに、減速の大きさを ±20 % ゆさぶる
#   - 関節は位置のアクチュエータ（試合と同じ）。強さ（kp・kd）は清華大学の値。力の上限は t1.xml の actuatorfrcrange（URDF の effort と同じ）
#   - 体がぶつかった（collision のほうび）は、接触の力ではなく、ペナルティーの部品の当たりの形が何かに触れているかで数える
#   - 足の速さは、足の位置の差から求める
#   - お手本の動きの足の位置は、pinocchio ではなく MuJoCo の運動学で求める
#   - 足の摩擦のゆさぶりは 0.5〜1.2（試合の 1.0 を含む）。床の摩擦は 0.5（MuJoCo は 2 つの摩擦の大きいほうを使うため）
#   - S1（2026-12-12）：1 つの場面に何体でも置ける（青・赤。全員を同じ方策で動かす）。ほかのロボットの観測、狙う所（横 ±1 m・味方へのパス）と
#     蹴る強さの観測、ほうび 6 種（bump・keeper_area・crowd・kick_speed・goto_distance・goto_hold）、行って待つ場面、倒れたロボットだけの置き直しを足した（KickEnv の説明）

import csv
import os
import sys
from pathlib import Path

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import scene  # noqa: E402

JOINTS = ["AAHead_yaw", "Head_pitch", "Waist"] + [f"{s}_{j}" for s in ("Left", "Right")
                                                  for j in ("Hip_Pitch", "Hip_Roll", "Hip_Yaw", "Knee_Pitch", "Ankle_Pitch", "Ankle_Roll")]
WALL_H, GOAL_H = 1.2, 1.5
SPAWN_MARGIN = 0.5                 # 板からこれだけ離して置く


def apply_randomization(tensor, params, return_noise=False):
    """upstream/code/utils/utils.py と同じ（torch の tensor だけ）。"""
    if params is None:
        return (tensor, torch.full_like(tensor, 0.5)) if return_noise else tensor
    if params["distribution"] == "gaussian":
        mu, var = params["range"]
        noise = torch.randn_like(tensor)
        noise_val = mu + var * noise
    else:
        lower, upper = params["range"]
        noise = torch.rand_like(tensor)
        noise_val = lower + (upper - lower) * noise
    result = tensor + noise_val if params["operation"] == "additive" else tensor * noise_val
    return (result, noise) if return_noise else result


# ---------- 四元数（MuJoCo の順：w, x, y, z） ----------
def quat_to_mat(q):
    w, x, y, z = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(*q.shape[:-1], 3, 3)


def rot_inv(q, v):
    return (quat_to_mat(q).transpose(-1, -2) @ v.unsqueeze(-1)).squeeze(-1)


def rot(q, v):
    return (quat_to_mat(q) @ v.unsqueeze(-1)).squeeze(-1)


def quat_yaw(q):
    w, x, y, z = q.unbind(-1)
    return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def quat_mul(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def euler_xyz(q):
    w, x, y, z = q.unbind(-1)
    roll = torch.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = torch.asin((2 * (w * y - z * x)).clamp(-1, 1))
    return roll, pitch, quat_yaw(q)


class Motion:
    """お手本の人の動き（upstream/code/data/*.csv）。AMP の比べ役に渡す 41 個と、始めの姿勢（reference state init）。"""

    def __init__(self, cfg, m, idx, device):
        self.cfg, self.device = cfg, device
        path = Path(cfg["motion"]["motion_path"])
        files = sorted(p for p in path.iterdir() if not p.name.startswith(".")) if path.is_dir() else [path]
        rows, valid, start = [], [], 0
        for f in files:
            with open(f) as fh:
                a = np.array(list(csv.reader(fh))[1:], dtype=np.float32)
            rows.append(a)
            valid.append(np.arange(start, start + len(a) - 1))
            start += len(a)
        o = np.concatenate(rows)
        self.valid_idxs = torch.tensor(np.concatenate(valid), device=device)
        quat = o[:, [6, 3, 4, 5]]                                   # x, y, z, w → w, x, y, z
        data = np.zeros((len(o), cfg["env"]["num_amp_obs"]), np.float32)
        Rm = quat_to_mat(torch.tensor(quat)).numpy()
        data[:, 0:3] = np.einsum("nji,j->ni", Rm, np.array([0, 0, -1.0], np.float32))
        data[:, 3:9] = o[:, 7:13]
        data[:, 9:35] = o[:, 13:39]
        d = mujoco.MjData(m)                                        # 足の位置：胴を原点に置いて運動学を解く
        d.qpos[:] = m.qpos0
        for i in range(len(o)):
            d.qpos[idx["tq"]:idx["tq"] + 7] = [0, 0, 0, 1, 0, 0, 0]
            d.qpos[idx["qadr"][2:]] = o[i, 13:26]
            d.qpos[idx["qadr"][:2]] = 0.0
            mujoco.mj_kinematics(m, d)
            data[i, 35:38] = d.xpos[idx["feet"][0]] - d.xpos[idx["trunk"]]
            data[i, 38:41] = d.xpos[idx["feet"][1]] - d.xpos[idx["trunk"]]
        self.base_height = torch.tensor(o[:, 2], device=device)
        self.base_quat = torch.tensor(quat, device=device)
        self.data = torch.tensor(data, device=device)

    def sample_batch(self, n, vx=None, yaw=None):
        """vx=(lo, hi)：胴の前への速さがこの間の姿勢だけから選ぶ（歩いている所から始める）。yaw：向き（なければばらばら）。"""
        v = self.valid_idxs
        if vx is not None:
            v = v[(self.data[v, 3] > vx[0]) & (self.data[v, 3] < vx[1])]
        i = v[torch.randint(0, len(v), (n,), device=self.device)]
        if yaw is None:
            yaw = torch.rand(n, device=self.device) * (2 * np.pi)
        else:                                            # お手本の向きを引いて、胴の向きを yaw にする
            yaw = yaw - quat_yaw(self.base_quat[i])
        yq = torch.stack([torch.cos(yaw / 2), torch.zeros_like(yaw), torch.zeros_like(yaw), torch.sin(yaw / 2)], 1)
        return {"base_height": self.base_height[i], "base_quat": quat_mul(yq, self.base_quat[i]),
                "base_lin_vel": self.data[i, 3:6], "base_ang_vel": self.data[i, 6:9],
                "dof_pos": self.data[i, 9:22], "dof_vel": self.data[i, 22:35]}

    def _pack(self, i):
        return torch.cat((self.data[i, 0:22], self.data[i, 22:35] * self.cfg["normalization"]["dof_vel"], self.data[i, 35:41]), -1)

    def feed_forward_generator(self, num_mini_batch, mini_batch_size):
        for _ in range(num_mini_batch):
            i = self.valid_idxs[torch.randint(0, len(self.valid_idxs), (mini_batch_size,), device=self.device)]
            yield self._pack(i), self._pack(i + 1)


class KickEnv:
    """1 つの場面に R 体（env.robots_per_world、1 なら清華大学の T1 と同じ 1 体）＋ボールを置き、num_envs 体を GPU で同時に動かす。

    num_envs はロボット（学習の 1 人分）の数で、場面の数は num_envs / R。R が 2 以上の時は、前の半分が青（+x を攻める）、後ろの半分が赤
    （−x を攻める）で、全員を同じ方策で動かす。観測・ほうびは、それぞれのロボットの「攻める向きが +x になる座標」（チームの座標）で作る。
    R が 2 以上の時の足し（S1）：
      - 観測：ほかのロボット（味方が先、相手は近い順）の、胴から見た位置（雑音・視野・遅れつき）と見えたかどうか。1 体 3 個
      - 評価役の観測：ほかのロボットの、胴から見た正しい位置。1 体 2 個
      - ロボットが倒れたら、そのロボットだけを空いている所に置き直す。点が入った（ボールがゴールに 50 回）・時間切れの時は、場面ごと置き直す
      - 狙う所：ゴールの線の上の横 ±target_y（場面を置き直すたびに、ロボットごとに選ぶ）。relative_goal_pos と goal_distance はここを使う
      - パス：pass_prob の割合で、狙う所を味方（今の位置）にし、強さを pass_speed（3〜4 m/s）にする。味方がボールに一番近くなったらシュートに戻る
      - 観測の最後に、蹴る強さ（m/s ÷ 8。シュートは 1）を 1 個足す。評価役の観測にも足す
      - パスの正確さ（S2）：kick_aim_pass 倍だけ、パスの横ずれの罰を強くする。pass_reach：パスが 3 秒以内に受け手の pass_reach_dist 以内に来たらほうび。
        pass_dir：パスを蹴った時の向きが狙いから pass_dir_deg 以内ならほうび
      - 行って待つ：goto_prob の割合で、relative_goal_pos を「行く点」にし、そこへ行ってボールの方を向いて止まる（キーパーの位置取り・パスの
        受け手・2 m 離れて待つ時のため）。観測の最後に合図（1 なら行って待つ）を 1 個足す（評価役にも）。点で goto_hold 秒止まったら、ボールを狙う形に戻る
      - ゴール前で待つ：goto_front_prob の割合で、行く点を相手のゴール前（goto_front_pt：x 3.0・横 ±1.2 m のそば）にする（パスの受け手）
      - 遠くのボールが飛ぶ：ball_fly_prob の割合の場面で、ボールをどちらかのキーパーエリアの縁の 0.3〜1.5 m 前に置き、反対側へ ball_fly_speed
        （8〜10 m/s）で転がす所から始める（試合で、キーパーの蹴り出しのたびに待つ役が向き直り続けて倒れた）
      - くっついて待つ：goto_close_prob の割合で、場面の始めに行って待つになった 1 体のそば 0.3〜0.6 m に相手を 1 体置き、相手も行って待つ
        （別の点へ）にする（試合で、追っていた 2 体がくっついたまま待つに替わって離れられず、ぶつかって倒れた）
      - 受けてシュート：recv_prob の割合の場面で、ゴール前の 1 体へ、ボールが 2〜6 m 手前から recv_speed（1.5〜3.5 m/s）で転がってくる所から始める
      - キーパーのパス：kclear_prob の割合の場面で、自分のエリアの中・そばに止まったボールを、5〜8 m 前の味方へ kclear_speed（4〜6 m/s）で蹴る（エリアの罰なし）
      - キーパーの練習：keeper_prob の割合で、各チームの 1 体目をキーパーにする。自分のゴールの前の点（keeper_box）へ行って待ち、点は
        keeper_hop 秒ごとに 0.3〜2 m 動く（ボールの通り道へ素早く動いて止まる。ユーザー 12/15）。キーパーエリアの罰はなし
      - キーパーが戻る練習：keeper_far_prob の割合で、キーパーを場面の始めにゴールから keeper_far（3〜5 m）前に置く（ユーザー 12/16）。
        keeper_far_walk [lo, hi] があれば、自分のゴールから離れる向きに lo〜hi m/s で歩いている姿勢から始める
      - 味方の見たボール：mate_ball_prob の割合で、自分の視野の外でも味方の視野の中なら、ボールの位置を「見えた」として渡す（ユーザー 12/16）
    """

    def __init__(self, cfg, num_envs, device="cuda:0"):
        self.cfg, self.num_envs, self.device = cfg, num_envs, device
        N, dev = num_envs, device
        R = cfg["env"].get("robots_per_world", 1)
        assert N % R == 0
        W = N // R
        self.R, self.W = R, W
        _, m = scene.build(ball_pos=(0.0, 0.0), field=True, n_robots=R, wall_h=WALL_H, goal_h=GOAL_H)
        self.m = m
        pres = scene.PREFIXES[:R]
        name = lambda t, i: mujoco.mj_id2name(m, t, i) or ""
        jid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
        bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
        T = lambda x: torch.tensor(np.array(x, dtype=np.int64), device=dev)
        trunk_r = [bid(p + scene.TORSO) for p in pres]
        jid_r = [[jid(p + n) for n in JOINTS] for p in pres]
        # ロボットごとの番地の表（R 行）→ 学習の 1 人分ごと（N 行）
        ar = torch.arange(N, device=dev)
        self.wid, self.rid = ar // R, ar % R
        nblue = max(R // 2, 1)
        self.team = torch.where(self.rid < nblue, 1.0, -1.0)
        rid = self.rid
        self.tq_a = T([m.jnt_qposadr[m.body_jntadr[b]] for b in trunk_r])[rid]
        self.tv_a = T([m.jnt_dofadr[m.body_jntadr[b]] for b in trunk_r])[rid]
        self.qadr_a = T([[m.jnt_qposadr[j] for j in js] for js in jid_r])[rid]
        self.dadr_a = T([[m.jnt_dofadr[j] for j in js] for js in jid_r])[rid]
        self.act_a = T([[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, p + n) for n in JOINTS] for p in pres])[rid]
        self.trunk_a = T(trunk_r)[rid]
        qblk, vblk = [], []                              # ロボットごとの qpos・qvel のひと続きの番地（腕も含む）
        for tb in trunk_r:
            js = [j for j in range(m.njnt) if m.body_rootid[m.jnt_bodyid[j]] == m.body_rootid[tb]]
            q0_, q1_ = m.jnt_qposadr[js[0]], m.jnt_qposadr[js[-1]] + (7 if m.jnt_type[js[-1]] == 0 else 1)
            v0_, v1_ = m.jnt_dofadr[js[0]], m.jnt_dofadr[js[-1]] + (6 if m.jnt_type[js[-1]] == 0 else 1)
            assert all(m.jnt_type[j] in (2, 3) for j in js[1:]) and m.jnt_type[js[0]] == 0
            qblk.append(list(range(q0_, q1_)))
            vblk.append(list(range(v0_, v1_)))
        self.qblk_a, self.vblk_a = T(qblk)[rid], T(vblk)[rid]
        self.head_a = T([bid(p + scene.HEAD) for p in pres])[rid]
        self.feet_a = T([[bid(p + f) for f in scene.FEET] for p in pres])[rid]
        self.ar3, self.ar6, self.ar7 = (torch.arange(k, device=dev) for k in (3, 6, 7))
        # ほかのロボット：味方が先、そのあと相手（相手の順は観測を作る時に近い順に並べ直す）
        others = []
        for r in range(R):
            t = r < nblue
            others.append([s for s in range(R) if s != r and (s < nblue) == t] + [s for s in range(R) if (s < nblue) != t])
        self.n_mates = max(nblue - 1, 0) if R > 1 else 0
        self.others_a = (self.wid * R).unsqueeze(-1) + T(others).reshape(R, R - 1)[rid] if R > 1 else torch.zeros(N, 0, dtype=torch.long, device=dev)
        self.ball = bid("ball")
        self.bq, self.bv = int(m.jnt_qposadr[m.body_jntadr[self.ball]]), int(m.jnt_dofadr[m.body_jntadr[self.ball]])
        idx = dict(tq=int(m.jnt_qposadr[m.body_jntadr[trunk_r[0]]]), qadr=np.array([m.jnt_qposadr[j] for j in jid_r[0]]),
                   feet=[bid(f) for f in scene.FEET], trunk=trunk_r[0])
        self.num_obs, self.num_critic_obs = cfg["env"]["num_observations"], cfg["env"]["num_critic_obs"]
        self.num_privileged_obs, self.num_amp_obs = cfg["env"]["num_privileged_obs"], cfg["env"]["num_amp_obs"]
        # p2：R が 2 以上でも p1 の観測の形（58 + 蹴る強さ）を使い、その後ろに近い相手 opp_obs 体（胴から見た前・横・見えたか）を足す
        # （S1 の others と同じ作り。味方・行って待つの合図・自分の位置はなし）。試合の作業 12/18：相手に当たらずにボールを奪う
        self.opp_obs = int(cfg["env"].get("opp_obs", 0)) if R > 1 else 0
        self.kv_obs = (R == 1 or self.opp_obs > 0) and bool(cfg["env"].get("kick_v_obs", False))   # P1 の 1 体で、蹴る強さ（kick_v / 8）を観測の最後に足す（p1c）
        if self.opp_obs:
            self.n_extra, n_crit = int(self.kv_obs) + 3 * self.opp_obs, 70 + int(self.kv_obs) + 2 * self.opp_obs
        else:
            self.n_extra = 3 * (R - 1) + (4 if R > 1 else 0) + int(self.kv_obs)
            n_crit = 70 + 2 * (R - 1) + (4 if R > 1 else 0) + int(self.kv_obs)
        assert self.num_obs == 58 + self.n_extra and self.num_critic_obs == n_crit, "観測の数が robots_per_world と合わない"
        self.num_actions = cfg["env"]["num_actions"]
        self.dt = cfg["control"]["decimation"] * cfg["sim"]["dt"]
        assert abs(m.opt.timestep - cfg["sim"]["dt"]) < 1e-9
        self.goal_x = scene.FIELD_X
        # キーパーエリアの奥行き・半分の幅（env.area_dims、なければ scene の 3 m × 6 m）。area_off：キッカーが入れない所なし（_in_area はいつも偽）。
        # ユーザー 12/18 09:03「小さくする」（1 m × 4 m：area_dims [1.0, 2.0]）、09:07「実際には、プレーヤーが入れないエリアはないそうです」
        self.area_d, self.area_y = cfg["env"].get("area_dims", [scene.AREA_D, scene.AREA_Y])
        self.area_off = bool(cfg["env"].get("area_off", False))
        self.dof_pos_limits = torch.tensor(m.jnt_range[jid_r[0]], dtype=torch.float, device=dev)
        pen_r = []
        for r, tb in enumerate(trunk_r):
            pen_r.append([b for b in range(m.nbody) if any(s in name(mujoco.mjtObj.mjOBJ_BODY, b) for s in cfg["rewards"]["penalize_contacts_on"])
                          and m.body_rootid[b] == m.body_rootid[tb]])
        self.pen_a = T(pen_r)[rid]
        self.geom_body = torch.tensor(m.geom_bodyid, device=dev)
        root_robot = {m.body_rootid[tb]: r for r, tb in enumerate(trunk_r)}
        self.geom_robot = T([root_robot.get(m.body_rootid[m.geom_bodyid[g]], -1) for g in range(m.ngeom)])
        feet_all = [b for fs in [[bid(p + f) for f in scene.FEET] for p in pres] for b in fs]
        foot_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] in feet_all and m.geom_contype[g]]
        floor = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        m.geom_friction[floor, 0] = cfg["randomization"].get("floor_friction", 0.5)

        # 関節の強さ・重さ・重心・足の摩擦をロボットごとにゆさぶる（作る時に 1 回）
        rz = cfg["randomization"]
        kp = torch.zeros(len(JOINTS), device=dev)
        kd = torch.zeros(len(JOINTS), device=dev)
        for i, n in enumerate(JOINTS):
            key = next(k for k in cfg["control"]["stiffness"] if k in n)
            kp[i], kd[i] = cfg["control"]["stiffness"][key], cfg["control"]["damping"][key]
        kp = apply_randomization(kp.expand(N, -1).clone(), rz.get("dof_stiffness"))
        kd = apply_randomization(kd.expand(N, -1).clone(), rz.get("dof_damping"))
        if not cfg["sim"].get("batch", True):          # 調べるためだけ：場面ごとのゆさぶりを使わない（1 体の時だけ）
            assert R == 1
            m.actuator_gainprm[self.act_a[0].cpu(), 0] = kp[0].cpu().numpy()
            m.actuator_biasprm[self.act_a[0].cpu(), 1] = -kp[0].cpu().numpy()
            m.actuator_biasprm[self.act_a[0].cpu(), 2] = -kd[0].cpu().numpy()
            self.wm = mjw.put_model(m)
        else:
            self.wm = mjw.put_model(m, batch_sizes={k: W for k in ("actuator_gainprm", "actuator_biasprm", "body_mass", "body_ipos",
                                                                    "body_inertia", "geom_friction")})
        self.base_mass_scaled = torch.full((N, 4), 0.5, device=dev)
        if cfg["sim"].get("batch", True):
            self._randomize_model(m, kp, kd, rz, foot_geoms, trunk_r)
        self.ball_decel = scene.ROLL_DECEL * torch.empty(W, device=dev).uniform_(0.8, 1.2)

        q0, c0 = scene.stand_state(m, pres)
        d0 = mujoco.MjData(m)
        d0.qpos[:], d0.ctrl[:] = q0, c0
        for r, p in enumerate(pres):                   # 作る時だけ：重ならないように横に並べる
            d0.qpos[int(self.tq_a[r]) + 1] = 1.5 * r
        mujoco.mj_forward(m, d0)
        self.wd = mjw.put_data(m, d0, nworld=W, nconmax=cfg["sim"].get("nconmax", 48) * R, njmax=cfg["sim"].get("njmax", 256) * R)
        t = wp.to_torch
        self.qpos, self.qvel, self.ctrl = t(self.wd.qpos), t(self.wd.qvel), t(self.wd.ctrl)
        self.xpos, self.xquat, self.xfrc = t(self.wd.xpos), t(self.wd.xquat), t(self.wd.xfrc_applied)
        self.con_geom, self.con_world, self.nacon = t(self.wd.contact.geom), t(self.wd.contact.worldid), t(self.wd.nacon)
        self.q_stand = torch.tensor(q0, dtype=torch.float, device=dev)
        self.ball_mass = float(m.body_mass[self.ball])
        self.motion_sampler = Motion(cfg, m, idx, dev)
        self._init_buffers()
        self._prepare_reward_function()
        mir = 58 + self.n_extra
        mat = torch.eye(mir, device=dev)
        mat[:58, :58] = self._mirror_mat58(dev)
        if self.opp_obs:                                 # p2：相手の横（y）
            o0 = 58 + int(self.kv_obs)
            for k in range(self.opp_obs):
                mat[o0 + 3 * k + 1, o0 + 3 * k + 1] = -1.0
        else:
            for k in range(R - 1):
                mat[58 + 3 * k + 1, 58 + 3 * k + 1] = -1.0
            if R > 1:
                mat[mir - 1, mir - 1] = -1.0             # 自分の位置の y
        self.mirror_mat = mat

    def _randomize_model(self, m, kp, kd, rz, foot_geoms, trunk_r):
        """関節の強さ・重さ・重心・足の摩擦をロボットごとにゆさぶる（作る時に 1 回）。"""
        dev, W = self.device, self.W
        gain, bias = wp.to_torch(self.wm.actuator_gainprm), wp.to_torch(self.wm.actuator_biasprm)
        w2 = self.wid.unsqueeze(-1)
        gain[w2, self.act_a, 0] = kp
        bias[w2, self.act_a, 1] = -kp
        bias[w2, self.act_a, 2] = -kd
        mass, ipos, inertia = wp.to_torch(self.wm.body_mass), wp.to_torch(self.wm.body_ipos), wp.to_torch(self.wm.body_inertia)
        for r, tb in enumerate(trunk_r):
            agents = (self.rid == r).nonzero().flatten()       # 場面の順に並ぶ
            for b in [b for b in range(1, m.nbody) if m.body_rootid[b] == m.body_rootid[tb]]:
                if b == tb:
                    for k in range(3):
                        ipos[:, b, k], self.base_mass_scaled[agents, k] = apply_randomization(ipos[:, b, k].clone(), rz.get("base_com"), return_noise=True)
                    s, self.base_mass_scaled[agents, 3] = apply_randomization(torch.ones(W, device=dev), rz.get("base_mass"), return_noise=True)
                else:
                    ipos[:, b] = apply_randomization(ipos[:, b].clone(), rz.get("other_com"))
                    s = apply_randomization(torch.ones(W, device=dev), rz.get("other_mass"))
                mass[:, b] *= s
                inertia[:, b] *= s.unsqueeze(-1)
        fr = wp.to_torch(self.wm.geom_friction)
        lo, hi = rz.get("foot_friction", [0.5, 1.2])
        for g in foot_geoms:
            fr[:, g, 0] = torch.empty(W, device=dev).uniform_(lo, hi)

    # ------------------------------------------------------------------
    def _init_buffers(self):
        N, W, dev, cfg = self.num_envs, self.W, self.device, self.cfg
        z = lambda *s, **k: torch.zeros(*s, device=dev, **k)
        self.obs_buf, self.critic_obs_buf = z(N, self.num_obs), z(N, self.num_critic_obs)
        self.privileged_obs_buf, self.amp_obs_buf = z(N, self.num_privileged_obs), z(N, self.num_amp_obs)
        self.rew_buf = z(N, 2)
        self.reset_buf = torch.ones(N, dtype=torch.bool, device=dev)
        self.fall_buf = torch.ones(N, dtype=torch.bool, device=dev)
        self.episode_length_buf = z(N, dtype=torch.long)
        self.world_length_buf = z(W, dtype=torch.long)
        self.time_out_buf, self.ball_out_buf, self.ball_reset_buf = (z(N, dtype=torch.bool) for _ in range(3))
        self.world_reset_buf = torch.ones(W, dtype=torch.bool, device=dev)
        self.ball_reset_w = z(W, dtype=torch.bool)
        self.extras = {"rew_terms": {}, "stats": {}}
        self.common_step_counter = 0
        self.actions, self.last_actions = z(N, self.num_actions), z(N, self.num_actions)
        self.last_root_vel = z(N, 6)
        self.last_dof_targets = z(N, len(JOINTS))
        self.relative_ball_pos, self.relative_goal_pos = z(N, 2), z(N, 2)
        self.last_ball_pos, self.last_base_pos = z(N, 2), z(N, 2)     # last_ball_pos はチームの座標
        self.last_ball_vel_w = z(W, 2)
        self.goal_cnt, self.stuck_cnt = z(W), z(W)
        self.target_y = z(N)
        self.pass_mode = z(N, dtype=torch.bool)
        self.pass_aim = torch.full((N,), -1, dtype=torch.long, device=dev)   # pass_reach：蹴ったパスの受け手（-1 はなし）
        self.pass_left = z(N)                                               # pass_reach：受け手に届くのを待つ残りの歩数
        self.kick_v = torch.full((N,), 8.0, device=dev)
        self.soft_on = self.R == 1 and cfg["env"].get("soft_prob", 0.0) > 0      # p1c：1 体で、前の点へ kick_v の強さで蹴る（狙う所＝点）
        self.soft_mode, self.soft_new, self.soft_pt = z(N, dtype=torch.bool), z(N, dtype=torch.bool), z(N, 2)   # soft_pt はチームの座標
        # p1f：蹴ってから 0.25 秒後のボールを見る（kick_weak・kick_match）。残りの歩数・蹴った時の強さ・狙いの向き（チームの座標）
        self.ka_cnt, self.ka_v, self.ka_u = z(N, dtype=torch.long), z(N), z(N, 2)
        self.ka_weak, self.ka_match = z(N, dtype=torch.bool), z(N)
        # k1：キーパーのセーブの場面（save_prob）。場面の中か・止めた・入れられた（その歩だけ）・始まった（その歩だけ、数えるため）
        self.save_mode, self.save_blk, self.save_miss, self.save_start = (z(N, dtype=torch.bool) for _ in range(4))
        # k1：シュートの前の位置取り（keeper_pos_prob）。残りの歩数（0：なし）・シュートを撃った後か
        self.save_dmin = z(N) + 1e3                     # k1：シュートを撃ってから、ボールが胴に一番近づいた距離
        self.kpos_cnt, self.kpos_fired, self.kpos_new = z(N), z(N, dtype=torch.bool), z(N, dtype=torch.bool)   # kpos_new：この歩でシュートを撃った
        self.kpos_hold = z(N, dtype=torch.bool)
        self.clear_mode = z(N, dtype=torch.bool)
        self.dive_mode, self.dive_t = z(N, dtype=torch.bool), z(N)       # k2：セーブだけの場面（倒れてよい）。始まってからの歩数
        self.dive_hit, self.dive_down, self.dive_clr, self.dive_n = z(N, dtype=torch.bool), z(N, dtype=torch.bool), z(N), z(N)   # k2b：止めた後も続ける（止めたか・倒れた姿勢か・終わりのボールの遠さ）
        self.dive_blk, self.dive_miss = z(N, dtype=torch.bool), z(N, dtype=torch.bool)         # 蹴り出しの場面の、初めの点（次の点を選んだら False）          # k1d：シュートが来ても位置取りの形のまま止める（点はボールの通り道の上）
        self.goto_mode, self.goto_cnt, self.goto_pt = z(N, dtype=torch.bool), z(N), z(N, 2)    # goto_pt はチームの座標
        self.recv_mark = z(N, dtype=torch.bool)                          # 受けてシュートの場面で、ボールを受ける 1 体（数えるため）
        self.pt_mode, self.pt_aim = z(N, dtype=torch.bool), z(N, 2)      # p2w：ゴールでなく中の点へパスの強さで蹴る（pt_aim はチームの座標）
        self.wall_on, self.last_touch = z(W, dtype=torch.bool), torch.full((W,), -1, dtype=torch.long, device=dev)   # p2w：板のそばのボールの場面・最後に触れたロボット
        self.pby_on, self.pby_t = z(N, dtype=torch.bool), z(N)           # p2w：すぐ近くを通るボールの場面（その 1 体）・始まってからの歩数
        self.wall_ev, self.pby_ev, self.pby_miss = z(N, dtype=torch.bool), z(N, dtype=torch.bool), z(N, dtype=torch.bool)
        self.ka_fire, self.ka_cos, self.ka_sp, self.ka_off = z(N, dtype=torch.bool), z(N), z(N), z(N)   # p2x：蹴って 0.25 秒後の向き（狙いとの cos）・速さ・外れた罰
        self.ka_fast = z(N)                             # p3g：中の点へのパスが速すぎた分
        self.ka_slow = z(N)                             # ks1：シュートの強さと言われた蹴りが弱すぎた分
        self.ka_strong = z(N)                           # ks3：シュートの強さと言われた蹴りが強かった度合い（0〜1）
        # p4a：2 対 2 のパスの場面（場面ごと）：続いている・出し手と受け手の番号・蹴った・場面の始め／蹴ってからの歩数。届いた（出し手と受け手、1 体ごと）
        self.p2_on, self.p2_kicked = z(W, dtype=torch.bool), z(W, dtype=torch.bool)
        self.p2_P, self.p2_Q = torch.zeros(W, dtype=torch.long, device=dev), torch.zeros(W, dtype=torch.long, device=dev)
        self.p2_t, self.p2_kt = z(W), z(W)
        self.p2_ev = z(N, dtype=torch.bool)
        # kc1：キーパーの蹴り出しの場面の 1 体・その 1 体の蹴り始めからの時間（なければ -1）・0.25 秒後に強かった・3 秒立っていた／倒れた（その歩だけ）
        self.kcl_on, self.ks_t, self.ks_strong = z(N, dtype=torch.bool), torch.full((N,), -1.0, device=dev), z(N, dtype=torch.bool)
        self.ks_ok, self.ks_bad = z(N, dtype=torch.bool), z(N, dtype=torch.bool)
        self.kc_dir, self.kc_back = z(N), z(N)                          # kc2：蹴り出しの 0.25 秒後の向きのほうび（0〜1）・後ろへ飛んだ速さ（m/s）
        self.p2_res = torch.zeros(W, dtype=torch.long, device=dev)   # 終わった歩だけ：1 届いた・2 相手が先に触れた・3 出し手がまた触れた・4 時間切れ・5 倒れた・置き直し・6 蹴る前に終わった
        self.ka_since, self.ka_again = torch.full((N,), 1e6, device=dev), z(N, dtype=torch.bool)       # p2x：前の自分の蹴りからの歩数・続けて蹴った
        # p3a：動いているボールに触れて 0.25 秒後を見る（touch_good・touch_bad）。残りの歩数・触れた時の狙いの向き・その歩の結果
        self.tt_cnt, self.tt_u = z(N, dtype=torch.long), z(N, 2)
        self.tt_vin, self.tt_in, self.tt_stop = z(N), z(N, dtype=torch.bool), z(N)   # p3b：触れた時のボールの速さ・自分の方へ来ていたか・止めた
        self.tt_fire, self.tt_cos, self.tt_sp, self.tt_good, self.tt_bad = z(N, dtype=torch.bool), z(N), z(N), z(N), z(N)
        self.goto_p0, self.goto_prev, self.goto_vd = z(N, 2), z(N, 2), z(N, 2)   # p2x：行って待つの始めの所・1 歩前の点・点の動く速さ（チームの座標）
        self.goto_prev_mode, self.goto_t = z(N, dtype=torch.bool), z(N)   # p2x：行って待つの間の歩数（goto_max_s）
        self.kclear_mode = z(N, dtype=torch.bool)                        # キーパーのパスの場面（kclear_prob）で、蹴り出す 1 体。エリアの罰なし
        self.keeper_mode, self.keeper_cnt = z(N, dtype=torch.bool), z(N)   # キーパーの練習（keeper_prob）：自分のゴールの前の点へ、次々に行く
        self.delay_steps = z(N, dtype=torch.long)
        self.pushing_force, self.pushing_torque = z(N, 3), z(N, 3)
        self.bump_f, self.bump_cnt = z(N, 3), z(N)   # p1g：短い横からの押し（ほかのロボットにぶつかられた代わり）
        self.ball_friction_force_w = z(W, 2)
        self.feet_edge_rel = torch.tensor(cfg["asset"]["feet_edge_pos"], device=dev)
        self.last_feet_pos = z(N, 2, 3)
        self.base_pos_buffer = z(N, 50, 3)
        self.buffer_count, self.buffer_idx = z(N, dtype=torch.long), z(N, dtype=torch.long)
        self.ball_obs_buffer = z(N, 20, 3)
        self.others_obs_buffer = z(N, 20, 3 * (self.R - 1))
        self.ball_delay_steps = z(N, dtype=torch.long)
        self.camera_off = torch.tensor(cfg["asset"]["camera_pos"], device=dev)
        default = torch.tensor([cfg["init_state"]["default_joint_angles"]["default"]] * len(JOINTS), device=dev)
        for i, n in enumerate(JOINTS):
            for k, v in cfg["init_state"]["default_joint_angles"].items():
                if k in n:
                    default[i] = v
                    break
        self.default_dof_pos = apply_randomization(default.expand(N, -1).clone(), cfg["randomization"].get("dof_offset"))
        self.pen_contacts, self.bump = z(N), z(N, dtype=torch.bool)
        self.bump_age, self.ka_start = z(N) + 1e3, z(N, dtype=torch.bool)   # p2：最後にほかのロボットに触れてからの歩数・蹴り始めた歩
        self.opp_narrow = z(N, dtype=torch.bool)        # p2：相手が見えるのを前 opp_narrow_deg（90°）にしぼる（試合の目は前の目だけで相手を測る）
        self.opp_hide = z(N, dtype=torch.bool)          # p2g：場面のあいだ相手がずっと見えない（opp_hide_prob。試合の作業 12/19：p2b は自分だけで倒れたのが 85 → 133）
        self.sec_cnt = z(N)                             # k1c：止めた後、2 発目のシュートまでの残りの歩数（0：なし）
        self.sec_shot = z(N, dtype=torch.bool)          # k1c：今のシュートが 2 発目か（数えるため）
        self._refresh()

    def _prepare_reward_function(self):
        self.reward_scales = {k: v * self.dt for k, v in self.cfg["rewards"]["scales"].items() if v != 0}
        self.reward_names = list(self.reward_scales)
        self.reward_functions = [getattr(self, "_reward_" + n) for n in self.reward_names]

    # ------------------------------------------------------------------
    def _rows(self, arr, base, k):
        """arr（場面, X）から、1 人分ごとに base から k 個を取り出す（N, k）。"""
        return arr[self.wid.unsqueeze(-1), base.unsqueeze(-1) + torch.arange(k, device=self.device)]

    def _refresh(self):
        """シミュレーターの状態から、観測とほうびに使う値を作る。"""
        w = self.wid
        q7 = self._rows(self.qpos, self.tq_a, 7)
        v6 = self._rows(self.qvel, self.tv_a, 6)
        self.base_pos, self.base_quat = q7[:, 0:3], q7[:, 3:7]
        self.root_vel = v6
        self.root_lin_vel = v6[:, 0:3]                                    # 部屋の座標
        self.base_lin_vel = rot_inv(self.base_quat, self.root_lin_vel)
        self.base_ang_vel = v6[:, 3:6]                                    # 胴の座標
        self.projected_gravity = rot_inv(self.base_quat, torch.tensor([0.0, 0.0, -1.0], device=self.device).expand(self.num_envs, 3))
        self.base_yaw = quat_yaw(self.base_quat)
        self.dof_pos = self.qpos[w.unsqueeze(-1), self.qadr_a]
        self.dof_vel = self.qvel[w.unsqueeze(-1), self.dadr_a]
        self.ball_pos_w = self.qpos[:, self.bq:self.bq + 3]
        self.ball_vel_w = self.qvel[:, self.bv:self.bv + 2]
        self.ball_pos = self.ball_pos_w[w]
        self.ball_vel = self.ball_vel_w[w]
        s = self.team.unsqueeze(-1)
        self.ball_t = self.ball_pos[:, 0:2] * s                           # チームの座標（攻める向きが +x）
        self.ball_vel_t = self.ball_vel * s
        self.base_t = self.base_pos[:, 0:2] * s
        self.base_yaw_t = self.base_yaw + (self.team < 0).float() * np.pi
        c, sn = torch.cos(-self.base_yaw), torch.sin(-self.base_yaw)
        dx, dy = self.ball_pos[:, 0] - self.base_pos[:, 0], self.ball_pos[:, 1] - self.base_pos[:, 1]
        self.relative_ball_pos = torch.stack([c * dx - sn * dy, sn * dx + c * dy], -1)
        ct, st = torch.cos(-self.base_yaw_t), torch.sin(-self.base_yaw_t)
        if self.n_mates and self.pass_mode.any():           # パスを出し終えた（味方がボールに一番近くなった）らシュートに戻る
            done = self.pass_mode & ~self._chaser()
            self.pass_mode &= ~done
            self.kick_v[done] = self._shot_v(int(done.sum()))
            self.kclear_mode &= ~done
        self.target_t = torch.stack([torch.full_like(self.target_y, self.goal_x), self.target_y], -1)
        if self.n_mates:
            mate_t = self.base_pos[self.others_a[:, 0], 0:2] * s
            self.target_t = torch.where(self.pass_mode.unsqueeze(-1), mate_t, self.target_t)
        if self.soft_on:
            nw = self.soft_mode & self.soft_new
            if nw.any():
                self._soft_pick(nw.nonzero().flatten())
            self.target_t = torch.where(self.soft_mode.unsqueeze(-1), self.soft_pt, self.target_t)
        self.target_t = torch.where(self.pt_mode.unsqueeze(-1), self.pt_aim, self.target_t)
        self.aim_t = self.target_t                                       # ボールを蹴って送る所
        self.target_t = torch.where(self.goto_mode.unsqueeze(-1), self.goto_pt, self.aim_t)   # 観測に渡す点
        gx, gy = self.target_t[:, 0] - self.base_t[:, 0], self.target_t[:, 1] - self.base_t[:, 1]
        self.relative_goal_pos = torch.stack([ct * gx - st * gy, st * gx + ct * gy], -1)
        if self.R > 1:                                                    # ほかのロボットの胴の、自分の胴から見た位置
            d = self.base_pos[self.others_a, 0:2] - self.base_pos[:, None, 0:2]
            self.others_rel = torch.stack([c[:, None] * d[..., 0] - sn[:, None] * d[..., 1], sn[:, None] * d[..., 0] + c[:, None] * d[..., 1]], -1)
        self.feet_pos = self.xpos[w.unsqueeze(-1), self.feet_a]
        self.feet_quat = self.xquat[w.unsqueeze(-1), self.feet_a]
        self.feet_vel = (self.feet_pos[..., :2] - self.last_feet_pos[..., :2]) / self.dt
        _, _, self.feet_yaw = euler_xyz(self.feet_quat)
        edge = self.feet_pos.unsqueeze(2) + rot(self.feet_quat.unsqueeze(2).expand(-1, -1, 4, -1), self.feet_edge_rel.expand(self.num_envs, 2, 4, 3))
        self.feet_edge_pos = edge
        self.head_quat = self.xquat[w, self.head_a]
        self.camera_pos = self.xpos[w, self.head_a] + rot(self.head_quat, self.camera_off.expand(self.num_envs, 3))

    def _ball_in_camera(self):
        """カメラの座標（右手系で、前・左・上 → 元の (x, y, z) = (左, 上, 前)）でのボール。"""
        v = rot_inv(self.head_quat, self.ball_pos - self.camera_pos)
        return v[:, 1], v[:, 2], v[:, 0]

    def _update_contacts(self):
        """ペナルティーの部品のうち何かに触れている数（pen_contacts）と、ほかのロボットに触れたか（bump）。"""
        n = int(self.nacon[0])
        flags = torch.zeros(self.W, self.m.nbody, dtype=torch.bool, device=self.device)
        bump = torch.zeros(self.W, self.R, dtype=torch.bool, device=self.device)
        if n:
            g, w = self.con_geom[:n].long(), self.con_world[:n].long()
            hit = torch.zeros(n, dtype=torch.bool, device=self.device)
            if self.R > 1:                               # ロボットどうしの接触は bump だけで数え、collision には入れない（二重に罰しない）
                r0, r1 = self.geom_robot[g[:, 0]], self.geom_robot[g[:, 1]]
                hit = (r0 >= 0) & (r1 >= 0) & (r0 != r1)
                hb = hit
                if self.cfg["rewards"].get("bump_mates_only", False):   # 相手とのぶつかり合いは罰しない（ボールを取り合う）
                    nb = max(self.R // 2, 1)
                    hb = hit & ((r0 < nb) == (r1 < nb))
                bump[w[hb], r0[hb]] = True
                bump[w[hb], r1[hb]] = True
            for k in (0, 1):
                flags[w[~hit], self.geom_body[g[~hit, k]]] = True
        self.pen_contacts = flags[self.wid.unsqueeze(-1), self.pen_a].sum(-1).float()
        self.bump = bump[self.wid, self.rid]

    def _in_area(self, xy, margin=0.0):
        """xy（部屋の座標）が、どちらかのキーパーエリア（ゴールの前の奥行き AREA_D・幅 2 × AREA_Y）の中か。"""
        if self.area_off:
            return torch.zeros(xy.shape[:-1], dtype=torch.bool, device=xy.device)
        return (xy[..., 0].abs() > self.goal_x - self.area_d - margin) & (xy[..., 1].abs() < self.area_y + margin)

    # ------------------------------------------------------------------
    def reset(self):
        self.fall_buf[:] = True
        self.world_reset_buf[:] = True
        self.reset_buf[:] = True
        self.ball_out_buf[:] = False
        self.time_out_buf[:] = False
        self._reset_idx()
        self.extras["time_outs"] = self.time_out_buf.clone()
        mjw.forward(self.wm, self.wd)
        self._refresh()
        self.last_feet_pos[:] = self.feet_pos
        self._update_contacts()
        self._compute_observations()
        return self.obs_buf, self.extras

    def _rand_xy(self, shape, margin):
        x = torch.empty(shape, device=self.device).uniform_(-scene.FIELD_X + margin, scene.FIELD_X - margin)
        y = torch.empty(shape, device=self.device).uniform_(-scene.FIELD_Y + margin, scene.FIELD_Y - margin)
        return torch.stack([x, y], -1)

    def _away_from_posts(self, xy):
        for px in (scene.FIELD_X, -scene.FIELD_X):
            for py in (scene.GOAL_Y, -scene.GOAL_Y):
                post = torch.tensor([px, py], device=self.device)
                xy[..., 0] -= np.sign(px) * 0.5 * ((xy - post).norm(dim=-1) < 0.5).float()
        return xy

    def _free_spot(self, taken, robot, n_cand=32, min_sep=1.0):
        """taken（n, k, 2）から min_sep 以上離れた所を、でたらめに 1 つ選ぶ（n, 2）。robot：キーパーエリアの外（R が 2 以上の時）。
        1 体の時は清華大学と同じく、離さずにでたらめに置く。"""
        n = taken.shape[0]
        cand = self._away_from_posts(self._rand_xy((n, n_cand), SPAWN_MARGIN))
        score = torch.rand(n, n_cand, device=self.device)
        if self.R > 1 and taken.shape[1]:
            score = score + 10.0 * (torch.cdist(cand, taken).min(-1).values >= min_sep).float()
        if robot and self.R > 1:
            score = score - 100.0 * self._in_area(cand, 0.5).float()
        return cand[torch.arange(n, device=self.device), score.argmax(-1)]

    def _reset_idx(self):
        """倒れたロボット（fall_buf）は姿勢から置き直し、場面の置き直し（world_reset_buf）はボールと全員の場所を置き直す。"""
        dev, R = self.device, self.R
        fallen = self.fall_buf.nonzero().flatten()
        fall_xy = self.qpos[self.wid.unsqueeze(-1), self.tq_a.unsqueeze(-1) + torch.arange(2, device=dev)].clone()
        if len(fallen) > 0:
            self.buffer_count[fallen] = 0
            self.buffer_idx[fallen] = 0
            st = self.motion_sampler.sample_batch(len(fallen))
            dof = apply_randomization(self.default_dof_pos[fallen], self.cfg["randomization"].get("init_dof_pos"))
            dv = torch.zeros_like(dof)
            if self.cfg["motion"]["reference_state_init"]:
                dof[:, 2:], dv[:, 2:] = st["dof_pos"], st["dof_vel"]
            w2 = self.wid[fallen].unsqueeze(-1)
            self.qpos[w2, self.qblk_a[fallen]] = self.q_stand[self.qblk_a[fallen]]      # 腕も立つ姿勢に戻す
            self.qvel[w2, self.vblk_a[fallen]] = 0.0
            self.qpos[w2, self.qadr_a[fallen]] = dof
            self.qvel[w2, self.dadr_a[fallen]] = dv
            tq, tv = self.tq_a[fallen].unsqueeze(-1), self.tv_a[fallen].unsqueeze(-1)
            if self.cfg["motion"]["reference_state_init"]:
                self.qpos[w2, tq + 2] = (st["base_height"] + 0.01).unsqueeze(-1)
                self.qpos[w2, tq + 3 + torch.arange(4, device=dev)] = st["base_quat"]
                self.qvel[w2, tv + self.ar3] = rot(st["base_quat"], st["base_lin_vel"])
                self.qvel[w2, tv + 3 + self.ar3] = st["base_ang_vel"]
            else:                                        # 立つ姿勢・向きはばらばら
                yaw = torch.rand(len(fallen), device=dev) * (2 * np.pi)
                self.qpos[w2, tq + 3 + torch.arange(4, device=dev)] = torch.stack([torch.cos(yaw / 2), 0 * yaw, 0 * yaw, torch.sin(yaw / 2)], -1)
                v = torch.zeros(len(fallen), 6, device=dev)
                v[:, :2] = apply_randomization(torch.zeros(len(fallen), 2, device=dev), self.cfg["randomization"].get("init_base_lin_vel_xy"))
                self.qvel[w2, tv + self.ar6] = v
        sp = self.cfg["env"].get("stand_init_prob", 0.0)
        if R > 1 and sp > 0:                             # 場面の置き直しで、止まって立った姿勢から始める（試合のキックオフと同じ。stand_init_prob）
            sid = (self.world_reset_buf[self.wid] & (torch.rand(self.num_envs, device=dev) < sp)).nonzero().flatten()
            if len(sid) > 0:
                w2 = self.wid[sid].unsqueeze(-1)
                self.qpos[w2, self.qblk_a[sid]] = self.q_stand[self.qblk_a[sid]]
                self.qvel[w2, self.vblk_a[sid]] = 0.0
                yaw = torch.rand(len(sid), device=dev) * (2 * np.pi)
                self.qpos[w2, self.tq_a[sid].unsqueeze(-1) + 3 + torch.arange(4, device=dev)] = torch.stack(
                    [torch.cos(yaw / 2), 0 * yaw, 0 * yaw, torch.sin(yaw / 2)], -1)
        worlds = self.world_reset_buf.nonzero().flatten()
        moved = self.world_reset_buf[self.wid] | self.fall_buf
        if len(worlds) > 0:                              # ボール → ロボットの順に、なるべく離して置く
            n = len(worlds)
            bxy = self._free_spot(torch.zeros(n, 0, 2, device=dev), robot=False)
            if R > 1:
                bad = self._in_area(bxy, 0.3)
                bxy[bad, 0] = bxy[bad, 0].sign() * (self.goal_x - self.area_d - 0.5)
            self.qpos[worlds, self.bq:self.bq + 2] = bxy
            self.qpos[worlds, self.bq + 2] = scene.BALL_R
            self.qpos[worlds, self.bq + 3:self.bq + 7] = torch.tensor([1.0, 0, 0, 0], device=dev)
            self.qvel[worlds, self.bv:self.bv + 6] = 0.0
            fp = self.cfg["env"].get("ball_fly_prob", 0.0)   # 遠くのボールが速く反対側へ転がる所から始める（キーパーの蹴り出しのあと、待つ役から見た
            if fp > 0:                                       # ボールの向きが 1〜2 秒で前から真後ろへ動く。試合で待つ役が向き直り続けて倒れた）
                fl = torch.rand(n, device=dev) < fp
                if fl.any():
                    wf = worlds[fl]; k = len(wf)
                    sx = torch.where(torch.rand(k, device=dev) < 0.5, 1.0, -1.0)
                    bx = sx * (scene.FIELD_X - self.area_d - torch.empty(k, device=dev).uniform_(0.3, 1.5))
                    by = torch.empty(k, device=dev).uniform_(-2.5, 2.5)
                    lo, hi = self.cfg["env"].get("ball_fly_speed", [8.0, 10.0])
                    sp = torch.empty(k, device=dev).uniform_(lo, hi)
                    a = torch.empty(k, device=dev).uniform_(-0.3, 0.3)
                    self.qpos[wf, self.bq] = bx
                    self.qpos[wf, self.bq + 1] = by
                    self.qvel[wf, self.bv] = -sx * sp * torch.cos(a)
                    self.qvel[wf, self.bv + 1] = sp * torch.sin(a)
                    bxy[fl] = torch.stack([bx, by], -1)
            self.goal_cnt[worlds] = 0.0
            self.stuck_cnt[worlds] = 0.0
            self.wall_on[worlds] = False
            self.last_touch[worlds] = -1
            self.world_length_buf[worlds] = 0
            self.last_ball_vel_w[worlds] = self.qvel[worlds, self.bv:self.bv + 2]   # ball_fly の場面は、始めの速さ（蹴ったと数えないように）
        # 置き直すロボット：場面ごと置き直す場面の全員と、倒れたロボット。ほかのロボット・ボールからなるべく離す
        for r in range(R):
            ids = (moved & (self.rid == r)).nonzero().flatten()
            if len(ids) == 0:
                continue
            w = self.wid[ids]
            others = [self.qpos[w, self.bq:self.bq + 2]]
            for s in range(R):
                if s != r:
                    o = ids - r + s
                    tq = self.tq_a[o]
                    others.append(self.qpos[w.unsqueeze(-1), tq.unsqueeze(-1) + torch.arange(2, device=dev)])
            others = torch.stack(others, 1)
            xy = self._free_spot(others, robot=True)
            if R > 1:                                    # 倒れただけなら、その場で起き上がる（倒れてキーパーエリアなどから逃げられないように）
                d = (others - fall_xy[ids].unsqueeze(1)).norm(dim=-1)
                stay = self.fall_buf[ids] & ~self.world_reset_buf[w] & (d[:, 0] > 0.4) & (d[:, 1:].min(-1).values > 0.8)
                xy[stay] = fall_xy[ids[stay]]
            if R == 1:                                   # 1 体の時は清華大学と同じく、ボールのすぐそばなら後ろへずらす
                b = self.qpos[w, self.bq:self.bq + 2]
                xy[:, 0] -= (xy[:, 0] > 0).float() * ((xy - b).norm(dim=-1) < 0.5).float()
                self.kick_v[ids] = self._shot_v(len(ids))  # soft_prob 0（シュートだけ）の時も shot_speed から選ぶ（前は 8 のままだった：soft_p1e_500_e_shot）
                if self.soft_on:                         # 点はボールが置き直されてから選ぶ（次の歩の _soft_pick）
                    self.soft_mode[ids] = torch.rand(len(ids), device=dev) < self.cfg["env"]["soft_prob"]
                    self.soft_new[ids] = self.soft_mode[ids]
            self.qpos[w.unsqueeze(-1), self.tq_a[ids].unsqueeze(-1) + torch.arange(2, device=dev)] = xy
        if R == 1 and len(worlds) > 0:
            self._p1_scenes(worlds)
        dp, ap = self.cfg["env"].get("duel_prob", 0.0), self.cfg["env"].get("away_prob", 0.0)
        if R > 1 and dp + ap > 0 and len(worlds) > 0:
            rw = torch.rand(len(worlds), device=dev)
            self._duel_scenes(worlds[rw < dp])
            self._away_scenes(worlds[(rw >= dp) & (rw < dp + ap)])
        agents = moved.nonzero().flatten()
        if len(agents) > 0:
            self.ka_cnt[agents] = 0
            self.ka_since[agents] = 1e6
            self.tt_cnt[agents] = 0
            self.ks_t[agents] = -1.0
            self.kcl_on[agents] = False
            self.buffer_count[agents] = 0
            self.buffer_idx[agents] = 0
            self.target_y[agents] = torch.empty(len(agents), device=dev).uniform_(-1.0, 1.0) * self.cfg["env"].get("target_y", 0.0)
            self.pt_mode[agents] = False                 # p2w：倒れて起き上がったら、ゴールへ蹴る形に戻る
            self.pby_on[agents] = False
            if self.n_mates:
                self.pass_mode[agents] = torch.rand(len(agents), device=dev) < self.cfg["env"].get("pass_prob", 0.0)
                self.pass_aim[agents] = -1
                self.kclear_mode[agents] = False
                lo, hi = self.cfg["env"].get("pass_speed", [3.0, 4.0])
                self.kick_v[agents] = torch.where(self.pass_mode[agents], torch.empty(len(agents), device=dev).uniform_(lo, hi), self._shot_v(len(agents)))
            elif R > 1:                                  # p2（1 対 1、味方なし）：シュートの強さだけ
                self.kick_v[agents] = self._shot_v(len(agents))
            if self.opp_obs:
                self.opp_narrow[agents] = torch.rand(len(agents), device=dev) < self.cfg["env"].get("opp_narrow_prob", 0.0)
                self.opp_hide[agents] = torch.rand(len(agents), device=dev) < self.cfg["env"].get("opp_hide_prob", 0.0)
            if self.R > 1:                              # 行って待つは場面の置き直しの時だけ選び直す（goto_keep：倒れて起き上がっても同じ点へ行く）
                g = agents[self.world_reset_buf[self.wid[agents]]] if self.cfg["env"].get("goto_keep", False) else agents
                self.goto_mode[g] = torch.rand(len(g), device=dev) < self.cfg["env"].get("goto_prob", 0.0)
                self.goto_pt[g] = self._free_spot(torch.zeros(len(g), 0, 2, device=dev), robot=True)
                gn = self.cfg["env"].get("goto_near_prob", 0.0)
                if gn > 0 and len(g) > 0:                # 近い点（後ろ・横も）：試合では、キックオフで後ろ・横の 0.2〜1.7 m の点へ動き出して倒れた（#7）
                    nr = g[torch.rand(len(g), device=dev) < gn]
                    xy = self.qpos[self.wid[nr].unsqueeze(-1), self.tq_a[nr].unsqueeze(-1) + torch.arange(2, device=dev)] * self.team[nr].unsqueeze(-1)
                    lo, hi = self.cfg["env"].get("goto_near_dist", [0.2, 1.7])
                    a = torch.rand(len(nr), device=dev) * (2 * np.pi)
                    dd = torch.empty(len(nr), device=dev).uniform_(lo, hi)
                    gbk = self.cfg["env"].get("goto_back_prob", 0.0)   # p2x：点を胴の真後ろ ±0.5 rad・goto_back_dist m（1〜2.5）に（試合で後ろの受ける所へ弧を描いてエリアに入った）
                    if gbk > 0:
                        bk = torch.rand(len(nr), device=dev) < gbk
                        q = self.qpos[self.wid[nr].unsqueeze(-1), self.tq_a[nr].unsqueeze(-1) + 3 + torch.arange(4, device=dev)]
                        yw = quat_yaw(q) + (self.team[nr] < 0).float() * np.pi
                        a = torch.where(bk, yw + np.pi + torch.empty(len(nr), device=dev).uniform_(-1.0, 1.0) * self.cfg["env"].get("goto_back_spread", 0.5), a)   # p2y：斜め後ろも（goto_back_spread rad）
                        dd = torch.where(bk, torch.empty(len(nr), device=dev).uniform_(*self.cfg["env"].get("goto_back_dist", [1.0, 2.5])), dd)
                    pt = xy + dd.unsqueeze(-1) * torch.stack([torch.cos(a), torch.sin(a)], -1)
                    pt[:, 0] = pt[:, 0].clamp(-scene.FIELD_X + SPAWN_MARGIN, scene.FIELD_X - SPAWN_MARGIN)
                    pt[:, 1] = pt[:, 1].clamp(-scene.FIELD_Y + SPAWN_MARGIN, scene.FIELD_Y - SPAWN_MARGIN)
                    ok = ~self._in_area(pt, 0.5)
                    self.goto_pt[nr[ok]] = pt[ok]
                gf = self.cfg["env"].get("goto_front_prob", 0.0)
                if gf > 0 and len(g) > 0:                # 相手のゴール前で待つ（パスの受け手。ユーザー 12/15「ゴール前でパスを待つという戦術」）
                    fr = g[torch.rand(len(g), device=dev) < gf]
                    x0, y0 = self.cfg["env"].get("goto_front_pt", [3.0, 1.2])
                    sy = torch.where(torch.rand(len(fr), device=dev) < 0.5, 1.0, -1.0)
                    pt = torch.stack([torch.full_like(sy, x0), y0 * sy], -1)
                    self.goto_pt[fr] = pt + torch.empty_like(pt).uniform_(-0.3, 0.3)
                kp = self.cfg["env"].get("keeper_prob", 0.0)
                if kp > 0 and len(g) > 0:                # キーパーの練習：各チームの 1 体目
                    self.keeper_mode[g] = False
                    kk = g[(self.rid[g] % (R // 2) == 0) & (torch.rand(len(g), device=dev) < kp)]
                    if len(kk) > 0:
                        self.keeper_mode[kk] = True
                        self.goto_mode[kk] = True
                        self.pass_mode[kk] = False
                        self.kick_v[kk] = self._shot_v(len(kk))
                        self.goto_pt[kk] = self._keeper_pt(None, len(kk))
                        lo, hi = self.cfg["env"].get("keeper_hop", [0.7, 2.0])
                        self.keeper_cnt[kk] = torch.empty(len(kk), device=dev).uniform_(lo, hi) / self.dt
                        nw = kk[self.world_reset_buf[self.wid[kk]]]   # 場面の始めは、ゴールの前の点の 0.3〜1.5 m のそばに置く
                        if len(nw) > 0:
                            a = torch.rand(len(nw), device=dev) * (2 * np.pi)
                            xy = self.goto_pt[nw] + torch.empty(len(nw), 1, device=dev).uniform_(0.3, 1.5) * torch.stack([torch.cos(a), torch.sin(a)], -1)
                            xy[:, 0] = xy[:, 0].clamp(-scene.FIELD_X + SPAWN_MARGIN, -scene.FIELD_X + self.area_d)
                            xy[:, 1] = xy[:, 1].clamp(-self.area_y, self.area_y)
                            fp = self.cfg["env"].get("keeper_far_prob", 0.0)   # 持ち場から出ていった後、すぐ戻る練習：ゴールから 3〜5 m 前に置く
                            if fp > 0:              # ユーザー 12/16「キーパーが必要なときに出ていくのはいいのだけれど、そうしたらすぐ戻る学習をする」
                                far = torch.rand(len(nw), device=dev) < fp
                                lo2, hi2 = self.cfg["env"].get("keeper_far", [3.0, 5.0])
                                fx = -scene.FIELD_X + torch.empty(len(nw), device=dev).uniform_(lo2, hi2)
                                fy = torch.empty(len(nw), device=dev).uniform_(-2.0, 2.0)
                                xy = torch.where(far.unsqueeze(-1), torch.stack([fx, fy], -1), xy)
                                fw = self.cfg["env"].get("keeper_far_walk")   # [lo, hi]：遠くに置いたキーパーは、自分のゴールから離れる向き（±45°）に
                                if fw is not None and far.any():              # lo〜hi m/s で歩いている所から始める（蹴り出しの後、走っている体を止めて戻る）
                                    fk = nw[far]
                                    yaw = torch.empty(len(fk), device=dev).uniform_(-0.8, 0.8) + (self.team[fk] < 0).float() * np.pi
                                    st = self.motion_sampler.sample_batch(len(fk), vx=fw, yaw=yaw)
                                    wf = self.wid[fk].unsqueeze(-1)
                                    tq, tv = self.tq_a[fk].unsqueeze(-1), self.tv_a[fk].unsqueeze(-1)
                                    self.qpos[wf, self.qblk_a[fk]] = self.q_stand[self.qblk_a[fk]]
                                    self.qvel[wf, self.vblk_a[fk]] = 0.0
                                    dof = self.qpos[wf, self.qadr_a[fk]].clone(); dv = torch.zeros_like(dof)
                                    dof[:, 2:], dv[:, 2:] = st["dof_pos"], st["dof_vel"]
                                    self.qpos[wf, self.qadr_a[fk]] = dof
                                    self.qvel[wf, self.dadr_a[fk]] = dv
                                    self.qpos[wf, tq + 2] = (st["base_height"] + 0.01).unsqueeze(-1)
                                    self.qpos[wf, tq + 3 + torch.arange(4, device=dev)] = st["base_quat"]
                                    self.qvel[wf, tv + self.ar3] = rot(st["base_quat"], st["base_lin_vel"])
                                    self.qvel[wf, tv + 3 + self.ar3] = st["base_ang_vel"]
                            self.qpos[self.wid[nw].unsqueeze(-1), self.tq_a[nw].unsqueeze(-1) + torch.arange(2, device=dev)] = xy * self.team[nw].unsqueeze(-1)
                gc = self.cfg["env"].get("goto_close_prob", 0.0)   # 行って待つの始まりに、相手が 0.3〜0.6 m にくっついている（相手も行って待つで別の所へ）。
                if gc > 0:                                      # 試合で、追っていた 2 体がくっついたまま「待つ」に替わって離れられず、ぶつかって倒れた
                    c = g[self.world_reset_buf[self.wid[g]] & self.goto_mode[g] & ~self.keeper_mode[g]]
                    c = c[torch.rand(len(c), device=dev) < gc]
                    if len(c) > 0:
                        o = self.others_a[c, self.n_mates + torch.randint(0, R // 2, (len(c),), device=dev)]
                        ok = ~self.keeper_mode[o]
                        c, o = c[ok], o[ok]
                        seen, cs = {}, set(c.tolist())           # 同じ相手を 2 体が選んだ時・相手もくっつける側の時は、1 つだけ（重ねて置かない）
                        for j, oj in enumerate(o.tolist()):
                            if oj not in seen and oj not in cs:
                                seen[oj] = j
                        sel = torch.tensor(list(seen.values()), dtype=torch.long, device=dev)
                        if len(sel) > 0:
                            c, o = c[sel], o[sel]
                            w = self.wid[c]
                            pc = self.qpos[w.unsqueeze(-1), self.tq_a[c].unsqueeze(-1) + torch.arange(2, device=dev)]
                            a = torch.rand(len(c), device=dev) * (2 * np.pi)
                            po = pc + torch.empty(len(c), 1, device=dev).uniform_(0.3, 0.6) * torch.stack([torch.cos(a), torch.sin(a)], -1)
                            po[:, 0] = po[:, 0].clamp(-scene.FIELD_X + SPAWN_MARGIN, scene.FIELD_X - SPAWN_MARGIN)
                            po[:, 1] = po[:, 1].clamp(-scene.FIELD_Y + SPAWN_MARGIN, scene.FIELD_Y - SPAWN_MARGIN)
                            self.qpos[w.unsqueeze(-1), self.tq_a[o].unsqueeze(-1) + torch.arange(2, device=dev)] = po
                            self.goto_mode[o] = True
                gb = self.cfg["env"].get("goto_block_prob", 0.0)
                if gb > 0:                                      # s3c：行く点までの線の上に、ほかのロボットを 1 体置く（試合の作業 12/18：途中のロボットをよけて点に着く）
                    c = g[self.world_reset_buf[self.wid[g]] & self.goto_mode[g] & ~self.keeper_mode[g]]
                    c = c[torch.rand(len(c), device=dev) < gb]
                    if len(c) > 0:
                        o = self.others_a[c, torch.randint(0, R - 1, (len(c),), device=dev)]
                        ok = ~self.keeper_mode[o]
                        c, o = c[ok], o[ok]
                        seen, cs = {}, set(c.tolist())
                        for j, oj in enumerate(o.tolist()):
                            if oj not in seen and oj not in cs:
                                seen[oj] = j
                        sel = torch.tensor(list(seen.values()), dtype=torch.long, device=dev)
                        if len(sel) > 0:
                            c, o = c[sel], o[sel]
                            w = self.wid[c]
                            pc = self.qpos[w.unsqueeze(-1), self.tq_a[c].unsqueeze(-1) + torch.arange(2, device=dev)]   # 世界の座標
                            a = torch.rand(len(c), device=dev) * (2 * np.pi)
                            u = torch.stack([torch.cos(a), torch.sin(a)], -1)
                            lo, hi = self.cfg["env"].get("goto_block_dist", [0.5, 1.5])
                            pt = pc + u * torch.empty(len(c), 1, device=dev).uniform_(hi + 0.7, hi + 2.0)
                            po = pc + u * torch.empty(len(c), 1, device=dev).uniform_(lo, hi)
                            lim = torch.tensor([scene.FIELD_X - SPAWN_MARGIN, scene.FIELD_Y - SPAWN_MARGIN], device=dev)
                            pt = torch.maximum(torch.minimum(pt, lim), -lim); po = torch.maximum(torch.minimum(po, lim), -lim)
                            ok = ~self._in_area(pt * self.team[c].unsqueeze(-1), 0.5)
                            c, o, w, pt, po = c[ok], o[ok], w[ok], pt[ok], po[ok]
                            self.goto_pt[c] = pt * self.team[c].unsqueeze(-1)
                            self.qpos[w.unsqueeze(-1), self.tq_a[o].unsqueeze(-1) + torch.arange(2, device=dev)] = po
                            st = torch.rand(len(o), device=dev) < 0.5    # 半分は止まっている（その場で行って待つ）、残りはそのまま動く
                            self.goto_mode[o[st]] = True
                            self.goto_pt[o[st]] = po[st] * self.team[o[st]].unsqueeze(-1)
                self.goto_cnt[agents] = 0.0
            w2 = self.wid[agents].unsqueeze(-1)
            self.last_base_pos[agents] = self.qpos[w2, self.tq_a[agents].unsqueeze(-1) + torch.arange(2, device=dev)]
            self.last_ball_pos[agents] = self.qpos[self.wid[agents], self.bq:self.bq + 2] * self.team[agents].unsqueeze(-1)
            self.last_dof_targets[agents] = self.qpos[w2, self.qadr_a[agents]]
            self.last_root_vel[agents] = self.qvel[w2, self.tv_a[agents].unsqueeze(-1) + self.ar6]
            self.episode_length_buf[agents] = 0
            n = len(agents)
            if self.cfg["control"].get("random_delay", True):
                self.delay_steps[agents] = torch.randint(0, self.cfg["control"]["decimation"], (n,), device=dev)
            self.ball_delay_steps[agents] = apply_randomization(torch.zeros(n, device=dev),
                                                                self.cfg["randomization"].get("ball_delay_step")).long().clamp(0, 19)
            self.ball_obs_buffer[agents] = 0.0
            self.others_obs_buffer[agents] = 0.0
        rp = self.cfg["env"].get("recv_prob", 0.0)
        if len(agents) > 0:
            self.recv_mark[agents] = False
        kc = self.cfg["env"].get("kclear_prob", 0.0)
        if R > 1 and (rp > 0 or kc > 0) and len(worlds) > 0:
            u = torch.rand(len(worlds), device=dev)
            self._recv_scene(worlds[u < rp])
            self._kclear_scene(worlds[(u >= rp) & (u < rp + kc)])
        # p3f：away の場面の 1 体目は、away_pt_prob の割合で _aim_pick（その 5 割が中の点へパスの強さ）。止まったボールを点へパスする練習
        # （passaim_p2zb_100：3〜5 m 先の点へ 20° 以内は 0.54。試合の作業 12/20、最終目標の前の味方へのパス）
        apt = self.cfg["env"].get("away_pt_prob", 0.0)
        aw = getattr(self, "_aw_last", None)
        if R > 1 and apt > 0 and aw is not None and len(aw) > 0:
            aw = aw[torch.rand(len(aw), device=dev) < apt]
            self._aim_pick(aw * R, self.qpos[aw, self.bq:self.bq + 2])
        self._aw_last = None
        wp, pp = self.cfg["env"].get("wall_prob", 0.0), self.cfg["env"].get("passby_prob", 0.0)
        p2p = self.cfg["env"].get("pass2_prob", 0.0)
        cp = self.cfg["env"].get("clear_prob", 0.0)
        if len(worlds) > 0:
            self.p2_on[worlds] = False
            self.kcl_on[(worlds.unsqueeze(-1) * R + torch.arange(R, device=dev)).flatten()] = False
        if R > 1 and wp + pp + p2p + cp > 0 and len(worlds) > 0:   # p2w：板のそばのボール・すぐ近くを通るボール（duel・away の置き方の上に置き直す）。p4a：2 対 2 のパス
            u = torch.rand(len(worlds), device=dev)
            self._wall_scene(worlds[u < wp])
            self._passby_scene(worlds[(u >= wp) & (u < wp + pp)])
            self._pass2_scene(worlds[(u >= wp + pp) & (u < wp + pp + p2p)])
            self._clear_scene(worlds[(u >= wp + pp + p2p) & (u < wp + pp + p2p + cp)])

    def _keeper_pt(self, prev, n):
        """キーパーの行く点（チームの座標）：自分のゴールの前の箱 keeper_box（x はゴールの線から 0.6〜1.2 m 前、横 ±1.3 m）。
        prev があれば、そこから 0.3〜2 m 動かす（箱の中に収める）。"""
        dev = self.device
        (x0, x1), yh = self.cfg["env"].get("keeper_box", [[0.6, 1.2], 1.3])
        gx = -self.goal_x
        if prev is None:
            return torch.stack([gx + torch.empty(n, device=dev).uniform_(x0, x1), torch.empty(n, device=dev).uniform_(-yh, yh)], -1)
        a = torch.rand(n, device=dev) * (2 * np.pi)
        pt = prev + torch.empty(n, 1, device=dev).uniform_(0.3, 2.0) * torch.stack([torch.cos(a), torch.sin(a)], -1)
        pt[:, 1] = torch.where(pt[:, 1].abs() > yh, pt[:, 1].sign() * 2 * yh - pt[:, 1], pt[:, 1])   # 箱の外へ出たら折り返す
        return torch.stack([pt[:, 0].clamp(gx + x0, gx + x1), pt[:, 1].clamp(-yh, yh)], -1)

    def _recv_scene(self, rw):
        """受けてシュート（recv_prob）：場面 rw の、青か赤の 1 体目を相手のゴール前（x 2.0〜3.8・横 ±1.8 m）に置き、ボールを 2〜6 m 手前
        （ゴールと逆の向き ±60°）から、その 1 体のそば（±recv_off、決まりは 0.4 m）へ recv_speed（決まりは 1.5〜3.5 m/s）で転がす（届く速さより遅ければ上げる）。ほかのロボットが
        0.8 m 以内にいる場面はしない。ユーザー 12/15「ゴール前でパスを待つという戦術を学習させてください」。"""
        dev, R = self.device, self.R
        n = len(rw)
        if n == 0:
            return
        ids = rw * R + torch.randint(0, 2, (n,), device=dev) * (R // 2)
        s = self.team[ids].unsqueeze(-1)
        U = lambda lo, hi: torch.empty(n, device=dev).uniform_(lo, hi)
        r = torch.stack([U(2.0, 3.8), U(-1.8, 1.8)], -1)
        a = U(-np.pi / 3, np.pi / 3)
        d = U(2.0, 6.0)
        b = r + d.unsqueeze(-1) * torch.stack([-torch.cos(a), torch.sin(a)], -1)
        b[:, 0] = b[:, 0].clamp(-scene.FIELD_X + SPAWN_MARGIN, scene.FIELD_X - SPAWN_MARGIN)
        b[:, 1] = b[:, 1].clamp(-scene.FIELD_Y + SPAWN_MARGIN, scene.FIELD_Y - SPAWN_MARGIN)
        off = self.cfg["env"].get("recv_off", 0.4)
        to = r + torch.empty(n, 2, device=dev).uniform_(-off, off) - b
        dist = to.norm(dim=-1).clamp(min=1e-3)
        sp = torch.maximum(U(*self.cfg["env"].get("recv_speed", [1.5, 3.5])), (2 * 1.2 * scene.ROLL_DECEL * dist).sqrt())
        v = to / dist.unsqueeze(-1) * sp.unsqueeze(-1)
        w = self.wid[ids]
        oth = self.qpos[w[:, None, None], self.tq_a[self.others_a[ids]].unsqueeze(-1) + torch.arange(2, device=dev)]   # (n, R-1, 2) 部屋の座標
        ok = (oth - (r * s).unsqueeze(1)).norm(dim=-1).min(-1).values > 0.8
        ids, w, r, b, v, s = ids[ok], w[ok], r[ok], b[ok], v[ok], s[ok]
        if len(ids) == 0:
            return
        self.qpos[w.unsqueeze(-1), self.tq_a[ids].unsqueeze(-1) + torch.arange(2, device=dev)] = r * s
        self._turn_to(ids, w, torch.atan2(((b - r) * s)[:, 1], ((b - r) * s)[:, 0]) + torch.empty(len(ids), device=dev).uniform_(-0.8, 0.8))
        self.qpos[w, self.bq:self.bq + 2] = b * s
        self.qvel[w, self.bv:self.bv + 2] = v * s
        self.last_ball_vel_w[w] = v * s
        self.recv_mark[ids] = True
        self.goto_mode[ids] = False
        self.keeper_mode[ids] = False
        self.pass_mode[ids] = False
        self.pass_aim[ids] = -1
        self.kick_v[ids] = self._shot_v(len(ids))
        self.last_base_pos[ids] = r * s
        al = (self.wid.unsqueeze(0) == w.unsqueeze(1)).any(0).nonzero().flatten()   # その場面の全員
        self.last_ball_pos[al] = self.qpos[self.wid[al], self.bq:self.bq + 2] * self.team[al].unsqueeze(-1)

    def _duel_scenes(self, dw):
        """p2：場面 dw のボールの周りに、全員をボールから duel_dist m（1〜4）・ばらばらの向き（2 体目からはボールをはさんで反対 ±70°）に置き、
        ボールの方（±0.6 rad）を向かせる。同じボールを取り合う所から始める（試合の作業 12/18：ユーザー「相手に当たらないで相手からボールを奪う」）。"""
        dev, R = self.device, self.R
        n = len(dw)
        if n == 0:
            return
        b = self.qpos[dw, self.bq:self.bq + 2]
        a0 = torch.rand(n, device=dev) * (2 * np.pi)
        for r in range(R):
            ids = dw * R + r
            a = a0 if r == 0 else a0 + np.pi + torch.empty(n, device=dev).uniform_(-1.2, 1.2)
            if r >= 2:
                a = a + (r - 1) * 2.0
            d = torch.empty(n, device=dev).uniform_(*self.cfg["env"].get("duel_dist", [1.0, 4.0]))
            xy = b + d.unsqueeze(-1) * torch.stack([torch.cos(a), torch.sin(a)], -1)
            xy[:, 0] = xy[:, 0].clamp(-scene.FIELD_X + SPAWN_MARGIN, scene.FIELD_X - SPAWN_MARGIN)
            xy[:, 1] = xy[:, 1].clamp(-scene.FIELD_Y + SPAWN_MARGIN, scene.FIELD_Y - SPAWN_MARGIN)
            self.qpos[dw.unsqueeze(-1), self.tq_a[ids].unsqueeze(-1) + torch.arange(2, device=dev)] = xy
            to = b - xy
            self._turn_to(ids, dw, torch.atan2(to[:, 1], to[:, 0]) + torch.empty(n, device=dev).uniform_(-0.6, 0.6))

    def _away_scenes(self, aw):
        """p2b：場面 aw の 2 体目からを、ボールから away_dist m（6〜10）の向きを問わない所に置く（相手が遠い・見えない間、1 体で歩いて蹴る）。
        試合の作業 12/19：p2_400 は試合で、相手がそばにいない時に自分だけで倒れるのが p1e_300 の 75 → 130 回に増えた（追う時 16 → 29・歩く時 30 → 50）。"""
        dev, R = self.device, self.R
        n = len(aw)
        if n == 0:
            return
        b = self.qpos[aw, self.bq:self.bq + 2]
        for r in range(1, R):
            ids = aw * R + r
            a = torch.rand(n, device=dev) * (2 * np.pi)
            d = torch.empty(n, device=dev).uniform_(*self.cfg["env"].get("away_dist", [6.0, 10.0]))
            xy = b + d.unsqueeze(-1) * torch.stack([torch.cos(a), torch.sin(a)], -1)
            xy[:, 0] = xy[:, 0].clamp(-scene.FIELD_X + SPAWN_MARGIN, scene.FIELD_X - SPAWN_MARGIN)
            xy[:, 1] = xy[:, 1].clamp(-scene.FIELD_Y + SPAWN_MARGIN, scene.FIELD_Y - SPAWN_MARGIN)
            self.qpos[aw.unsqueeze(-1), self.tq_a[ids].unsqueeze(-1) + torch.arange(2, device=dev)] = xy
            self._turn_to(ids, aw, torch.rand(n, device=dev) * (2 * np.pi))
        self._aw_last = aw                               # p3f：あとで 1 体目の狙いを中の点にする（ロボットの置き直しの後で）

    def _turn_to(self, ids, w, yaw):
        """ロボット ids（場面 w）の胴を、部屋の座標の向き yaw にする。
        向きだけ回す。置き直しの姿勢（歩く途中の傾き）と胴の速さも一緒に回す（速さを前の向きのまま残すと、横・後ろへ滑って倒れた。
        s1y_600 で受ける 1 体の 4 秒以内に倒れた割合 0.377）"""
        qa = self.tq_a[ids].unsqueeze(-1) + 3 + torch.arange(4, device=self.device)
        q0 = self.qpos[w.unsqueeze(-1), qa]
        dy = yaw - quat_yaw(q0)
        qd = torch.stack([torch.cos(dy / 2), 0 * dy, 0 * dy, torch.sin(dy / 2)], -1)
        self.qpos[w.unsqueeze(-1), qa] = quat_mul(qd, q0)
        for k in (0, 3):                                 # 胴の速さ・回る速さ（世界の座標）
            va = self.tv_a[ids].unsqueeze(-1) + k + self.ar3
            self.qvel[w.unsqueeze(-1), va] = rot(qd, self.qvel[w.unsqueeze(-1), va])

    def _kclear_scene(self, kw):
        """キーパーのパス（kclear_prob）：場面 kw の、青か赤の 1 体目を蹴り出す役にする。ボールを自分のキーパーエリアの中かそば
        （ゴールの線から 0.15〜3.8 m・横 ±3.5 m。3 割はゴールの線から 1 m 以内の後ろの板のそば）に止めて置き、その 1 体をボールの
        0.5〜1.5 m 手前（ゴール側）に置く。味方の 2 体目をボールの 5〜8 m 前に置き、そこへ kclear_speed（4〜6 m/s）でパスする（pass_mode）。
        蹴り出す役はエリアの罰がない（パスを出し終えたら、ふつうに戻る）。ほかのロボットがボールから 1 m 以内の場面はしない。
        ユーザー 12/17「キーパーは、ボールを蹴る際に味方の選手にパスをする方向に蹴る学習が必要」。"""
        dev, R = self.device, self.R
        n = len(kw)
        if n == 0:
            return
        ids = kw * R + torch.randint(0, 2, (n,), device=dev) * (R // 2)
        mate = self.others_a[ids, 0]
        s = self.team[ids].unsqueeze(-1)
        U = lambda lo, hi: torch.empty(n, device=dev).uniform_(lo, hi)
        gx = -self.goal_x
        bx = torch.where(torch.rand(n, device=dev) < 0.3, gx + U(0.15, 1.0), gx + U(0.15, self.area_d + 0.8))
        b = torch.stack([bx, U(-3.5, 3.5)], -1)
        a = U(-1.2, 1.2)                                 # ボールから見て、ゴール側（後ろ）±70°
        rr = b + U(0.5, 1.5).unsqueeze(-1) * torch.stack([-torch.cos(a), torch.sin(a)], -1)
        rr[:, 0] = rr[:, 0].clamp(gx + 0.25, scene.FIELD_X - SPAWN_MARGIN)
        rr[:, 1] = rr[:, 1].clamp(-scene.FIELD_Y + SPAWN_MARGIN, scene.FIELD_Y - SPAWN_MARGIN)
        m = torch.stack([(b[:, 0] + U(5.0, 8.0)).clamp(max=self.goal_x - self.area_d - 0.3), U(-3.5, 3.5)], -1)
        w = self.wid[ids]
        oth = self.qpos[w[:, None, None], self.tq_a[self.others_a[ids, 1:]].unsqueeze(-1) + torch.arange(2, device=dev)]   # 相手（部屋の座標）
        ok = ((oth - (b * s).unsqueeze(1)).norm(dim=-1).min(-1).values > 1.0) & ((oth - (m * s).unsqueeze(1)).norm(dim=-1).min(-1).values > 0.6)
        ids, mate, w, b, rr, m, s = ids[ok], mate[ok], w[ok], b[ok], rr[ok], m[ok], s[ok]
        if len(ids) == 0:
            return
        self.qpos[w.unsqueeze(-1), self.tq_a[ids].unsqueeze(-1) + torch.arange(2, device=dev)] = rr * s
        self.qpos[w.unsqueeze(-1), self.tq_a[mate].unsqueeze(-1) + torch.arange(2, device=dev)] = m * s
        self._turn_to(ids, w, torch.atan2(((b - rr) * s)[:, 1], ((b - rr) * s)[:, 0]) + torch.empty(len(ids), device=dev).uniform_(-0.6, 0.6))
        self.qpos[w, self.bq:self.bq + 2] = b * s
        self.qvel[w, self.bv:self.bv + 6] = 0.0
        self.last_ball_vel_w[w] = 0.0
        self.kclear_mode[ids] = True
        self.goto_mode[ids] = False
        self.keeper_mode[ids] = False
        self.recv_mark[ids] = False
        self.pass_mode[ids] = True
        self.pass_aim[ids] = -1
        lo, hi = self.cfg["env"].get("kclear_speed", [4.0, 6.0])
        self.kick_v[ids] = torch.empty(len(ids), device=dev).uniform_(lo, hi)
        self.last_base_pos[ids] = rr * s
        self.last_base_pos[mate] = m * s
        al = (self.wid.unsqueeze(0) == w.unsqueeze(1)).any(0).nonzero().flatten()   # その場面の全員
        self.last_ball_pos[al] = self.qpos[self.wid[al], self.bq:self.bq + 2] * self.team[al].unsqueeze(-1)

    def _board_d(self, xy):
        """xy（部屋の座標）から、いちばん近い板（横の板と、ゴールの口を除く奥の板）までの距離。"""
        dy = scene.FIELD_Y - xy[..., 1].abs()
        dx = torch.where(xy[..., 1].abs() < scene.GOAL_Y, torch.full_like(dy, 1e3), scene.FIELD_X - xy[..., 0].abs())
        return torch.minimum(dx, dy)

    def _aim_pick(self, ids, b, inward=None):
        """p2w：ロボット ids の狙う所を選ぶ。b はボール（部屋の座標）。pt_prob（5 割）は中の点（ボールから 3〜6 m、inward の向き ±1.2 rad。
        inward がなければ相手のゴールの向き ±1.2 rad）へパスの強さ（2.5〜3.5 m/s）、ほかは相手のゴールへシュートの強さ。
        板のそばで、ゴールの向きが板から中への向きと 80° より開く時（板に体を入れないと蹴れない）は、中の点にする。"""
        dev, n = self.device, len(ids)
        s = self.team[ids].unsqueeze(-1)
        bt = b * s
        if inward is None:
            base = torch.zeros(n, device=dev)
        else:
            it = inward * s
            base = torch.atan2(it[:, 1], it[:, 0])
        a = base + torch.empty(n, device=dev).uniform_(-1.2, 1.2)
        pd = self.cfg["env"].get("pt_dist", [3.0, 6.0])     # p3g：3〜8 m（試合のパスは狙う点まで 4.4〜7.9 m＝10〜90 % 点。試合の作業 12/20）
        pt = bt + torch.empty(n, 1, device=dev).uniform_(*pd) * torch.stack([torch.cos(a), torch.sin(a)], -1)
        lim = torch.tensor([scene.FIELD_X - 1.0, scene.FIELD_Y - 1.0], device=dev)
        pt = torch.maximum(torch.minimum(pt, lim), -lim)
        use = torch.rand(n, device=dev) < self.cfg["env"].get("pt_prob", 0.5)
        if inward is not None:
            g = torch.stack([self.goal_x - bt[:, 0], -bt[:, 1]], -1)
            use |= (g * it).sum(-1) / g.norm(dim=-1).clamp(min=1e-6) < np.cos(80 / 180 * np.pi)
        self.pt_mode[ids] = use
        self.pt_aim[ids] = pt
        lo, hi = self.cfg["env"].get("soft_speed", [2.5, 3.5])
        self.kick_v[ids] = torch.where(use, torch.empty(n, device=dev).uniform_(lo, hi), self._shot_v(n))

    def _scene_start(self, ids):
        """p2w：場面の主役のロボットを、ボールを蹴る形（行って待つ・キーパー・パスでない）にする。"""
        self.goto_mode[ids] = False
        self.keeper_mode[ids] = False
        self.pass_mode[ids] = False
        self.kclear_mode[ids] = False
        self.recv_mark[ids] = False

    def _place(self, ids, w, xy, yaw):
        lim = torch.tensor([scene.FIELD_X - SPAWN_MARGIN, scene.FIELD_Y - SPAWN_MARGIN], device=self.device)
        xy = torch.maximum(torch.minimum(xy, lim), -lim)
        self.qpos[w.unsqueeze(-1), self.tq_a[ids].unsqueeze(-1) + torch.arange(2, device=self.device)] = xy
        self._turn_to(ids, w, yaw)
        self.last_base_pos[ids] = xy
        return xy

    def _wall_scene(self, ww):
        """p2w：場面 ww のボールを、板から wall_dist m（0.15〜0.5、ボールの真ん中）の所に止めて置く。3 割は隅（横と奥の両方の板のそば）、
        残りの半分ずつは横の板・奥の板（ゴールの口から 0.3 m より外）。1 体（青か赤）をボールから 1〜3 m の中の側に、ボールの方を向けて置く。
        相手は 5 割がボールから 2〜5 m の中の側（同じく狙う所を選ぶ）、ほかは 6〜10 m。ボールが板から 1 m より中へ出たら、最後に触れた 1 体にほうび。
        試合の作業 12/19、ユーザー：「ボールが隅にあるときにどうするかを学習すべき」（青が隅のボールでもたもたしている間に、赤が動かした）。"""
        dev, R = self.device, self.R
        n = len(ww)
        if n == 0:
            return
        U = lambda lo, hi: torch.empty(n, device=dev).uniform_(lo, hi)
        sgn = lambda: torch.where(torch.rand(n, device=dev) < 0.5, 1.0, -1.0)
        lo, hi = self.cfg["env"].get("wall_dist", [0.15, 0.5])
        cp = self.cfg["env"].get("wall_corner_prob", 0.3)
        k = torch.rand(n, device=dev)
        corner, side = k < cp, (k >= cp) & (k < cp + (1 - cp) / 2)
        end = ~corner & ~side
        sx, sy = sgn(), sgn()
        bx = torch.where(side, U(-scene.FIELD_X + 0.6, scene.FIELD_X - 0.6), sx * (scene.FIELD_X - U(lo, hi)))
        by = torch.where(end, sy * U(scene.GOAL_Y + 0.3, scene.FIELD_Y - 0.6), sy * (scene.FIELD_Y - U(lo, hi)))
        b = torch.stack([bx, by], -1)
        inward = torch.stack([torch.where(side, torch.zeros_like(sx), -sx), torch.where(end, torch.zeros_like(sy), -sy)], -1)
        inward = inward / inward.norm(dim=-1, keepdim=True)
        self.qpos[ww, self.bq:self.bq + 2] = b
        self.qpos[ww, self.bq + 2] = scene.BALL_R
        self.qvel[ww, self.bv:self.bv + 6] = 0.0
        self.last_ball_vel_w[ww] = 0.0
        base = torch.atan2(inward[:, 1], inward[:, 0])
        r0 = torch.randint(0, R, (n,), device=dev)
        main_xy = None
        for r in range(R):
            ids = ww * R + (r0 + r) % R
            if r == 0:
                near = torch.ones(n, dtype=torch.bool, device=dev)
                a, d = base + U(-1.2, 1.2), U(1.0, 3.0)
            else:
                near = torch.rand(n, device=dev) < self.cfg["env"].get("wall_opp_near", 0.5)
                a = torch.where(near, base + U(-1.4, 1.4), U(0.0, 2 * np.pi))
                d = torch.where(near, U(2.0, 5.0), U(6.0, 10.0))
            xy = b + d.unsqueeze(-1) * torch.stack([torch.cos(a), torch.sin(a)], -1)
            if main_xy is not None:                      # 主役に 0.8 m より近ければ、遠くへ
                bad = (xy - main_xy).norm(dim=-1) < 0.8
                xy[bad] = b[bad] + 7.0 * inward[bad]
                near &= ~bad
            to = b - xy
            yaw = torch.where(near, torch.atan2(to[:, 1], to[:, 0]) + U(-0.6, 0.6), U(0.0, 2 * np.pi))
            xy = self._place(ids, ww, xy, yaw)
            if r == 0:
                main_xy = xy
            nr = ids[near]
            self._scene_start(nr)
            self._aim_pick(nr, b[near], inward[near])
        self.wall_on[ww] = True
        self.last_touch[ww] = -1
        al = (ww.unsqueeze(-1) * R + torch.arange(R, device=dev)).flatten()
        self.last_ball_pos[al] = self.qpos[self.wid[al], self.bq:self.bq + 2] * self.team[al].unsqueeze(-1)

    def _passby_scene(self, pw):
        """p2w：場面 pw の 1 体（青か赤）の前・横（向きから ±1.8 rad）を、passby_speed m/s（2〜4。いちばん近い所での速さ）のボールが、いちばん近い所で
        passby_dist m（0.3〜1.2）を通り過ぎる（0.5〜1.0 秒後にいちばん近い所）。相手は 6〜10 m。狙う所は _aim_pick（5 割は中の点へパスの強さ、ほかはシュート）。
        足が触れたらほうび、触れずに 2 m より遠くへ行ったら罰。試合の作業 12/19、ユーザー：「ボールがすぐ近くを通っているのに足を出さないでそのままスルーしている」。"""
        dev, R = self.device, self.R
        n = len(pw)
        if n == 0:
            return
        U = lambda lo, hi: torch.empty(n, device=dev).uniform_(lo, hi)
        rp = torch.stack([U(-scene.FIELD_X + 2.0, scene.FIELD_X - 2.0), U(-scene.FIELD_Y + 1.5, scene.FIELD_Y - 1.5)], -1)
        yaw = U(0.0, 2 * np.pi)
        phi = yaw + U(-1.8, 1.8)
        u = torch.stack([torch.cos(phi), torch.sin(phi)], -1)
        t = torch.stack([-torch.sin(phi), torch.cos(phi)], -1) * torch.where(torch.rand(n, device=dev) < 0.5, 1.0, -1.0).unsqueeze(-1)
        c = U(*self.cfg["env"].get("passby_dist", [0.3, 1.2]))
        v1 = U(*self.cfg["env"].get("passby_speed", [2.0, 4.0]))
        t0 = U(0.5, 1.0)
        # p3e：passby_in_prob の場面は、相手が蹴ったように前（向きから ±passby_in_ang rad）の遠くから自分の方へ来る（胴の横 passby_in_dist m を、passby_in_t0 秒後に通る）
        e = self.cfg["env"]
        inc = torch.rand(n, device=dev) < e.get("passby_in_prob", 0.0)
        if inc.any():
            a = yaw + U(-e.get("passby_in_ang", 1.05), e.get("passby_in_ang", 1.05))
            w = torch.stack([torch.cos(a), torch.sin(a)], -1)                      # ロボットからボールの出どころへ
            sd = torch.where(torch.rand(n, device=dev) < 0.5, 1.0, -1.0).unsqueeze(-1)
            u = torch.where(inc.unsqueeze(-1), torch.stack([-w[:, 1], w[:, 0]], -1) * sd, u)
            t = torch.where(inc.unsqueeze(-1), -w, t)
            c = torch.where(inc, U(*e.get("passby_in_dist", [0.0, 1.5])), c)
            v1 = torch.where(inc, U(*e.get("passby_in_speed", [1.5, 4.0])), v1)
            t0 = torch.where(inc, U(*e.get("passby_in_t0", [1.0, 2.5])), t0)
        v0 = v1 + scene.ROLL_DECEL * t0
        s = (0.5 * (v0 + v1) * t0).unsqueeze(-1)
        near = rp + c.unsqueeze(-1) * u
        lim = torch.tensor([scene.FIELD_X - 0.3, scene.FIELD_Y - 0.3], device=dev)
        inside = lambda p: (p.abs() <= lim).all(-1)
        flip = ~inside(near - t * s) & ~inc              # 板の外から来る時は、反対の向きから通す（前から来る場面は置かない）
        t = torch.where(flip.unsqueeze(-1), -t, t)
        b0 = near - t * s
        ok = inside(b0) & inside(near)
        pw, rp, yaw, t, v0, b0, near, inc = pw[ok], rp[ok], yaw[ok], t[ok], v0[ok], b0[ok], near[ok], inc[ok]
        n = len(pw)
        if n == 0:
            return
        r0 = torch.randint(0, R, (n,), device=dev)
        ids = pw * R + r0
        self._place(ids, pw, rp, yaw)
        for r in range(1, R):
            o = pw * R + (r0 + r) % R
            a = torch.rand(n, device=dev) * (2 * np.pi)
            d = torch.empty(n, device=dev).uniform_(6.0, 10.0)
            op = rp + d.unsqueeze(-1) * torch.stack([torch.cos(a), torch.sin(a)], -1)
            oy = torch.rand(n, device=dev) * (2 * np.pi)
            if r == 1:                                   # p3e：前から来る場面は、相手を出どころの後ろ 0.5〜1 m に、こちらを向けて置く
                ob = b0 - t * torch.empty(n, 1, device=dev).uniform_(0.5, 1.0)
                op = torch.where((inc & inside(ob)).unsqueeze(-1), ob, op)
                oy = torch.where(inc & inside(ob), torch.atan2(t[:, 1], t[:, 0]), oy)
            self._place(o, pw, op, oy)
        self.qpos[pw, self.bq:self.bq + 2] = b0
        self.qpos[pw, self.bq + 2] = scene.BALL_R
        self.qvel[pw, self.bv:self.bv + 6] = 0.0
        self.qvel[pw, self.bv:self.bv + 2] = t * v0.unsqueeze(-1)
        self.last_ball_vel_w[pw] = t * v0.unsqueeze(-1)      # 転がし始めを蹴りと数えない
        self._scene_start(ids)
        self._aim_pick(ids, near)
        self.pby_on[ids] = True
        self.pby_t[ids] = 0.0
        al = (pw.unsqueeze(-1) * R + torch.arange(R, device=dev)).flatten()
        self.last_ball_pos[al] = self.qpos[self.wid[al], self.bq:self.bq + 2] * self.team[al].unsqueeze(-1)

    def _clear_scene(self, cw):
        """kc1：キーパーの蹴り出し。場面 cw の 1 体（青か赤）の前に、自分のゴールの前（ゴールの線から 1〜3.5 m、横 ±2.5 m）の止まったボールを置き、
        ボールの後ろ 0.3〜1.0 m（短い助走）からボールの方を向いて始める。狙いはボールから 6 m 先・前 ±60°、強さ clear_speed（4〜5 m/s）。相手は 6〜10 m。
        蹴り始めてから 3 秒倒れずに立っていたら（0.25 秒後に clear_strong_v m/s より速く蹴った時だけ）ほうび、3 秒以内に倒れたら罰（_kick_track）。
        試合の作業 12/21：基準 1.3 の「キーパーが蹴り出した後 3 秒以内に自分だけで倒れた割合 5 % 以下」が、今 3〜10 %（重みでばらつく）。"""
        dev, R = self.device, self.R
        n = len(cw)
        if n == 0:
            return
        e = self.cfg["env"]
        U = lambda lo, hi: torch.empty(n, device=dev).uniform_(lo, hi)
        D = lambda a: torch.stack([torch.cos(a), torch.sin(a)], -1)
        r0 = torch.randint(0, R, (n,), device=dev)
        ids = cw * R + r0
        s = self.team[ids].unsqueeze(-1)
        flip = (s[:, 0] < 0).float() * np.pi
        # チームの座標（攻める向きが +x）で置く
        b = torch.stack([U(-scene.FIELD_X + 1.0, -scene.FIELD_X + 3.5), U(-2.5, 2.5)], -1)
        # kc2：clear_spot_prob の割合で、ボールを ①今の所 ②ゴールの線のすぐ前（奥の板から 0.3〜1 m、ゴールの口の中）③ゴールの口の横（横 1.3〜2.0 m）
        # ④エリアの横の隅（横 2.0〜3.0 m）に置く。試合の作業 12/22：目の試合の自分のゴールへの点の半分は、キーパーが触れて入れた
        sp_p = torch.tensor(e.get("clear_spot_prob", [1.0, 0.0, 0.0, 0.0]), device=dev)
        k = torch.multinomial(sp_p / sp_p.sum(), n, replacement=True)
        sy = torch.where(torch.rand(n, device=dev) < 0.5, -1.0, 1.0)
        bx = -scene.FIELD_X + U(0.3, 1.0)
        by = torch.where(k == 1, U(-scene.GOAL_Y, scene.GOAL_Y), torch.where(k == 2, sy * U(scene.GOAL_Y, 2.0), sy * U(2.0, scene.AREA_Y)))
        b = torch.where((k > 0).unsqueeze(-1), torch.stack([bx, by], -1), b)
        a = U(-1.05, 1.05)
        d = U(0.3, 1.0)
        ph = a + np.pi + U(-0.5, 0.5)                   # ボールから見た立つ向き（狙いの反対）
        # 板とボールの間に入らない時は、ボールの横（中の方、斜め後ろ 90〜125°）から始める
        bad = (b[:, 0] + d * torch.cos(ph)) < -scene.FIELD_X + 0.3
        side = torch.where(b[:, 1] > 0, -1.0, 1.0) * U(np.pi / 2, np.pi / 2 + 0.6)
        ph = torch.where(bad, side, ph)
        p = b + d.unsqueeze(-1) * D(ph)
        p[:, 0] = p[:, 0].clamp(min=-scene.FIELD_X + 0.3)
        yaw = torch.atan2((b - p)[:, 1], (b - p)[:, 0]) + U(-0.4, 0.4)
        lim = torch.tensor([scene.FIELD_X - 1.0, scene.FIELD_Y - 1.0], device=dev)
        pt = torch.maximum(torch.minimum(b + U(*e.get("clear_dist", [6.0, 6.0])).unsqueeze(-1) * D(a), lim), -lim)
        self._place(ids, cw, p * s, yaw + flip)
        for r in range(1, R):
            o = cw * R + (r0 + r) % R
            op = b * s + U(6.0, 10.0).unsqueeze(-1) * D(U(0.0, 2 * np.pi))
            self._place(o, cw, op, U(0.0, 2 * np.pi))
        self.qpos[cw, self.bq:self.bq + 2] = b * s
        self.qpos[cw, self.bq + 2] = scene.BALL_R
        self.qvel[cw, self.bv:self.bv + 6] = 0.0
        self.last_ball_vel_w[cw] = 0.0
        self.wall_on[cw] = False
        self.last_touch[cw] = -1
        self._scene_start(ids)
        self.pby_on[ids] = False
        self.pt_mode[ids] = True
        self.pt_aim[ids] = pt
        self.kick_v[ids] = U(*e.get("clear_speed", [4.0, 5.0]))
        self.kcl_on[ids] = True
        al = (cw.unsqueeze(-1) * R + torch.arange(R, device=dev)).flatten()
        self.last_ball_pos[al] = self.qpos[self.wid[al], self.bq:self.bq + 2] * self.team[al].unsqueeze(-1)

    def _pass2_scene(self, pw):
        """p4a：2 対 2 のパス（robots_per_world 4）。場面 pw の攻める側（青か赤）の 1 体目（出し手）を、止まったボールの後ろ 0.5〜1.5 m に置き、
        2 体目（受け手）をボールから pass2_dist m（3〜8）・相手のゴールの向き ±1.0 rad に「行って待つ」で立たせる。相手 2 体はボールから
        pass2_def_dist m（2.5〜6）の所からボールを取りに来る。出し手の狙いは受け手の足もと、強さは 1 m/s 残して着く強さ（2.5〜3.5 m/s に収める）。
        受け手が先に触れたら、出し手と受け手の両方にほうび（_pass2_track）。試合の作業 12/20：試合のパスが届いた割合は 0.22〜0.32 で、
        1 対 1 の場の小さな直しでは動かない（1 対 1 の場に味方がいない）。最終目標「ボールを奪った選手が前の味方へパス、その選手がシュート」。"""
        dev, R = self.device, self.R
        n = len(pw)
        if n == 0 or R < 4:
            return
        e = self.cfg["env"]
        U = lambda lo, hi: torch.empty(n, device=dev).uniform_(lo, hi)
        D = lambda a: torch.stack([torch.cos(a), torch.sin(a)], -1)
        lim = torch.tensor([scene.FIELD_X - SPAWN_MARGIN, scene.FIELD_Y - SPAWN_MARGIN], device=dev)
        inside = lambda p: (p.abs() <= lim).all(-1)
        # チームの座標（攻める向きが +x）で置く
        b = torch.stack([U(-scene.FIELD_X + 2.0, scene.FIELD_X - 3.5), U(-scene.FIELD_Y + 1.0, scene.FIELD_Y - 1.0)], -1)
        a = U(-1.0, 1.0)
        d = U(*e.get("pass2_dist", [3.0, 8.0]))
        q = b + d.unsqueeze(-1) * D(a)
        ap = a + U(-0.8, 0.8)
        p = b - U(0.5, 1.5).unsqueeze(-1) * D(ap)
        ok = inside(q) & inside(p) & ~self._in_area(q, 0.5) & ~self._in_area(b, 0.5) & ~self._in_area(p, 0.3)
        pw, b, q, p, d = pw[ok], b[ok], q[ok], p[ok], d[ok]
        n = len(pw)
        if n == 0:
            return
        U = lambda lo, hi: torch.empty(n, device=dev).uniform_(lo, hi)
        side = torch.where(torch.rand(n, device=dev) < 0.5, 1.0, -1.0)          # 攻める側：1 は青（0・1 番）、-1 は赤（2・3 番）
        base = torch.where(side > 0, 0, R // 2)
        P, Q = pw * R + base, pw * R + base + 1
        flip = (side < 0).float() * np.pi
        taken = [b, p, q]
        defs = []
        for k in range(2):                               # 相手：ボールから 2.5〜6 m、ほかのロボット・ボールから 1.2 m より離れた所（8 回まで選び直す）
            xy = b + U(*e.get("pass2_def_dist", [2.5, 6.0])).unsqueeze(-1) * D(U(0.0, 2 * np.pi))
            for _ in range(8):
                xy = torch.maximum(torch.minimum(xy, lim), -lim)
                bad = torch.stack([(xy - t).norm(dim=-1) < 1.2 for t in taken], -1).any(-1) | self._in_area(xy, 0.3)
                if not bad.any():
                    break
                nx = b + U(*e.get("pass2_def_dist", [2.5, 6.0])).unsqueeze(-1) * D(U(0.0, 2 * np.pi))
                xy = torch.where(bad.unsqueeze(-1), nx, xy)
            taken.append(xy)
            defs.append(xy)
        s = side.unsqueeze(-1)
        to = lambda f, t: torch.atan2((t - f)[:, 1], (t - f)[:, 0])
        self._place(P, pw, p * s, to(p, b) + flip + U(-0.4, 0.4))
        self._place(Q, pw, q * s, to(q, b) + flip + U(-0.6, 0.6))
        for k in range(2):
            o = pw * R + (R // 2 - base) + k
            self._place(o, pw, defs[k] * s, to(defs[k], b) + flip + U(-1.0, 1.0))
            self._scene_start(o)
            self.pt_mode[o] = False
            self.pby_on[o] = False
            self.kick_v[o] = self._shot_v(n)
        self.qpos[pw, self.bq:self.bq + 2] = b * s
        self.qpos[pw, self.bq + 2] = scene.BALL_R
        self.qvel[pw, self.bv:self.bv + 6] = 0.0
        self.last_ball_vel_w[pw] = 0.0
        self.wall_on[pw] = False
        self.last_touch[pw] = -1
        self._scene_start(P)
        self.pby_on[P] = False
        self.pt_mode[P] = True
        self.pt_aim[P] = q
        arr = e.get("pass2_arrive", 1.0)
        lo, hi = e.get("soft_speed", [2.5, 3.5])
        self.kick_v[P] = ((arr ** 2 + 2 * scene.ROLL_DECEL * d).sqrt() + U(-0.2, 0.2)).clamp(lo, hi)
        self._scene_start(Q)
        self.pby_on[Q] = False
        self.pt_mode[Q] = False
        self.goto_mode[Q] = True
        self.goto_pt[Q] = q
        self.goto_cnt[Q] = 0.0
        self.kick_v[Q] = self._shot_v(n)
        self.p2_on[pw] = True
        self.p2_kicked[pw] = False
        self.p2_P[pw], self.p2_Q[pw] = P, Q
        self.p2_t[pw] = 0.0
        self.p2_kt[pw] = 0.0
        al = (pw.unsqueeze(-1) * R + torch.arange(R, device=dev)).flatten()
        self.last_ball_pos[al] = self.qpos[self.wid[al], self.bq:self.bq + 2] * self.team[al].unsqueeze(-1)

    def _pass2_track(self):
        """p4a：2 対 2 のパスの場面を進める。蹴る前は、出し手の狙いを受け手の今の所に、受け手は行って待つのまま。
        出し手が蹴り始めたら（ka_start）、受け手は pass2_switch_s 秒（0.5）後かボールが 2.5 m に来たらボールを蹴る形（相手のゴールへシュート）に、
        出し手は前へ 1.5 m の所へ行って待つ。蹴った後に、足の端が touch_dist m（0.2）以内に来た初めのロボットが受け手なら届いた（p2_ev：出し手と受け手）。
        相手・出し手（蹴り始めから 0.5 秒より後）が先なら失敗、蹴ってから pass2_end_s 秒（4）・蹴る前に pass2_wait_s 秒（5）で終わり。"""
        N, dev, e = self.num_envs, self.device, self.cfg["env"]
        self.p2_ev = torch.zeros(N, dtype=torch.bool, device=dev)
        self.p2_res = torch.zeros(self.W, dtype=torch.long, device=dev)
        on = self.p2_on
        if not on.any():
            return
        self.p2_t += on.float()
        self.p2_kt += (on & self.p2_kicked).float()
        P, Q = self.p2_P, self.p2_Q
        e2b = (self.feet_edge_pos[..., 0:2] - self.ball_pos[:, None, None, 0:2]).norm(dim=-1).min(-1).values.min(-1).values
        touch = e2b < self.cfg["rewards"].get("touch_dist", 0.2)
        wait = on & ~self.p2_kicked
        wq, wp = Q[wait], P[wait]
        self.pt_aim[wp] = self.base_t[wq]
        self.goto_mode[wq] = True
        self.goto_cnt[wq] = 0.0                          # 点で止まっても（goto_hold）ボールを蹴る形に戻らない
        self.goto_pt[wq] = torch.where(((self.goto_pt[wq] - self.base_t[wq]).norm(dim=-1) > 0.5).unsqueeze(-1), self.goto_pt[wq], self.base_t[wq])
        k = wait & self.ka_start[P]
        self.p2_kicked |= k
        self.p2_kt[k] = 0.0
        kp = P[k]
        if len(kp) > 0:
            pt = self.base_t[kp] + torch.tensor([1.5, 0.0], device=dev)
            pt[:, 0] = pt[:, 0].clamp(max=self.goal_x - self.area_d - 0.8)
            self.goto_mode[kp] = True
            self.goto_pt[kp] = pt
            self.goto_cnt[kp] = 0.0
        fp = P[on & self.p2_kicked & self.ka_fire[P]]    # 蹴って 0.25 秒後を見終わったら（kick_match・kick_fast は中の点へのパスとして見た）、狙いをゴールに戻す
        self.pt_mode[fp] = False
        kd = on & self.p2_kicked
        qb = (self.ball_pos[Q, :2] - self.base_pos[Q, :2]).norm(dim=-1)
        sw = kd & self.goto_mode[Q] & ((self.p2_kt > e.get("pass2_switch_s", 0.5) / self.dt) | (qb < 2.5))
        self.goto_mode[Q[sw]] = False
        act = kd & (self.p2_kt > 0)
        tw = touch.view(self.W, self.R)
        rid0 = (P - P % self.R)
        tq = tw.gather(1, (Q - rid0).unsqueeze(-1)).squeeze(-1)
        tp = tw.gather(1, (P - rid0).unsqueeze(-1)).squeeze(-1) & (self.p2_kt > 0.5 / self.dt)
        mine = torch.zeros_like(tw)
        mine.scatter_(1, (Q - rid0).unsqueeze(-1), True)
        mine.scatter_(1, (P - rid0).unsqueeze(-1), True)
        td = (tw & ~mine).any(-1)
        hit = act & tq & ~td
        res = torch.zeros_like(self.p2_res)
        res = torch.where(act & td, 2, res)
        res = torch.where(act & tp & ~tq & ~td, 3, res)
        res = torch.where(hit, 1, res)
        res = torch.where((res == 0) & kd & (self.p2_kt > e.get("pass2_end_s", 4.0) / self.dt), 4, res)
        res = torch.where((res == 0) & wait & (self.p2_t > e.get("pass2_wait_s", 5.0) / self.dt), 6, res)
        gone = self.reset_buf[P] | self.reset_buf[Q] | self.ball_reset_w
        res = torch.where((res == 0) & on & gone, torch.where(self.p2_kicked, 5, 6), res)
        res = torch.where(on, res, 0)
        hw = (res == 1).nonzero().flatten()
        self.p2_ev[P[hw]] = True
        self.p2_ev[Q[hw]] = True
        end = res > 0
        un = end & self.goto_mode[Q] & ~self.p2_kicked    # 蹴る前に終わった：受け手もボールを蹴る形に
        self.goto_mode[Q[un]] = False
        ep = P[end & (self.ka_cnt[P] == 0)]
        self.pt_mode[ep] = False
        self.p2_res = res
        self.p2_on &= ~end

    def _scene_track(self):
        """p2w：足の端がボールから touch_dist m（0.2）以内なら触れた。板のそばの場面は、ボールが板から wall_out_dist m（1.0）より中へ出たら
        最後に触れた 1 体にほうび（wall_ev）。すぐ近くを通る場面は、触れた（pby_ev）・触れずに 2 m より遠くへ行った（pby_miss）・3 秒で終わる。"""
        N = self.num_envs
        e2b = (self.feet_edge_pos[..., 0:2] - self.ball_pos[:, None, None, 0:2]).norm(dim=-1).min(-1).values.min(-1).values
        touch = e2b < self.cfg["rewards"].get("touch_dist", 0.2)
        tw = torch.full((self.W,), -1, dtype=torch.long, device=self.device)
        ti = touch.nonzero().flatten()
        tw[self.wid[ti]] = ti
        self.last_touch = torch.where(tw >= 0, tw, self.last_touch)
        out = self.wall_on & (self._board_d(self.ball_pos_w[:, :2]) > self.cfg["rewards"].get("wall_out_dist", 1.0))
        self.wall_ev = out[self.wid] & (self.last_touch[self.wid] == torch.arange(N, device=self.device))
        self.wall_on &= ~out & ~self.ball_reset_w
        self.pby_t += self.pby_on.float()
        rel = self.ball_t - self.base_t
        gone = (rel.norm(dim=-1) > 2.0) & ((rel * self.ball_vel_t).sum(-1) > 0)
        self.pby_ev = self.pby_on & touch
        self.pby_miss = self.pby_on & ~touch & gone & (self.pby_t > 0.3 / self.dt)
        self.pby_on &= ~(self.pby_ev | self.pby_miss | (self.pby_t > self.cfg["env"].get("passby_end_s", 3.0) / self.dt) | self.ball_reset_buf)

    # ------------------------------------------------------------------
    def step(self, actions):
        cfg, w = self.cfg, self.wid
        w2 = w.unsqueeze(-1)
        self.actions[:] = torch.clip(actions, -cfg["normalization"]["clip_actions"], cfg["normalization"]["clip_actions"])
        dof_targets = self.default_dof_pos + cfg["control"]["action_scale"] * self.actions
        dt_sim = cfg["sim"]["dt"]
        self.last_ball_vel_w[:] = self.qvel[:, self.bv:self.bv + 2]
        for i in range(cfg["control"]["decimation"]):
            sel = (self.delay_steps == i).unsqueeze(-1)
            self.last_dof_targets = torch.where(sel, dof_targets, self.last_dof_targets)
            self.ctrl[w2, self.act_a] = self.last_dof_targets
            vb = self.qvel[:, self.bv:self.bv + 2]
            sp = vb.norm(dim=-1)
            on = (self.qpos[:, self.bq + 2] < scene.BALL_R + 0.002) & (sp > 1e-9)
            F = self.ball_mass * torch.minimum(self.ball_decel, sp / dt_sim)
            self.ball_friction_force_w = torch.where(on.unsqueeze(-1), -F.unsqueeze(-1) * vb / sp.clamp(min=1e-9).unsqueeze(-1), 0.0)
            self.xfrc[:, self.ball] = 0.0
            self.xfrc[:, self.ball, :2] = self.ball_friction_force_w
            self.xfrc[w2, self.trunk_a.unsqueeze(-1), self.ar3] = self.pushing_force + self.bump_f * (self.bump_cnt > 0).float().unsqueeze(-1)
            self.xfrc[w2, self.trunk_a.unsqueeze(-1), 3 + self.ar3] = self.pushing_torque
            mjw.step(self.wm, self.wd)
            self.qpos[:, self.bq + 2] = scene.BALL_R
            self.qvel[:, self.bv + 2] = 0.0
        self._refresh()
        self._update_contacts()
        if self.R > 1:                                  # 行く点で goto_hold 秒止まったら、ボールを狙う形に戻る
            at = self.goto_mode & ((self.goto_pt - self.base_t).norm(dim=-1) < 0.3)
            self.goto_cnt[:] = (self.goto_cnt + at.float()) * at.float()
            back = self.goto_cnt > self.cfg["env"].get("goto_hold", 3.0) / self.dt
            self.goto_mode &= ~(back & ~self.keeper_mode)
            self._goto_legs()
            if self.keeper_mode.any():                  # キーパーの練習：keeper_hop 秒ごとに、行く点を 0.3〜2 m 動かす
                self.keeper_cnt -= 1
                hop = (self.keeper_mode & (self.keeper_cnt <= 0)).nonzero().flatten()
                if len(hop) > 0:
                    self.goto_pt[hop] = self._keeper_pt(self.goto_pt[hop], len(hop))
                    lo, hi = self.cfg["env"].get("keeper_hop", [0.7, 2.0])
                    self.keeper_cnt[hop] = torch.empty(len(hop), device=self.device).uniform_(lo, hi) / self.dt
                    self.goto_cnt[hop] = 0.0
        else:
            self.kpos_new[:] = False
            if self.sec_cnt.gt(0).any():                # k1c：止めた後の 2 発目。こぼれたボールの所から、もう一度ゴールへ撃つ（試合では、こぼれ球を 1〜3 m からすぐ蹴られる）
                act = self.sec_cnt > 0
                self.sec_cnt[act] -= 1
                b = self.ball_t
                gd = (b - torch.tensor([-self.goal_x, 0.0], device=self.device)).norm(dim=-1)
                ok = (b[:, 0] > -self.goal_x + 0.5) & (gd < self.cfg["env"].get("save_second_dist", 5.0)) & ((b - self.base_t).norm(dim=-1) > 0.6)
                fire = (act & (self.sec_cnt <= 0) & ok).nonzero().flatten()
                if len(fire) > 0:
                    self._fire_shot(fire, self.ball_t[fire], self.base_t[fire, 1])
                    self.kpos_new[fire] = True
                    self.sec_shot[fire] = True
                    self.dive_hit[fire] = False                 # k2b：2 発目も止めた・入れられたを数え直す
                    self.dive_t[fire] = 0.0
            if self.kpos_cnt.gt(0).any():               # k1：位置取りの点をボールに合わせて動かす。待つ時間が来たらシュート、その少し後にふつうの形へ
                kp = self.goto_mode & self.keeper_mode
                pt = self._kpos_pt(self.ball_t[kp])
                if self.cfg["env"].get("kpos_block", False):   # k1d：ボールがゴールへ向かって来たら、点をボールの通り道とゴールの少し前の線の交わる所に（試合の keeper1 の block と同じ）
                    bp, th = self._block_pt(self.ball_t[kp], self.ball_vel_t[kp])
                    pt = torch.where(th.unsqueeze(-1), bp, pt)
                self.goto_pt[kp] = pt
                end = self.kpos_hold & self.kpos_fired & ~self.save_mode   # k1d：止めた・入れられた（向かって来なくなった）ら、ふつうの形へ
                if end.any():
                    self.goto_mode &= ~end
                    self.keeper_mode &= ~end
                    self.kpos_fired &= ~end
                    self.kpos_hold &= ~end
                    self.kpos_cnt[end] = 0.0
                act = self.kpos_cnt > 0
                self.kpos_cnt[act] -= 1
                done = act & (self.kpos_cnt <= 0)
                sw = (done & self.kpos_fired).nonzero().flatten()
                b = self.ball_t
                ok = (b[:, 0] > -self.goal_x + 1.0) & ((b - torch.tensor([-self.goal_x, 0.0], device=self.device)).norm(dim=-1) < 6.5)
                fire = (done & ~self.kpos_fired & ok).nonzero().flatten()   # 切り替えた歩に、もう一度撃たない
                no = done & ~self.kpos_fired & ~ok              # ボールがゴールの前 1〜6.5 m にない（位置取りの間に蹴り出した）時は撃たずに、ふつうの形へ
                self.goto_mode &= ~no
                self.keeper_mode &= ~no
                if len(sw) > 0:
                    self.goto_mode[sw] = False
                    self.keeper_mode[sw] = False
                    self.kpos_fired[sw] = False
                if len(fire) > 0:
                    self._fire_shot(fire, self.ball_t[fire], self.base_t[fire, 1])
                    self.kpos_fired[fire] = True
                    self.kpos_new[fire] = True
                    self.kpos_cnt[fire] = torch.empty(len(fire), device=self.device).uniform_(*self.cfg["env"].get("keeper_switch", [0.1, 0.3])) / self.dt
                    hold = fire[torch.rand(len(fire), device=self.device) < self.cfg["env"].get("kpos_hold_prob", 0.0)]
                    self.kpos_hold[hold] = True              # k1d：合図を待たずに、位置取りの形（蹴る強さ 0）のままシュートを止める
                    self.kpos_cnt[hold] = 1e9
        if self.R == 1 and (self.goto_mode & ~self.keeper_mode).any():   # p1g（1 体）：点で goto_hold 秒止まったら、p1_goto_again の割合で次の点へ、ほかはボールを蹴る形に戻る
            at = self.goto_mode & ~self.keeper_mode & ((self.goto_pt - self.base_t).norm(dim=-1) < 0.3)
            self.goto_cnt[:] = (self.goto_cnt + at.float()) * at.float()
            back = (self.goto_cnt > self.cfg["env"].get("goto_hold", 3.0) / self.dt).nonzero().flatten()
            if len(back) > 0:
                again = torch.rand(len(back), device=self.device) < self.cfg["env"].get("p1_goto_again", 0.5)
                lim = torch.tensor([scene.FIELD_X - 0.5, scene.FIELD_Y - 0.5], device=self.device)
                if again.any():
                    ba = back[again]
                    self.goto_pt[ba] = self._p1_goto_pt(ba, self.base_pos[ba, :2], lim)
                self.goto_mode[back[~again]] = False
                self.goto_cnt[back] = 0.0
        self.episode_length_buf += 1
        self.world_length_buf += 1
        self.common_step_counter += 1
        self._kick_robots()
        self._push_robots()
        self._kick_balls()
        self._reset_balls()
        self._check_termination()
        self._compute_reward()
        self.extras["time_outs"] = self.time_out_buf | self.ball_reset_buf
        self.extras["last_amp_obs"] = self._compute_amp_obs()
        st = self.extras["stats"]
        st["area"] = self._in_area(self.base_pos[:, :2]).float().mean()
        st["bump"] = self.bump.float().mean()
        if self.reset_buf.any():
            self._reset_idx()
            self._refresh()
        self._compute_observations()
        self.last_actions[:] = self.actions
        self.last_root_vel[:] = self._rows(self.qvel, self.tv_a, 6)
        self.last_feet_pos[:] = self.feet_pos
        self.last_base_pos[:] = self.base_pos[:, 0:2]
        self.last_ball_pos[:] = self.ball_t
        return self.obs_buf, self.rew_buf, self.reset_buf, self.extras

    def _kick_robots(self):
        rz = self.cfg["randomization"]
        if self.common_step_counter % int(np.ceil(rz["kick_interval_s"] / self.dt)) == 0:
            w2 = self.wid.unsqueeze(-1)
            lin, ang = self.tv_a.unsqueeze(-1) + self.ar3, self.tv_a.unsqueeze(-1) + 3 + self.ar3
            self.qvel[w2, lin] = apply_randomization(self.qvel[w2, lin], rz.get("kick_lin_vel"))
            self.qvel[w2, ang] = apply_randomization(self.qvel[w2, ang], rz.get("kick_ang_vel"))

    def _push_robots(self):
        rz = self.cfg["randomization"]
        period = int(np.ceil(rz["push_interval_s"] / self.dt))
        if self.common_step_counter % period == 0:
            self.pushing_force = apply_randomization(torch.zeros_like(self.pushing_force), rz.get("push_force"))
            self.pushing_torque = apply_randomization(torch.zeros_like(self.pushing_torque), rz.get("push_torque"))
        elif self.common_step_counter % period == int(np.ceil(rz["push_duration_s"] / self.dt)):
            self.pushing_force.zero_()
            self.pushing_torque.zero_()
        bi = rz.get("bump_interval_s", 0.0)
        if bi > 0:                                      # p1g：1 体ずつ、平均 bump_interval_s 秒に 1 回、横から bump_force N を bump_dur 秒（ぶつかられた代わり）
            self.bump_cnt = (self.bump_cnt - 1).clip(min=0)   # 試合で、キッカーがぶつかって倒れたのは 48 試合で 420 回（試合の作業 12/18）
            new = (self.bump_cnt <= 0) & (torch.rand(self.num_envs, device=self.device) < self.dt / bi)
            n = int(new.sum())
            if n > 0:
                a = torch.rand(n, device=self.device) * (2 * np.pi)
                f = torch.empty(n, device=self.device).uniform_(*rz.get("bump_force", [40.0, 100.0]))
                self.bump_f[new] = torch.stack([f * torch.cos(a), f * torch.sin(a), torch.zeros_like(f)], -1)
                self.bump_cnt[new] = torch.empty(n, device=self.device).uniform_(*rz.get("bump_dur", [0.1, 0.25])) / self.dt

    def _kick_balls(self):
        rz = self.cfg["randomization"]
        hit = torch.rand(self.W, device=self.device) < rz["kick_ball_prob"]
        slow = self.ball_vel_w.norm(dim=-1) < 0.1
        add = (hit & slow).float().unsqueeze(-1) * rz["kick_ball_vel"] * torch.randn(self.W, 2, device=self.device)
        self.qvel[:, self.bv:self.bv + 2] += add

    def _reset_balls(self):
        """たまにボールを置き直す（清華大学と同じ）。R が 2 以上の時は、キーパーエリアの中で 1 秒止まったボールも置き直す（キッカーは取りに行けない）。"""
        self.ball_reset_w[:] = torch.rand(self.W, device=self.device) < self.cfg["randomization"]["reset_ball_prob"]
        if self.R > 1:
            stuck = self._in_area(self.ball_pos_w[:, :2]) & (self.ball_vel_w.norm(dim=-1) < 0.2) & ~self._in_goal_w(self.ball_pos_w)
            kcw = torch.zeros(self.W, dtype=torch.bool, device=self.device)
            kcw[self.wid[self.kclear_mode]] = True               # キーパーのパスの場面では、エリアの中のボールを蹴り出す役がいる
            stuck &= ~kcw
            self.stuck_cnt[:] = (self.stuck_cnt + stuck.float()) * stuck.float()
            self.ball_reset_w |= self.stuck_cnt > 1.0 / self.dt
        ids = self.ball_reset_w.nonzero().flatten()
        self.ball_reset_buf[:] = self.ball_reset_w[self.wid]
        if len(ids) == 0:
            return
        taken = torch.stack([self.qpos[ids.unsqueeze(-1), self.tq_a[r] + torch.arange(2, device=self.device)] for r in range(self.R)], 1)
        bxy = self._free_spot(taken, robot=self.R > 1)
        self.qpos[ids, self.bq:self.bq + 2] = bxy
        self.qvel[ids, self.bv:self.bv + 6] = 0.0
        self.stuck_cnt[ids] = 0.0
        self.last_ball_vel_w[ids] = 0.0
        self._refresh()
        agents = self.ball_reset_buf.nonzero().flatten()
        self.ka_cnt[agents] = 0
        self.ka_since[agents] = 1e6
        self.tt_cnt[agents] = 0
        self.last_ball_pos[agents] = self.ball_t[agents]
        if self.soft_on:                                # ボールが置き直されたら、点も選び直す
            self.soft_new[agents] |= self.soft_mode[agents]

    def _set_yaw(self, ids, yaw):
        """ロボット ids の向きを yaw（部屋の座標）にする。傾きはそのまま、胴の速さも同じだけ回す。"""
        dev = self.device
        w2 = self.wid[ids].unsqueeze(-1)
        qi = self.tq_a[ids].unsqueeze(-1) + 3 + torch.arange(4, device=dev)
        q = self.qpos[w2, qi]
        dy = yaw - quat_yaw(q)
        self.qpos[w2, qi] = quat_mul(torch.stack([torch.cos(dy / 2), 0 * dy, 0 * dy, torch.sin(dy / 2)], -1), q)
        vi = self.tv_a[ids].unsqueeze(-1) + torch.arange(2, device=dev)
        v = self.qvel[w2, vi]
        c, sn = torch.cos(dy), torch.sin(dy)
        self.qvel[w2, vi] = torch.stack([c * v[:, 0] - sn * v[:, 1], sn * v[:, 0] + c * v[:, 1]], -1)

    def _p1_scenes(self, ids):
        """p1f（1 体）：場面の置き直しで、wrong_side_prob の割合はボールの向こう側（狙う向きから ±wrong_side_ang rad・0.6〜1.5 m）にボールの方を向いて立ち、
        回り込んでから蹴る（試合で、ボールの横・前から寄って狙いと違う向きへ蹴った。キーパーは自分のゴールの方へ蹴った）。roll_prob の割合は、3〜6 m 先から
        ボールが自分のそば（横 ±0.5 m）へ roll_speed m/s で転がってくる（パスを受けて、そのまま狙いへ蹴る）。"""
        dev, e = self.device, self.cfg["env"]
        n = len(ids)
        r = torch.rand(n, device=dev)
        ws, rl = e.get("wrong_side_prob", 0.0), e.get("roll_prob", 0.0)
        lim = torch.tensor([scene.FIELD_X - 0.5, scene.FIELD_Y - 0.5], device=dev)
        rq = lambda a: self.tq_a[a].unsqueeze(-1) + torch.arange(2, device=dev)
        wsel = ids[r < ws]
        if len(wsel) > 0:
            k = len(wsel)
            b = self.qpos[wsel, self.bq:self.bq + 2]
            s = self.team[wsel]
            g = torch.stack([self.goal_x * s, 0 * s], -1) - b          # ボールから攻めるゴールへ（点の場面も、点はボールの前 ±1.2 rad）
            a = torch.atan2(g[:, 1], g[:, 0]) + torch.empty(k, device=dev).uniform_(-1.0, 1.0) * e.get("wrong_side_ang", 1.6)
            d = torch.empty(k, device=dev).uniform_(0.6, 1.5)
            xy = torch.maximum(torch.minimum(b + d.unsqueeze(-1) * torch.stack([torch.cos(a), torch.sin(a)], -1), lim), -lim)
            self.qpos[self.wid[wsel].unsqueeze(-1), rq(wsel)] = xy
            to = b - xy
            self._set_yaw(wsel, torch.atan2(to[:, 1], to[:, 0]) + torch.empty(k, device=dev).uniform_(-0.6, 0.6))
        kp = e.get("save_prob", 0.0)
        self.save_mode[ids] = False
        self.goto_mode[ids] = False
        self.keeper_mode[ids] = False
        self.kpos_cnt[ids] = 0.0
        self.sec_cnt[ids] = 0.0
        self.kpos_fired[ids] = False
        self.kpos_hold[ids] = False
        self.clear_mode[ids] = False
        self.dive_mode[ids] = False
        self.dive_t[ids] = 0.0
        ksel = ids[(r >= ws + rl) & (r < ws + rl + kp)]
        if len(ksel) > 0:
            self._save_scene(ksel, lim)
        gp = e.get("p1_goto_prob", 0.0)
        gsel = ids[(r >= ws + rl + kp) & (r < ws + rl + kp + gp)]
        if len(gsel) > 0:
            self._p1_goto_scene(gsel, lim)
        rsel = ids[(r >= ws) & (r < ws + rl)]
        if len(rsel) > 0:
            k = len(rsel)
            xy = self.qpos[self.wid[rsel].unsqueeze(-1), rq(rsel)]
            a = torch.rand(k, device=dev) * (2 * np.pi)
            d = torch.empty(k, device=dev).uniform_(3.0, 6.0)
            b = torch.maximum(torch.minimum(xy + d.unsqueeze(-1) * torch.stack([torch.cos(a), torch.sin(a)], -1), lim), -lim)
            to = xy - b
            u = to / to.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            tgt = xy + torch.empty(k, 1, device=dev).uniform_(-0.5, 0.5) * torch.stack([-u[:, 1], u[:, 0]], -1)
            v = tgt - b
            v = v / v.norm(dim=-1, keepdim=True).clamp(min=1e-6) * torch.empty(k, 1, device=dev).uniform_(*e.get("roll_speed", [2.5, 3.5]))
            w = self.wid[rsel]
            self.qpos[w, self.bq:self.bq + 2] = b
            self.qvel[w, self.bv:self.bv + 6] = 0.0
            self.qvel[w, self.bv:self.bv + 2] = v
            self.last_ball_vel_w[w] = v                                 # 始めの速さ（蹴ったと数えないように）
            self._set_yaw(rsel, torch.atan2(-to[:, 1], -to[:, 0]) + torch.empty(k, device=dev).uniform_(-0.6, 0.6))
        cp = e.get("p1_clear_prob", 0.0)
        csel = ids[(r >= ws + rl + kp + gp) & (r < ws + rl + kp + gp + cp)]
        if len(csel) > 0 and self.soft_on:
            self._p1_clear_scene(csel, lim)
        dvp = e.get("dive_prob", 0.0)
        dsel = ids[(r >= ws + rl + kp + gp + cp) & (r < ws + rl + kp + gp + cp + dvp)]
        if len(dsel) > 0:
            self._dive_scene(dsel)

    def _dive_scene(self, ids):
        """k2：セーブだけ（試合の作業 12/19：keeper3 は横へ体を投げ出して倒れながら止める。キーパーだけの試しで keeper3 は 10/40、
        k1 系は 21/40 入れられた）。試合で「シュートが来た」の合図（線に着く 0.7 秒前、12/19 昼から 1.0 秒前）が出た所から始める。キーパーは位置取りの点
        （ゴールの真ん中からシュートを撃った所への線の上 0.8 m）±0.2 m に止まって立ち、撃った所の方（±0.3 rad）を向く。シュートは
        ゴールの真ん中から dive_dist m（3〜7）・±0.9 rad の所から、7 割はゴールの端（真ん中から ±dive_wide_y m）、3 割はどこでもへ
        save_speed m/s（4〜5）。ボールは、線に着くまで dive_lead 秒（0.7〜1.1）の所に置く（撃った所より遠ければ撃った所）。倒れてよく、止めた・入れられた・dive_time 秒で終わる。"""
        dev, e = self.device, self.cfg["env"]
        k = len(ids)
        U = lambda lo, hi: torch.empty(k, device=dev).uniform_(lo, hi)
        s = self.team[ids]
        sx = torch.stack([s, torch.ones_like(s)], -1)
        w = self.wid[ids]
        a = U(-0.9, 0.9)
        d = U(*e.get("dive_dist", [3.0, 7.0]))
        o = torch.stack([-self.goal_x + d * torch.cos(a), (d * torch.sin(a)).clamp(-scene.FIELD_Y + 0.5, scene.FIELD_Y - 0.5)], -1)
        gy = scene.GOAL_Y - 0.15
        wide = torch.rand(k, device=dev) < e.get("dive_wide_prob", 0.7)
        sg = torch.where(torch.rand(k, device=dev) < 0.5, -1.0, 1.0)
        ty = torch.where(wide, sg * U(*e.get("dive_wide_y", [0.6, 1.2])), U(-gy, gy)).clamp(-gy, gy)
        t = torch.stack([torch.full_like(ty, -self.goal_x), ty], -1)
        u = (t - o) / (t - o).norm(dim=-1, keepdim=True).clamp(min=1e-6)
        v = U(*e.get("save_speed", [4.0, 5.0]))
        lead = U(*e.get("dive_lead", [0.6, 0.9]))
        b = t - u * torch.minimum(v * lead, (t - o).norm(dim=-1)).unsqueeze(-1)   # 撃った所より後ろには置かない（近くからのシュートは蹴った時が始まり）
        pt = self._kpos_pt(o) + U(-0.2, 0.2).unsqueeze(-1) * torch.stack([torch.zeros_like(a), torch.ones_like(a)], -1)
        w2 = w.unsqueeze(-1)
        self.qpos[w2, self.qblk_a[ids]] = self.q_stand[self.qblk_a[ids]]   # 止まって立った姿勢から（前の場面で倒れたままの姿勢を持ち越さない）
        self.qvel[w2, self.vblk_a[ids]] = 0.0
        self.qpos[w.unsqueeze(-1), self.tq_a[ids].unsqueeze(-1) + torch.arange(2, device=dev)] = pt * sx
        to = o - pt
        self._set_yaw(ids, torch.atan2(to[:, 1], to[:, 0]) + U(-0.3, 0.3) + (s < 0).float() * np.pi)
        self.qpos[w, self.bq:self.bq + 2] = b * sx
        self.qvel[w, self.bv:self.bv + 6] = 0.0
        self.qvel[w, self.bv:self.bv + 2] = u * v.unsqueeze(-1) * sx
        self.last_ball_vel_w[w] = u * v.unsqueeze(-1) * sx
        self.soft_mode[ids] = False
        self.soft_new[ids] = False
        self.kick_v[ids] = self._shot_v(k)
        self.dive_mode[ids] = True
        self.dive_t[ids] = 0.0
        self.dive_hit[ids] = False
        self.dive_n[ids] = 0.0
        self.sec_cnt[ids] = 0.0
        self.sec_shot[ids] = False
        self.save_mode[ids] = True
        self.save_start[ids] = True
        self.save_dmin[ids] = 1e3

    def _p1_clear_scene(self, ids, lim):
        """キーパーの蹴り出し（試合の作業 12/19：試合のキーパーが味方へ蹴った 483 回のうち、狙いから 20° 以内は 31 %、キッカーは 59 %）。
        ボールは自分のゴールの線の前 clear_ball_x m（0.5〜2）・横 ±2 m に止まっている。ロボットはボールから 0.4〜1.5 m の、向きを問わない所（横・前・
        ゴールの側から寄る）にボールの方を向いて立つ。点はボールから前 ±clear_ang rad（60°）・clear_dist m（3〜7）、蹴る強さは clear_speed m/s（2.5〜4）。"""
        dev, e = self.device, self.cfg["env"]
        k = len(ids)
        U = lambda lo, hi: torch.empty(k, device=dev).uniform_(lo, hi)
        s = self.team[ids]
        sx = torch.stack([s, torch.ones_like(s)], -1)
        w = self.wid[ids]
        b = torch.stack([-self.goal_x + U(*e.get("clear_ball_x", [0.5, 2.0])), U(-2.0, 2.0)], -1)
        a = torch.rand(k, device=dev) * (2 * np.pi)
        xy = b + U(0.4, 1.5).unsqueeze(-1) * torch.stack([torch.cos(a), torch.sin(a)], -1)
        xy = torch.stack([xy[:, 0].clamp(-self.goal_x + 0.2, lim[0]), xy[:, 1].clamp(-lim[1], lim[1])], -1)
        self.qpos[w, self.bq:self.bq + 2] = b * sx
        self.qvel[w, self.bv:self.bv + 6] = 0.0
        self.last_ball_vel_w[w] = 0.0
        self.qpos[w.unsqueeze(-1), self.tq_a[ids].unsqueeze(-1) + torch.arange(2, device=dev)] = xy * sx
        to = b - xy
        self._set_yaw(ids, torch.atan2(to[:, 1], to[:, 0]) + U(-0.6, 0.6) + (s < 0).float() * np.pi)
        ang = U(-1.0, 1.0) * e.get("clear_ang", np.pi / 3)
        pt = b + U(*e.get("clear_dist", [3.0, 7.0])).unsqueeze(-1) * torch.stack([torch.cos(ang), torch.sin(ang)], -1)
        self.soft_pt[ids] = torch.maximum(torch.minimum(pt, lim), -lim)
        self.soft_mode[ids] = True
        self.soft_new[ids] = False
        self.clear_mode[ids] = True
        self.kick_v[ids] = U(*e.get("clear_speed", [2.5, 4.0]))

    def _p1_goto_pt(self, ids, xy, lim):
        """p1g：行く点を、今いる所 xy から p1_goto_dist m（1〜4）の向きを問わない所（前・横・後ろ）に選ぶ（チームの座標で返す）。"""
        dev = self.device
        k = len(ids)
        a = torch.rand(k, device=dev) * (2 * np.pi)
        d = torch.empty(k, device=dev).uniform_(*self.cfg["env"].get("p1_goto_dist", [1.0, 4.0]))
        pt = torch.maximum(torch.minimum(xy + d.unsqueeze(-1) * torch.stack([torch.cos(a), torch.sin(a)], -1), lim), -lim)
        return pt * self.team[ids].unsqueeze(-1)

    def _p1_goto_scene(self, ids, lim):
        """p1g（1 体）：行って待つ。点へ歩いて止まり、ボールの方を向いて立つ。観測の「狙う点」を行く点にし、蹴る強さを 0 にして伝える（S1 の行って待つと同じ形）。
        ボールは止まったまま、自分と点を結ぶ線から 1.2 m より離れた所（自分から 2〜5 m）に置く。試合の作業 12/18：S1（s3e）は歩くようになった分だけ
        自分だけで倒れた（試合で 66 → 258）。p1 系の歩きは安定しているので、p1 の重みから「点へ歩いて止まる」を学ぶ。"""
        dev = self.device
        k = len(ids)
        w = self.wid[ids]
        xy = self.qpos[w.unsqueeze(-1), self.tq_a[ids].unsqueeze(-1) + torch.arange(2, device=dev)]
        pt = self._p1_goto_pt(ids, xy, lim)
        pw = pt * self.team[ids].unsqueeze(-1)
        u = pw - xy
        L = u.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        b = self.qpos[w, self.bq:self.bq + 2].clone()
        ok = torch.zeros(k, dtype=torch.bool, device=dev)
        for _ in range(8):
            a = torch.rand(k, device=dev) * (2 * np.pi)
            c = torch.maximum(torch.minimum(xy + torch.empty(k, 1, device=dev).uniform_(2.0, 5.0) * torch.stack([torch.cos(a), torch.sin(a)], -1), lim), -lim)
            t = (((c - xy) * u).sum(-1, keepdim=True) / L.square()).clamp(0.0, 1.0)
            good = ~ok & ((c - xy - t * u).norm(dim=-1) > 1.2)
            b[good] = c[good]
            ok |= good
        self.qpos[w, self.bq:self.bq + 2] = b
        self.qvel[w, self.bv:self.bv + 6] = 0.0
        self.last_ball_vel_w[w] = 0.0
        self.goto_mode[ids] = True
        self.goto_cnt[ids] = 0.0
        self.goto_pt[ids] = pt

    def _save_scene(self, ids, lim):
        """k1（1 体）：自分のゴール（-x）の前 0.4〜1.2 m に前を向いて立ち、save_dist m（1.5〜6）先から 4〜5 m/s（save_speed）のシュートがゴールの中へ来る。
        7 割は自分の横 ±0.8 m へ（横へ動いて体で止められる所）、3 割はゴールのどこでも。試合のキーパーは keeper3（Brax、8 m/s のシュートで学んだ）の
        ままで、ユーザー 12/18 12:51「⑧すべてのキーパーが、ボールに対する反応が遅くて得点される」。
        keeper_pos_prob の割合は、シュートの前に位置取りから始める（_kpos_scene）。"""
        dev, e = self.device, self.cfg["env"]
        k = len(ids)
        pos = torch.rand(k, device=dev) < e.get("keeper_pos_prob", 0.0)
        if pos.any():
            self._kpos_scene(ids[pos], lim)
        ids = ids[~pos]
        k = len(ids)
        if k == 0:
            return
        s = self.team[ids]
        rx = -self.goal_x + torch.empty(k, device=dev).uniform_(0.4, 1.2)
        ry = torch.empty(k, device=dev).uniform_(-1.0, 1.0)
        w = self.wid[ids]
        self.qpos[w.unsqueeze(-1), self.tq_a[ids].unsqueeze(-1) + torch.arange(2, device=dev)] = torch.stack([rx * s, ry], -1)
        self._set_yaw(ids, torch.where(s > 0, 0.0, np.pi) + torch.empty(k, device=dev).uniform_(-0.5, 0.5))
        a = torch.empty(k, device=dev).uniform_(-0.9, 0.9)
        d = torch.empty(k, device=dev).uniform_(*e.get("save_dist", [3.0, 6.0]))
        b = torch.stack([-self.goal_x + d * torch.cos(a), (d * torch.sin(a)).clamp(-lim[1], lim[1])], -1)
        self._fire_shot(ids, b, ry)

    def _fire_shot(self, ids, b, ry):
        """k1：ボールを b（チームの座標）に置き、自分のゴールの中へ save_speed m/s で撃つ（相手のシュートの代わり）。7 割は ry（キーパーの横の位置）±0.8 m へ。"""
        dev, e = self.device, self.cfg["env"]
        k = len(ids)
        s = self.team[ids]
        w = self.wid[ids]
        gy = scene.GOAL_Y - 0.15
        near = torch.rand(k, device=dev) < 0.7
        ty = torch.where(near, ry + torch.empty(k, device=dev).uniform_(-0.8, 0.8), torch.empty(k, device=dev).uniform_(-gy, gy)).clamp(-gy, gy)
        wide = torch.rand(k, device=dev) < e.get("save_wide_prob", 0.0)   # k1e：ゴールの端（真ん中から ±0.9〜1.2 m）を狙う。試合で入った点は、横へ 0.6〜1.0 m 動かないと届かない所が多い
        wy = torch.empty(k, device=dev).uniform_(*e.get("save_wide_y", [0.9, 1.2])) * torch.where(torch.rand(k, device=dev) < 0.5, -1.0, 1.0)
        ty = torch.where(wide, wy.clamp(-gy, gy), ty)
        v = torch.stack([-self.goal_x - b[:, 0], ty - b[:, 1]], -1)
        v = v / v.norm(dim=-1, keepdim=True).clamp(min=1e-6) * torch.empty(k, 1, device=dev).uniform_(*e.get("save_speed", [4.0, 5.0]))
        sx = torch.stack([s, torch.ones_like(s)], -1)
        self.qpos[w, self.bq:self.bq + 2] = b * sx
        self.qvel[w, self.bv:self.bv + 6] = 0.0
        self.qvel[w, self.bv:self.bv + 2] = v * sx
        self.last_ball_vel_w[w] = v * sx
        self.save_mode[ids] = True
        self.save_start[ids] = True
        self.save_dmin[ids] = 1e3
        self.sec_shot[ids] = False

    def _kpos_pt(self, b):
        """k1：キーパーの位置取りの点。自分のゴールの真ん中からボールへ向かう線の上、keeper_pos_dist m（0.8）。横はゴールの幅の中（チームの座標）。"""
        g = torch.tensor([-self.goal_x, 0.0], device=self.device)
        u = b - g
        u = u / u.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        pt = g + u * self.cfg["env"].get("keeper_pos_dist", 0.8)
        gy = scene.GOAL_Y - 0.2
        return torch.stack([pt[:, 0].clamp(min=-self.goal_x + 0.3), pt[:, 1].clamp(-gy, gy)], -1)

    def _block_pt(self, b, v):
        """k1d：ボールが自分のゴールへ向かって来る（x の速さ -kpos_block_v m/s より速く、ゴールの線で横 ±(GOAL_Y + 0.2) m）時、
        ボールの通り道とゴールの線の kpos_block_x m（0.5）前の線が交わる所（横はゴールの幅の中）。試合の keeper1 の block と同じ点。"""
        e = self.cfg["env"]
        xl = -self.goal_x + e.get("kpos_block_x", 0.5)
        vx = v[:, 0].clamp(max=-1e-3)
        th = (v[:, 0] < -e.get("kpos_block_v", 1.0)) & ((b[:, 1] + v[:, 1] * (-self.goal_x - b[:, 0]) / vx).abs() < scene.GOAL_Y + 0.2)
        y = b[:, 1] + v[:, 1] * ((xl - b[:, 0]) / vx).clamp(min=0.0)
        gy = scene.GOAL_Y - 0.2
        return torch.stack([torch.full_like(y, xl), y.clamp(-gy, gy)], -1), th

    def _kpos_scene(self, ids, lim):
        """k1：シュートの前の位置取り。ボールはゴールの線から 1.5〜6 m 前で、ゆっくり（0〜0.8 m/s）転がる（相手が持っている代わり）。キーパーは行って待つと同じ形
        （狙う点＝位置取りの点、蹴る強さ 0）で、点はボールに合わせて毎歩動く。keeper_pos_wait 秒（1〜4）たつと、その時のボールの所からシュートが来て、
        keeper_switch 秒（0.1〜0.3、試合でシュートに気づくまで）後に、ふつうの形（蹴る強さ・狙う所は相手のゴール）に戻る。
        k1b：keeper_ret_prob の割合は持ち場から 2〜5 m（前・横）の所から、向きはどれでも、keeper_ret_wait 秒（3〜6）で戻る。kpos_far_prob の割合は
        ボールが遠い（ゴールの線から 6 m〜相手のゴールの 1 m 手前）。遠いまま待つ時間が来たら、撃たずにふつうの形へ。試合の作業 12/18：
        試合のキーパーはシュートの前、ボールに合わせて左右へ位置を取り直している（keeper1）。ゴールエリアが 1 m になり、1.5〜3 m の近くからも撃たれる。"""
        dev, e = self.device, self.cfg["env"]
        k = len(ids)
        s = self.team[ids]
        w = self.wid[ids]
        sx = torch.stack([s, torch.ones_like(s)], -1)
        far = torch.rand(k, device=dev) < e.get("kpos_far_prob", 0.0)          # k1b：ボールが遠い（真ん中・相手の陣地）。点から動かずに待つ
        ret = torch.rand(k, device=dev) < e.get("keeper_ret_prob", 0.0)          # k1b：持ち場から 2〜5 m 離れた所（前・横）から戻る（試合では蹴り出した後）
        bx = torch.where(far, torch.empty(k, device=dev).uniform_(6.0, 2 * self.goal_x - 1.0), torch.empty(k, device=dev).uniform_(*e.get("kpos_dist", [1.5, 6.0])))
        b = torch.stack([(-self.goal_x + bx).clamp(max=lim[0]), torch.empty(k, device=dev).uniform_(-2.5, 2.5).clamp(-lim[1], lim[1])], -1)
        a = torch.rand(k, device=dev) * (2 * np.pi)
        v = torch.empty(k, 1, device=dev).uniform_(0.0, 0.8) * torch.stack([torch.cos(a), torch.sin(a)], -1)
        v[far] *= 1.5
        self.qpos[w, self.bq:self.bq + 2] = b * sx
        self.qvel[w, self.bv:self.bv + 6] = 0.0
        self.qvel[w, self.bv:self.bv + 2] = v * sx
        self.last_ball_vel_w[w] = v * sx
        pt = self._kpos_pt(b)
        a = torch.where(ret, torch.empty(k, device=dev).uniform_(-0.5 * np.pi, 0.5 * np.pi), torch.rand(k, device=dev) * (2 * np.pi))
        r = torch.where(ret, torch.empty(k, device=dev).uniform_(*e.get("keeper_ret_dist", [2.0, 5.0])), torch.empty(k, device=dev).uniform_(0.2, 1.2))
        xy = pt + r.unsqueeze(-1) * torch.stack([torch.cos(a), torch.sin(a)], -1)
        xy = torch.stack([xy[:, 0].clamp(-self.goal_x + 0.3, lim[0]), xy[:, 1].clamp(-lim[1], lim[1])], -1)
        self.qpos[w.unsqueeze(-1), self.tq_a[ids].unsqueeze(-1) + torch.arange(2, device=dev)] = xy * sx
        to = b - xy
        yaw = torch.atan2(to[:, 1], to[:, 0]) + torch.empty(k, device=dev).uniform_(-0.6, 0.6)
        yaw = torch.where(ret, torch.rand(k, device=dev) * (2 * np.pi), yaw)   # 戻る時の向きはどれでも（蹴り出した向きのまま）
        self._set_yaw(ids, yaw + (s < 0).float() * np.pi)
        self.goto_mode[ids] = True
        self.keeper_mode[ids] = True
        self.goto_cnt[ids] = 0.0
        self.goto_pt[ids] = pt
        wt = torch.empty(k, device=dev).uniform_(*e.get("keeper_pos_wait", [1.0, 4.0]))
        wt = torch.where(ret, torch.empty(k, device=dev).uniform_(*e.get("keeper_ret_wait", [3.0, 6.0])), wt)
        wt = torch.where(far, torch.maximum(wt, torch.empty(k, device=dev).uniform_(*e.get("kpos_far_wait", [2.0, 6.0]))), wt)
        self.kpos_cnt[ids] = wt / self.dt
        self.kpos_fired[ids] = False
        self.kpos_hold[ids] = False

    def _save_track(self):
        """k1：セーブの場面の終わりを決める。ボールが自分のゴールへ向かう（x の速さ -0.5 m/s より速く、ゴールの線で横 ±(GOAL_Y + 0.2) m）間は続く。
        向かわなくなった時、撃ってから一度でもボールが胴の 1 m 以内に来ていたら止めた（save_blk）。ゴールに入ったら入れられた（save_miss）。"""
        self.save_start[:] = self.kpos_new              # 始まった印は、場面を置き直した歩の後の 1 歩だけ（soft_diag が数える）。位置取りの後のシュートは撃った歩
        b, v = self.ball_t, self.ball_vel_t
        t = (-self.goal_x - b[:, 0]) / v[:, 0].clamp(max=-1e-3)
        threat = (v[:, 0] < -0.5) & ((b[:, 1] + v[:, 1] * t).abs() < scene.GOAL_Y + 0.2)
        self.save_dmin = torch.minimum(self.save_dmin, (b - self.base_t).norm(dim=-1))
        near = self.save_dmin < 1.0                     # 撃ってから一度でも胴の 1 m 以内に来た（当たって遅くなり、離れた所で止まったのも止めたと数える）
        self.save_miss = self.save_mode & self.ball_out_buf
        self.save_blk = self.save_mode & ~threat & near & ~self.save_miss
        self.save_blk &= ~self.kpos_new                 # 撃った歩は、ボールの速さがまだ前の歩のまま
        self.save_mode &= (threat | self.kpos_new) & ~self.save_miss
        self.save_threat = threat
        sp = self.cfg["env"].get("save_second_prob", 0.0)
        if sp > 0:                                      # k1c：止めた時、save_second_prob の割合で save_second_wait 秒（0.3〜1）後に 2 発目（次の歩から数える）
            two = self.save_blk & (torch.rand(self.num_envs, device=self.device) < sp)
            self.sec_cnt[two] = torch.empty(int(two.sum()), device=self.device).uniform_(*self.cfg["env"].get("save_second_wait", [0.3, 1.0])) / self.dt

    def _goto_legs(self):
        """p2x：行って待つの始まり（点が新しくなった歩）に始めの所を覚える（goto_line）。goto_drift_prob の割合で、点を goto_drift_speed m/s で
        動かし続ける（試合で受ける所をボールに合わせて動かしても、止まらずについて行く。ユーザー「ボールから離れて立っているだけの時間をなくす」）。
        板・キーパーエリアに当たったら向きを変える。"""
        e, dev, N = self.cfg["env"], self.device, self.num_envs
        g = self.goto_mode & ~self.keeper_mode
        new = g & (~self.goto_prev_mode | (self.goto_pt - self.goto_prev).norm(dim=-1).gt(0.3))
        self.goto_p0 = torch.where(new.unsqueeze(-1), self.base_t, self.goto_p0)
        # p2x：行って待つは goto_max_s 秒で終わり、ボールを蹴る形に戻る。p2w は点から 0.3〜1.0 m に立ち続けて（2 秒止まると戻る所の外）、ボールの方を向く
        # ほうび（goto_look 300）を取り続けた（terms.csv：81〜120 回 0.19 → 最後の 40 回 0.89 / 歩、goto_spin・goto_fall も 2 倍）。試合では誰も行かない時間が増えた
        self.goto_t = torch.where(new | ~g, 0.0, self.goto_t + 1)
        gm = e.get("goto_max_s")
        if gm is not None:
            self.goto_mode &= ~(g & (self.goto_t > gm / self.dt))
            g = self.goto_mode & ~self.keeper_mode
        gd = e.get("goto_drift_prob", 0.0)
        self.goto_vd = torch.where((new | ~g).unsqueeze(-1), 0.0, self.goto_vd)
        if gd > 0:
            k = new & (torch.rand(N, device=dev) < gd)
            sp = torch.empty(N, device=dev).uniform_(*e.get("goto_drift_speed", [0.2, 0.6]))
            a = torch.rand(N, device=dev) * (2 * np.pi)
            self.goto_vd = torch.where(k.unsqueeze(-1), sp.unsqueeze(-1) * torch.stack([torch.cos(a), torch.sin(a)], -1), self.goto_vd)
            mv = g & (self.goto_vd.norm(dim=-1) > 0)
            if mv.any():
                pt = self.goto_pt + self.goto_vd * self.dt
                lim = torch.tensor([scene.FIELD_X - SPAWN_MARGIN, scene.FIELD_Y - SPAWN_MARGIN], device=dev)
                out = (pt.abs() > lim)
                bad = out.any(-1) | self._in_area(pt, 0.5)
                self.goto_vd = torch.where((mv & bad).unsqueeze(-1), -self.goto_vd, self.goto_vd)
                self.goto_pt = torch.where((mv & ~bad).unsqueeze(-1), pt, self.goto_pt)
        self.goto_prev, self.goto_prev_mode = self.goto_pt.clone(), self.goto_mode.clone()

    def _kick_track(self):
        """p1f：蹴ってから 0.25 秒後のボールの速さを見る。弱く触れただけ（kick_weak_v m/s より遅い、試合では狙って蹴ったうちの 1〜2 割）と、
        言われた強さ（蹴った時の kick_v から 0.25 秒で遅くなる分を引く）に合ったか（±1 m/s で 1 → 0、狙いから 45° より外は 0）。"""
        rc = self.cfg["rewards"]
        v = self.ball_vel_t
        sp = v.norm(dim=-1)
        fire = self.ka_cnt == 1
        cos = (v * self.ka_u).sum(-1) / sp.clamp(min=1e-6)
        want = self.ka_v - self.cfg["env"].get("soft_decel", 0.643) * 0.25
        self.ka_weak = fire & (sp < rc.get("kick_weak_v", 1.5))
        # p3f：中の点へのパスは、kick_match_pt_w m/s（既定 1.0）で 1 → 0（passaim_p2zb_100：言われた強さ 2.5〜3.5 m/s のどれでも 0.25 秒後の速さの中央値 2.9〜3.1 m/s）
        wd = torch.where(self.pt_mode, rc.get("kick_match_pt_w", 1.0), 1.0)
        self.ka_match = fire.float() * (1.0 - (sp - want).abs() / wd).clip(min=0.0) * (cos > 0.7071).float()
        # p3g：中の点へのパスが、言われた強さより kick_fast_free m/s（0.3）を超えて速いほど罰（2 m/s まで）。試合の作業 12/20：p3d〜p3f の試合のきれいなパス
        # （止まったボール・相手が 1.5 m より遠い）の 0.25 秒後の速さの中央値 3.8 m/s（言われた強さは約 3.1）、20° 以内に飛んでも届いたのは 0.47（強すぎて受け手が取れない）
        self.ka_fast = fire.float() * self.pt_mode.float() * (cos > 0.7071).float() * (sp - want - rc.get("kick_fast_free", 0.3)).clip(0.0, 2.0)
        # ks1：シュートの強さ（kick_slow_min_v m/s = 4 以上）と言われた蹴りが、言われた強さより kick_slow_free m/s（0.3）を超えて遅い分（3 m/s まで、狙いから kick_slow_deg°（45）以内）。
        # 試合の作業 12/21：5 m/s と言っても 0.25 秒後の速さの中央値は、蹴り出し 3.2〜3.3・助走なし 3.3〜3.6・試合のシュート 3.4〜3.8 m/s（基準 1.3 は助走なしで 5 m/s 以上）
        c_sl = np.cos(np.deg2rad(rc.get("kick_slow_deg", 45.0)))
        self.ka_slow = (fire.float() * (self.ka_v >= rc.get("kick_slow_min_v", 4.0)).float() * (cos > c_sl).float()
                        * (want - rc.get("kick_slow_free", 0.3) - sp).clip(0.0, 3.0))
        # ks3：罰の ks1 は 50 回で、試合のシュートが 1 試合 16.5 → 6.4 回に減った（蹴らなければ罰がない。試合の作業 12/21）。ほうびで引っぱる：
        # シュートの強さと言われ、狙いから kick_strong_deg°（30）以内に蹴った時、0.25 秒後の速さが言われた強さ − 0.16 の kick_strong_lo（0.7）倍で 0 → kick_strong_hi（0.9）倍で 1
        c_st = np.cos(np.deg2rad(rc.get("kick_strong_deg", 30.0)))
        lo, hi = rc.get("kick_strong_lo", 0.7), rc.get("kick_strong_hi", 0.9)
        self.ka_strong = (fire.float() * (self.ka_v >= rc.get("kick_slow_min_v", 4.0)).float() * (cos > c_st).float()
                          * ((sp / want.clamp(min=0.1) - lo) / (hi - lo)).clip(0.0, 1.0))
        # p2x：0.25 秒後のボールの向きが狙いから 60° より外なら速さ、90° より外ならもう 1 回分（試合の作業 12/19：v25 のシュートの 25 % が攻める向きから 60° より外。
        # ユーザー「相手のゴールへ蹴る。横に蹴らない」）。前の自分の蹴りから kick_again_s 秒以内に、狙いから 45° 以内へ蹴り直した（ユーザー「後ろから蹴り続ける」）
        self.ka_fire, self.ka_cos, self.ka_sp = fire, cos, sp
        self.ka_off = fire.float() * (sp > 1.0).float() * ((cos < 0.5).float() + (cos < 0.0).float()) * sp
        self.ka_again = fire & (cos > 0.7071) & (sp > rc.get("kick_weak_v", 1.5)) & (self.ka_since < rc.get("kick_again_s", 4.0) / self.dt)
        self.ka_since = torch.where(fire, 0.0, self.ka_since + 1)
        self.ka_cnt = (self.ka_cnt - 1).clip(min=0)
        start = self._kicked() & ~self.goto_mode & (self.ka_cnt == 0)
        self.ka_start = start                           # p2：蹴り始めた歩（duel_win）
        g = self.aim_t - self.ball_t
        self.ka_cnt[start] = round(0.25 / self.dt)
        self.ka_v[start] = self.kick_v[start]
        # kc1：蹴り出しの場面の 1 体。蹴り始めから 3 秒倒れずに立っていた（0.25 秒後に強かった時だけ）・3 秒以内に倒れた。倒れた歩は _reset_idx の前なので fall_buf で見る
        live = self.ks_t >= 0
        # kc2：蹴り出しの 0.25 秒後（1 m/s より速い）、狙いから clear_dir_deg°（30）以内なら 0° で 1 → 0。自分のゴールの線の方へ 1 m/s より速く飛んだ分（2 m/s まで）
        cf = live & fire & (sp > 1.0)
        c_cd = np.cos(np.deg2rad(rc.get("clear_dir_deg", 30.0)))
        self.kc_dir = cf.float() * ((cos - c_cd) / (1.0 - c_cd)).clip(min=0.0)
        self.kc_back = cf.float() * (-v[:, 0] - 1.0).clip(0.0, 2.0)
        self.ks_strong |= live & fire & (sp > self.cfg["env"].get("clear_strong_v", 3.5))
        self.ks_t = torch.where(live, self.ks_t + self.dt, self.ks_t)
        ks = start & self.kcl_on
        self.ks_t[ks] = 0.0
        self.ks_strong[ks] = False
        live = self.ks_t >= 0
        self.ks_bad = live & self.fall_buf
        self.ks_ok = live & ~self.fall_buf & (self.ks_t >= 3.0) & self.ks_strong
        self.ks_t = torch.where(self.ks_bad | (self.ks_t >= 3.0), -1.0, self.ks_t)
        self.ka_u[start] = (g / g.norm(dim=-1, keepdim=True).clamp(min=1e-6))[start]

    def _touch_track(self):
        """p3a：ボールが touch_moving_v m/s（1.0）より速く動いている時に足が触れたら、0.25 秒後のボールを見る。
        狙いから 45° 以内へ 1 m/s より速い・または 1 m/s より遅く止めた（止めてから蹴ればよい）ならよい（止めたは半分）。
        狙いから 60° より外へ 1 m/s より速いなら速さ（90° より外は 2 倍）を罰に。
        試合の作業 12/20（m0_v26b_krec、p2y 100）：触れて 0.25 秒後に狙いから 60° より外へ行った割合は、じゃまのない止まったボールで 0.06、
        1 m/s より速く動いているボールで 0.60。_kicked は速くなった時だけ数えるので、動いているボールの向きを変えただけの触れは罰がなかった。"""
        rc = self.cfg["rewards"]
        v = self.ball_vel_t
        sp = v.norm(dim=-1)
        fire = self.tt_cnt == 1
        cos = (v * self.tt_u).sum(-1) / sp.clamp(min=1e-6)
        self.tt_fire, self.tt_cos, self.tt_sp = fire, cos, sp
        self.tt_good = fire.float() * (((cos > 0.7071) & (sp > 1.0)).float() + rc.get("touch_good_stop", 0.5) * (sp < 1.0).float())
        # p3b：touch_bad_vmax（m/s）より速く来たボールは罰さない（止めようとして当たっただけの時も罰になる。試合の作業 12/20）
        self.tt_bad = (fire.float() * (sp > 1.0).float() * ((cos < 0.5).float() + (cos < 0.0).float()) * sp
                       * (self.tt_vin < rc.get("touch_bad_vmax", 99.0)).float())
        # p3b：自分の方へ touch_stop_vin m/s（1.5）より速く来たボールに触れて、0.25 秒後に 1 m/s より遅い（止めた。向きは問わない）
        self.tt_stop = (fire & self.tt_in & (self.tt_vin > rc.get("touch_stop_vin", 1.5)) & (sp < 1.0)).float()
        self.tt_cnt = (self.tt_cnt - 1).clip(min=0)
        e2b = (self.feet_edge_pos[..., 0:2] - self.ball_pos[:, None, None, 0:2]).norm(dim=-1).min(-1).values.min(-1).values
        vb = self.last_ball_vel_w[self.wid]
        moving = vb.norm(dim=-1) > rc.get("touch_moving_v", 1.0)
        near = e2b < rc.get("touch_dist", 0.2)
        if rc.get("touch_body_dist", 0.0) > 0:          # p3b：胴でも止められる（胴の中心からボールまで、横の距離）
            near |= (self.ball_pos[:, :2] - self.base_pos[:, :2]).norm(dim=-1) < rc["touch_body_dist"]
        start = near & moving & ~self.goto_mode & (self.tt_cnt == 0)
        g = self.aim_t - self.ball_t
        self.tt_cnt[start] = round(0.25 / self.dt)
        self.tt_u[start] = (g / g.norm(dim=-1, keepdim=True).clamp(min=1e-6))[start]
        self.tt_vin[start] = vb.norm(dim=-1)[start]
        inc = ((self.base_pos[:, :2] - self.ball_pos[:, :2]) * vb).sum(-1) > 0     # 1 歩前の速さが自分の方を向いていた（自分の蹴りの後は離れていく）
        self.tt_in[start] = (inc & (self.ka_cnt == 0))[start]

    def _shot_v(self, n):
        """シュートの強さ（m/s）：shot_speed があればその幅から選ぶ（p1e・s3a：ユーザー 12/17「シュートが 4〜5 m/s」）。なければ 8（今までと同じ）。"""
        if "shot_speed" not in self.cfg["env"]:
            return torch.full((n,), 8.0, device=self.device)
        return torch.empty(n, device=self.device).uniform_(*self.cfg["env"]["shot_speed"])

    def _soft_pick(self, ids):
        """p1c：ボールから soft_dist m・前から ±soft_ang rad の点と、蹴る強さ（soft_speed m/s）を選ぶ。点が 2 m より近くなったら後ろ向きに選ぶ。"""
        dev, e = self.device, self.cfg["env"]
        n = len(ids)
        d = torch.empty(n, device=dev).uniform_(*e.get("soft_dist", [3.0, 8.0]))
        a = torch.empty(n, device=dev).uniform_(-1.0, 1.0) * e.get("soft_ang", 1.2)
        b = self.ball_t[ids]
        lim = torch.tensor([self.goal_x - 0.5, scene.FIELD_Y - 0.5], device=dev)
        pt = torch.maximum(torch.minimum(b + d.unsqueeze(-1) * torch.stack([torch.cos(a), torch.sin(a)], -1), lim), -lim)
        back = (pt - b).norm(dim=-1) < 2.0
        pt2 = torch.maximum(torch.minimum(b + d.unsqueeze(-1) * torch.stack([-torch.cos(a), torch.sin(a)], -1), lim), -lim)
        self.soft_pt[ids] = torch.where(back.unsqueeze(-1), pt2, pt)
        lo, hi = e.get("soft_speed", [3.0, 8.0])
        if "soft_v_end" in e:                    # p1d：点に soft_v_end m/s で着く強さ（ボールは soft_decel m/s² で遅くなる）。試合のパスと同じ決め方
            ve = torch.empty(n, device=dev).uniform_(*e["soft_v_end"])
            dd = (self.soft_pt[ids] - b).norm(dim=-1)
            self.kick_v[ids] = (ve.square() + 2 * e.get("soft_decel", 0.643) * dd).sqrt().clamp(lo, hi)
        else:
            self.kick_v[ids] = torch.empty(n, device=dev).uniform_(lo, hi)
        self.soft_new[ids] = False
        self.clear_mode[ids] = False

    def _in_goal(self, xy):
        """チームの座標の xy が、攻めるゴール（+x）の中か。"""
        return (xy[:, 0] > self.goal_x) & (xy[:, 1].abs() < scene.GOAL_Y)

    def _in_goal_w(self, xy):
        return (xy[:, 0].abs() > self.goal_x) & (xy[:, 1].abs() < scene.GOAL_Y)

    def _check_termination(self):
        r = self.cfg["rewards"]
        self.fall_buf[:] = self.root_vel.square().sum(-1) > r["terminate_vel"]
        self.fall_buf |= self.base_pos[:, 2] < r["terminate_height"]
        self.extras["fall"] = self.fall_buf.float()
        goal = self._in_goal_w(self.ball_pos_w).float()
        self.goal_cnt[:] = (self.goal_cnt + goal) * goal
        scored = (self.goal_cnt >= 50)[self.wid]
        mine = self._in_goal(self.ball_t)                       # 攻めるゴールに入った
        own = (self.ball_t[:, 0] < -self.goal_x) & (self.ball_t[:, 1].abs() < scene.GOAL_Y)
        if self.R == 1:                                         # 1 体の時は清華大学と同じ：自分のゴールに入ったらすぐ終わる
            self.ball_out_buf[:] = own
            world_end = (self.goal_cnt >= 50) | own
        else:
            self.ball_out_buf[:] = scored & own
            world_end = self.goal_cnt >= 50
        self.extras["success"] = (scored & mine).float()
        world_end |= self.world_length_buf > np.ceil(r["episode_length_s"] / self.dt)
        if "scene_end_s" in self.cfg["env"]:                    # p1f：scene_end_s 秒ごとに場面を置き直す（回り込み・転がってくる場面を増やす。time_out と同じ扱い）。p2：取り合いの場面を増やす
            world_end |= self.world_length_buf > np.ceil(self.cfg["env"]["scene_end_s"] / self.dt)
        self.world_reset_buf[:] = world_end
        self.time_out_buf[:] = world_end[self.wid] & ~self.ball_out_buf
        self.dive_blk[:] = False
        self.dive_miss[:] = False
        self.dive_down[:] = False
        self.dive_clr[:] = 0.0
        if self.R == 1 and self.dive_mode.any():                # k2：セーブだけの場面は倒れてよい。止めた・入れられた・dive_time 秒で終わる（続きの値は足さない）
            dv = self.dive_mode
            self.fall_buf &= ~dv
            self.dive_t[dv] += 1
            b, v = self.ball_t, self.ball_vel_t
            tl = (-self.goal_x - b[:, 0]) / v[:, 0].clamp(max=-1e-3)
            threat = (v[:, 0] < -0.5) & ((b[:, 1] + v[:, 1] * tl).abs() < scene.GOAL_Y + 0.2)
            sp = v.norm(dim=-1)
            stop = b + v * (sp / (2 * scene.ROLL_DECEL)).unsqueeze(-1)   # 止まる所（一定の減速）。ゆっくりでもゴールへ転がり込むなら入れられた
            rolls_in = (stop[:, 0] < -self.goal_x) & (stop[:, 1].abs() < scene.GOAL_Y)
            near = torch.minimum(self.save_dmin, (b - self.base_t).norm(dim=-1)) < 1.0
            ended = dv & ~threat & (self.dive_t > 2) & ~own
            tmo = dv & (self.dive_t > self.cfg["env"].get("dive_time", 1.5) / self.dt)
            if self.cfg["env"].get("dive_after", False):        # k2b（試合の作業 12/19：k2 は試合でセーブの後 3 秒以内に入れられたのが 4 割、keeper3 は 26 %）。
                # 止めても場面を終えず dive_time 秒まで続ける。後からゴールへ入れば入れられた。倒れた姿勢の歩（dive_down）と、
                # 終わりにボールがゴールの真ん中から遠いほど（dive_clr：1 m で 0・4 m 以上で 1）を、ほうびと罰に使う
                first = ended & ~rolls_in & near & ~self.dive_hit
                self.dive_blk[:] = first
                self.dive_hit |= first
                p2 = self.cfg["env"].get("dive2_prob", 0.0)    # 止めた後の 2 発目（k1c の sec_cnt と同じ仕組み）：dive2_delay 秒（0.5〜1.5）後に、こぼれたボールの所から
                if p2 > 0 and first.any():                      # もう一度ゴールへ撃つ（試合では、倒れている間にこぼれ球を蹴られる）
                    f2 = (first & (self.dive_n == 0) & (torch.rand_like(self.dive_t) < p2)).nonzero().flatten()
                    self.sec_cnt[f2] = torch.empty(len(f2), device=self.device).uniform_(*self.cfg["env"].get("dive2_delay", [0.5, 1.5])) / self.dt
                    self.dive_n[f2] = 1
                self.dive_miss[:] = dv & (own | (ended & rolls_in & ~self.dive_hit))
                wide = ended & ~near & ~self.dive_hit & ~rolls_in   # 触れずに外れた・止まった
                self.dive_down[:] = dv & (self.base_pos[:, 2] < r["terminate_height"])
                gc = torch.stack([torch.full_like(b[:, 0], -self.goal_x), torch.zeros_like(b[:, 0])], -1)
                self.dive_clr[:] = (tmo & self.dive_hit & ~self.dive_miss).float() * (((b - gc).norm(dim=-1) - 1.0) / 3.0).clamp(0.0, 1.0)
                dend = (self.dive_miss | wide | tmo)[self.wid]
            else:
                self.dive_blk[:] = ended & ~rolls_in & near
                self.dive_miss[:] = dv & (own | (ended & rolls_in))
                dend = (self.dive_blk | self.dive_miss | ended | tmo)[self.wid]
            world_end |= dend
            self.world_reset_buf[:] = world_end
            self.time_out_buf[:] &= ~dend
        if self.R == 1:                                         # 1 体の時は清華大学と同じ：倒れたらボールも置き直す
            world_end |= self.fall_buf
            self.world_reset_buf[:] = world_end
            self.time_out_buf[:] &= ~self.fall_buf
        # 倒れてもその場で起き上がって続く（試合と同じ）ので、学習の上では区切りにしない（continued。ts_train.py が dones から外し、
        # 起き上がった後の値へつなぐ）。区切りにすると、1 歩のほうびの合計が負の時に、倒れて終わるほうが得になる（s1g：1 体・1 分あたり 15.85 回倒れた）。
        # s1i では time_out と同じ扱い（倒れた時の自分の値を足す）にしたが、倒れた所の値が自分を指して崩れた
        cont = self.R > 1 and self.cfg["rewards"].get("fall_continue", False)
        self.extras["continued"] = self.fall_buf & ~world_end[self.wid] if cont else torch.zeros_like(self.fall_buf)
        self.reset_buf[:] = self.fall_buf | world_end[self.wid]

    def _compute_reward(self):
        self.rew_buf[:] = 0.0
        if "kick_weak" in self.reward_names or "kick_match" in self.reward_names:
            self._kick_track()
        if self.R > 1 and self.cfg["env"].get("wall_prob", 0.0) + self.cfg["env"].get("passby_prob", 0.0) > 0:
            self._scene_track()
        if self.R > 1 and self.cfg["env"].get("pass2_prob", 0.0) > 0:
            self._pass2_track()
        if any(k in self.reward_names for k in ("touch_good", "touch_bad", "touch_stop")) or self.cfg["env"].get("touch_track", False):
            self._touch_track()
        if self.cfg["env"].get("save_prob", 0.0) > 0 or self.cfg["env"].get("dive_prob", 0.0) > 0:
            self._save_track()
        for name, fn in zip(self.reward_names, self.reward_functions):
            rew = fn() * self.reward_scales[name]
            self.rew_buf[:, 0 if name in self.cfg["rewards"]["rew_group_item"] else 1] += rew
            self.extras["rew_terms"][name] = rew

    def _compute_observations(self):
        cfg, N, dev = self.cfg, self.num_envs, self.device
        nz = cfg["noise"]
        yaw_n = apply_randomization(self.base_yaw_t, nz.get("base_yaw"))
        left, up, fwd = self._ball_in_camera()
        fov = cfg["asset"]["camera_fov"]
        cond = ((fwd > 0) & (torch.atan2(left, fwd).abs() < 0.5 * fov[0] / 180 * np.pi)
                & (torch.atan2(up, fwd).abs() < 0.5 * fov[1] / 180 * np.pi)).float()
        dist = self.relative_ball_pos.norm(dim=-1)
        in_view = (cond * (torch.rand(N, device=dev) < 2.475 - 0.225 * dist.clip(min=7)).float()
                   + (1 - cond) * (self.relative_ball_pos[:, 0] > -2).float() * (torch.rand(N, device=dev) < 0.01).float())
        self.ball_obs_buffer = torch.roll(self.ball_obs_buffer, 1, dims=1)
        mask = self.episode_length_buf % 2 == 0
        noisy = self.relative_ball_pos + (0.149 + 0.124 * dist).unsqueeze(-1) * torch.randn_like(self.relative_ball_pos)
        mp = cfg["env"].get("mate_ball_prob", 0.0)
        if self.R > 1 and mp > 0:                       # 自分の視野の外でも、味方が見ていれば、その位置を「見えた」として渡す（試合の頭脳は味方どうしで伝え合う）
            mates = self.others_a[:, :self.n_mates]     # ユーザー 12/16「ボールがどこにあるのかわからなくてぐるぐるまわっている」
            mall = cfg["env"].get("mate_ball_all", False)   # 試すため：味方が見ていなくても、視野の外なら必ず渡す（真後ろ・速いボールも）
            msee = ((cond[mates] > 0).any(-1) | mall) & (cond == 0) & (torch.rand(N, device=dev) < mp)
            md = dist[mates].min(-1).values
            noisy = torch.where(msee.unsqueeze(-1), self.relative_ball_pos + (0.25 + 0.124 * md).unsqueeze(-1) * torch.randn_like(noisy), noisy)
            in_view = torch.where(msee, torch.ones_like(in_view), in_view)
        if cfg["noise"].get("exact_ball"):              # 調べるためだけ：雑音なし・視野の中だけ見える
            noisy, in_view = self.relative_ball_pos, cond
        new = torch.cat([in_view.unsqueeze(-1) * noisy, in_view.unsqueeze(-1)], -1)
        self.ball_obs_buffer[:, 0] = torch.where(mask.unsqueeze(-1), new, self.ball_obs_buffer[:, 1])
        ar = torch.arange(N, device=dev)
        norm = cfg["normalization"]
        parts = [apply_randomization(self.projected_gravity, nz.get("gravity")) * norm["gravity"],
                 apply_randomization(self.base_ang_vel, nz.get("ang_vel")) * norm["ang_vel"],
                 self.ball_obs_buffer[ar, self.ball_delay_steps],
                 apply_randomization(self.relative_goal_pos, nz.get("goal_pos")),
                 torch.cos(yaw_n).unsqueeze(-1), torch.sin(yaw_n).unsqueeze(-1),
                 apply_randomization(self.dof_pos - self.default_dof_pos, nz.get("dof_pos")) * norm["dof_pos"],
                 apply_randomization(self.dof_vel, nz.get("dof_vel")) * norm["dof_vel"],
                 self.actions]
        if self.R > 1:                                  # ほかのロボット：視野（横）の中・8 m まで・9 割で見える。雑音は 0.1 + 0.05 × 距離 m
            rel = self.others_rel.clone()
            k = self.n_mates
            d_opp = rel[:, k:].norm(dim=-1)
            order = d_opp.argsort(-1)
            rel[:, k:] = rel[:, k:].gather(1, order.unsqueeze(-1).expand(-1, -1, 2))
            pw = self.base_pos[self.others_a]
            pw = torch.cat([pw[:, :k], pw[:, k:].gather(1, order.unsqueeze(-1).expand(-1, -1, 3))], 1)
            v = rot_inv(self.head_quat.unsqueeze(1).expand(-1, self.R - 1, -1), pw - self.camera_pos.unsqueeze(1))
            d = rel.norm(dim=-1)
            half = torch.where(self.opp_narrow, 0.5 * self.cfg["env"].get("opp_narrow_deg", 90.0), 0.5 * fov[0]) / 180 * np.pi
            seen = ((v[..., 0] > 0) & (torch.atan2(v[..., 1], v[..., 0]).abs() < half.unsqueeze(-1)) & (d < 8.0)
                    & (torch.rand_like(d) < 0.9)).float()
            if self.opp_obs:
                seen[:, k:] *= (~self.opp_hide).float().unsqueeze(-1)
            noisy = rel + (0.1 + 0.05 * d).unsqueeze(-1) * torch.randn_like(rel)
            new = torch.cat([seen.unsqueeze(-1) * noisy, seen.unsqueeze(-1)], -1).reshape(N, -1)
            self.others_obs_buffer = torch.roll(self.others_obs_buffer, 1, dims=1)
            self.others_obs_buffer[:, 0] = torch.where(mask.unsqueeze(-1), new, self.others_obs_buffer[:, 1])
            if self.opp_obs:                            # p2：蹴る強さ、近い相手 opp_obs 体
                if self.kv_obs:
                    parts.append((self.kick_v / 8.0 * ~self.goto_mode).unsqueeze(-1))
                parts.append(self.others_obs_buffer[ar, self.ball_delay_steps][:, 3 * k:3 * (k + self.opp_obs)])
            else:
                parts.append(self.others_obs_buffer[ar, self.ball_delay_steps])
                parts += [(self.kick_v / 8.0 * ~self.goto_mode).unsqueeze(-1), self.goto_mode.float().unsqueeze(-1), self._own_xy()]
            self.others_rel_sorted = rel
        if self.kv_obs and not self.opp_obs:            # p1g：行って待つの間は 0（蹴らない）
            parts.append((self.kick_v / 8.0 * ~self.goto_mode).unsqueeze(-1))
        self.obs_buf = torch.cat(parts, -1)
        priv_tail = (self.base_mass_scaled, self.base_lin_vel * norm["lin_vel"], self.base_pos[:, 2:3],
                     self.ball_friction_force_w[self.wid])
        crit = [self.projected_gravity * norm["gravity"], self.base_ang_vel * norm["ang_vel"], self.relative_ball_pos,
                in_view.unsqueeze(-1), self.relative_goal_pos, torch.cos(self.base_yaw_t).unsqueeze(-1), torch.sin(self.base_yaw_t).unsqueeze(-1),
                (self.dof_pos - self.default_dof_pos) * norm["dof_pos"], self.dof_vel * norm["dof_vel"], self.actions,
                *priv_tail, self.ball_vel_t]
        if self.opp_obs:
            k = self.n_mates
            if self.kv_obs:
                crit.append((self.kick_v / 8.0 * ~self.goto_mode).unsqueeze(-1))
            crit.append(self.others_rel_sorted[:, k:k + self.opp_obs].reshape(N, -1))
        elif self.R > 1:
            crit += [self.others_rel_sorted.reshape(N, -1), (self.kick_v / 8.0 * ~self.goto_mode).unsqueeze(-1), self.goto_mode.float().unsqueeze(-1),
                     self._own_xy()]
        if self.kv_obs and not self.opp_obs:
            crit.append((self.kick_v / 8.0 * ~self.goto_mode).unsqueeze(-1))
        self.critic_obs_buf = torch.cat(crit, -1)
        self.privileged_obs_buf = torch.cat((*priv_tail, self.relative_ball_pos, self.ball_vel_t), -1)
        self.amp_obs_buf = self._compute_amp_obs()
        self.extras["critic_obs"] = self.critic_obs_buf
        self.extras["privileged_obs"] = self.privileged_obs_buf
        self.extras["amp_obs"] = self.amp_obs_buf

    def _own_xy(self):
        """自分の位置（チームの座標、x は 7 m・y は 4.5 m で割る）。試合の頭脳も自分の位置はシミュレーターから取る（tsinghua.py）。
        行く点・パスの時は観測の「狙う所」がゴールでなくなり、キーパーエリアの場所が分からないので足した（s1e まで）。"""
        return self.base_t / torch.tensor([scene.FIELD_X, scene.FIELD_Y], device=self.device)

    def _compute_amp_obs(self):
        return torch.cat((self.projected_gravity, self.base_lin_vel, self.base_ang_vel, self.dof_pos[:, 2:],
                          self.dof_vel[:, 2:] * self.cfg["normalization"]["dof_vel"],
                          rot_inv(self.base_quat, self.feet_pos[:, 0] - self.base_pos),
                          rot_inv(self.base_quat, self.feet_pos[:, 1] - self.base_pos)), -1)

    # ------------ ほうび（upstream/code/envs/t1.py と同じ。ボールとゴールはチームの座標） ------------
    def _reward_survival(self):
        return torch.ones(self.num_envs, device=self.device)

    def _reward_termination(self):
        return self.fall_buf.float()

    def _reward_pos_still(self):
        ar = torch.arange(self.num_envs, device=self.device)
        self.base_pos_buffer[ar, self.buffer_idx, 0:2] = self.base_pos[:, 0:2]
        self.base_pos_buffer[ar, self.buffer_idx, 2] = self.base_yaw
        self.buffer_count[:] = torch.clip(self.buffer_count + 1, max=self.base_pos_buffer.shape[1])
        self.buffer_idx[:] = (self.buffer_idx + 1) % self.base_pos_buffer.shape[1]
        ref = self.base_pos_buffer[ar, self.buffer_idx]
        pos_dist = (self.base_pos_buffer[:, :, 0:2] - ref[:, None, 0:2]).norm(dim=-1)
        yd = self.base_pos_buffer[:, :, 2] - ref[:, None, 2]
        yaw_dist = torch.atan2(torch.sin(yd), torch.cos(yd)).abs()
        r = self.cfg["rewards"]
        return ((self.buffer_count == self.base_pos_buffer.shape[1]) & torch.all(pos_dist < r["penalize_pos"], -1) & ~self.goto_mode
                & (torch.all(yaw_dist < r["penalize_yaw"], -1) | torch.all(pos_dist < 0.3, -1))
                & (self.relative_ball_pos.norm(dim=-1) > r["penalize_pos_distance"])).float()

    def _reward_wall_out(self):
        """p2w：板のそばのボールを、板から 1 m より中へ出した（最後に触れた 1 体、1 回）。"""
        return self.wall_ev.float() / self.dt

    def _reward_wall_band(self):
        """p2w：胴が板から wall_band m（0.4）より近い（ボールと板の間に入ろうとしない）。"""
        return (self._board_d(self.base_pos[:, :2]) < self.cfg["rewards"].get("wall_band", 0.4)).float()

    def _reward_wall_fall(self):
        """p2w：胴が板から 0.7 m より近い所で倒れた（termination に足す罰。板に体が当たって倒れた）。"""
        return (self.fall_buf & (self._board_d(self.base_pos[:, :2]) < self.cfg["rewards"].get("wall_fall_dist", 0.7))).float()

    def _reward_passby_touch(self):
        """p2w：すぐ近くを通るボールに、通り過ぎる前に足が触れた（1 回）。"""
        return self.pby_ev.float() / self.dt

    def _reward_passby_miss(self):
        """p2w：すぐ近くを通るボールに触れず、2 m より遠くへ行った（1 回、罰に使う）。"""
        return self.pby_miss.float() / self.dt

    def _reward_goal(self):
        return self._in_goal(self.ball_t).float() * ~self.soft_mode * ~self.pt_mode

    def _chaser(self):
        """味方のうちボールに一番近い（0.3 m の余裕つき）か。1 体・味方なしなら全員。"""
        if self.n_mates == 0:
            return torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        d_self = (self.ball_pos[:, :2] - self.base_pos[:, :2]).norm(dim=-1)
        d_mate = (self.ball_pos[:, None, :2] - self.base_pos[self.others_a[:, :self.n_mates], :2]).norm(dim=-1).min(-1).values
        return d_self <= d_mate + 0.3

    def _reward_ball_distance(self):
        r = (self.ball_pos[:, :2] - self.last_base_pos).norm(dim=-1) - (self.ball_pos[:, :2] - self.base_pos[:, :2]).norm(dim=-1)
        r = r * (~self.goto_mode).float()
        if self.n_mates == 0:
            return r
        far = (self.ball_pos[:, :2] - self.base_pos[:, :2]).norm(dim=-1) > self.cfg["rewards"].get("support_distance", 3.0)
        deep = self._in_area(self.ball_pos[:, :2], -0.3) & ~self.kclear_mode   # ボールがキーパーエリアの奥（縁から 0.3 m より中）なら、寄るほうびはなし（A5）。キーパーのパスの役は除く
        return r * ((self._chaser() | far) & ~deep).float()  # ボールから遠い味方は、近づくまでは寄るほうびをもらう

    def _reward_goal_distance(self):
        g = self.aim_t
        last = (1.0 - self._in_goal(self.last_ball_pos).float()) * (self.last_ball_pos - g).norm(dim=-1)
        now = (1.0 - self._in_goal(self.ball_t).float()) * (self.ball_t - g).norm(dim=-1)
        if self.R > 1:                                   # 自分がキーパーエリアの中にいる間は、ボールを運んでもほうびなし（A5。外から蹴って入れる）
            return (last - now) * (~self._in_area(self.base_pos[:, :2], 0.2) | self.kclear_mode).float()
        return last - now

    def _reward_kick_ball(self):
        e2b = (self.feet_edge_pos[:, :, 0:2, 0:2] - self.ball_pos[:, None, None, 0:2]).norm(dim=-1)
        vx = torch.cos(self.feet_yaw) * self.feet_vel[:, :, 0] + torch.sin(self.feet_yaw) * self.feet_vel[:, :, 1]
        return torch.sum(torch.all(e2b < 0.2, -1).float() * vx.clip(min=0.0), -1)

    def _reward_side_kick_ball(self):
        e2b = (self.feet_edge_pos[:, :, :, 0:2] - self.ball_pos[:, None, None, 0:2]).norm(dim=-1)
        vy = -torch.sin(self.feet_yaw) * self.feet_vel[:, :, 0] + torch.cos(self.feet_yaw) * self.feet_vel[:, :, 1]
        mk = self.cfg["rewards"]["max_kick_vel"]
        return (((e2b[:, 0, 1] < 0.3) & (e2b[:, 0, 3] < 0.3)).float() * (-vy[:, 0]).clip(0.0, mk)
                + ((e2b[:, 1, 0] < 0.3) & (e2b[:, 1, 2] < 0.3)).float() * vy[:, 1].clip(0.0, mk))

    def _reward_face_ball_pitch(self):
        left, up, fwd = self._ball_in_camera()
        fwd = torch.where(fwd.abs() < 1e-8, torch.sign(fwd) * 1e-8, fwd)
        return torch.atan2(up, fwd).square()

    def _reward_face_ball_yaw(self):
        left, up, fwd = self._ball_in_camera()
        fwd = torch.where(fwd.abs() < 1e-8, torch.sign(fwd) * 1e-8, fwd)
        r = torch.atan2(left, fwd).square()
        fd = self.cfg["rewards"].get("goto_face_dist", 0.0)
        if fd > 0:                                       # 行って待つで点から遠い間は、ボールの方を向かなくてよい（goto_face で点の方を向く）
            r = r * ~(self.goto_mode & ((self.goto_pt - self.base_t).norm(dim=-1) > fd))
        return r

    def _reward_collision(self):
        return self.pen_contacts

    def _reward_root_acc(self):
        return ((self.last_root_vel - self.root_vel) / self.dt).square().sum(-1)

    def _reward_action_rate(self):
        return (self.last_actions - self.actions).square()[:, 2:].sum(-1)

    def _reward_head_action_rate(self):
        return (self.last_actions - self.actions).square()[:, 0:2].sum(-1)

    def _reward_dof_pos_limits(self):
        lim, s = self.dof_pos_limits, self.cfg["rewards"]["soft_dof_pos_limit"]
        lower = lim[:, 0] + 0.5 * (1 - s) * (lim[:, 1] - lim[:, 0])
        upper = lim[:, 1] - 0.5 * (1 - s) * (lim[:, 1] - lim[:, 0])
        return ((lower - self.dof_pos).clip(min=0.0) + (self.dof_pos - upper).clip(min=0.0)).sum(-1)

    def _reward_feet_min_distance(self):
        d = torch.cdist(self.feet_edge_pos[:, 0, :, :2], self.feet_edge_pos[:, 1, :, :2]).reshape(self.num_envs, -1).min(-1).values
        return (d < self.cfg["rewards"]["feet_min_distance"]).float()

    # ------------ S1 で足したほうび（R が 2 以上の時に使う） ------------
    def _reward_bump(self):
        """ほかのロボットに触れた。"""
        return self.bump.float()

    def _reward_opp_near(self):
        """p2：いちばん近い相手の胴が opp_near_dist m（0.5）より近い（罰に使う）。"""
        if self.R == 1:
            return torch.zeros(self.num_envs, device=self.device)
        opp = self.base_pos[self.others_a[:, self.n_mates:], :2]
        d = (opp - self.base_pos[:, None, :2]).norm(dim=-1).min(-1).values
        return (d < self.cfg["rewards"].get("opp_near_dist", 0.5)).float()

    def _reward_duel_win(self):
        """p2：相手がボールの duel_opp_dist m（1.5）以内にいる時に、ほかのロボットに duel_clean_s 秒（0.5）触れずに、自分がボールを蹴り始めた（1 回）。
        蹴り始めは _kick_track（kick_weak か kick_match のほうびがある時）。"""
        rc = self.cfg["rewards"]
        self.bump_age = torch.where(self.bump, torch.zeros_like(self.bump_age), self.bump_age + 1)
        if self.R == 1:
            return torch.zeros(self.num_envs, device=self.device)
        opp = self.base_pos[self.others_a[:, self.n_mates:], :2]
        od = (opp - self.ball_pos[:, None, :2]).norm(dim=-1).min(-1).values
        clean = self.bump_age > rc.get("duel_clean_s", 0.5) / self.dt
        return (self.ka_start & clean & (od < rc.get("duel_opp_dist", 1.5))).float() / self.dt

    def _reward_keeper_area(self):
        """胴がキーパーエリアの中（0.2 m の余裕つき）。キッカーは入らない（README 1.1 の A5）。"""
        return self._in_area(self.base_pos[:, :2], 0.2).float() * (~self.keeper_mode & ~self.kclear_mode).float()

    def _reward_crowd(self):
        """味方のほうがボールに近いのに、自分もボールから support_near より近い（同じボールへ行かない）。"""
        if self.n_mates == 0:
            return torch.zeros(self.num_envs, device=self.device)
        near = (self.ball_pos[:, :2] - self.base_pos[:, :2]).norm(dim=-1) < self.cfg["rewards"].get("support_near", 1.5)
        return (near & ~self._chaser()).float()

    def _reward_kick_speed(self):
        """自分の足のそばでボールが速くなった時、狙う所へ向かう速さ（0〜kick_v m/s）。パスは kick_v より 0.5 m/s 以上速いと引く。
        kick_aim_strict：狙いと違う向きへの蹴りに罰。kick_dv：これより速くなったら蹴ったと数える（m/s、決まりは 1.0）。"""
        kicked = self._kicked()
        g = self.aim_t - self.ball_t
        u = g / g.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        v_to = (self.ball_vel_t * u).sum(-1)
        over = (self.ball_vel_t.norm(dim=-1) - self.kick_v - 0.5).clip(min=0.0) * self.cfg["rewards"].get("kick_over_coef", 1.0)   # p1d：強すぎる罰を重く
        if self.cfg["rewards"].get("kick_aim_strict", False):
            # 狙いから横へずれた速さを引く（45° より大きくずれると負）。試合では 1〜6 m/s の蹴りの 60〜69 % が狙いから 45° 以上ずれた（#7）
            side = (self.ball_vel_t - v_to.unsqueeze(-1) * u).norm(dim=-1)
            side = side * torch.where(self.pass_mode, self.cfg["rewards"].get("kick_aim_pass", 1.0), 1.0)   # S2：パスだけ横ずれの罰を強く
            return (kicked & ~self.goto_mode).float() * (torch.minimum(v_to, self.kick_v) - side - over)
        return (kicked & ~self.goto_mode).float() * (torch.minimum(v_to.clip(min=0.0), self.kick_v) - over)

    def _kicked(self):
        """自分の足のそば（足の端から 0.25 m）でボールが kick_dv（m/s）より速くなったか。"""
        e2b = (self.feet_edge_pos[..., 0:2] - self.ball_pos[:, None, None, 0:2]).norm(dim=-1).min(-1).values.min(-1).values
        dv = self.ball_vel_w.norm(dim=-1) - self.last_ball_vel_w.norm(dim=-1)
        return (e2b < 0.25) & (dv[self.wid] > self.cfg["rewards"].get("kick_dv", 1.0))

    def _kick_cos(self):
        """蹴った時のボールの向きと狙う所の向きの cos、ボールの速さ。"""
        g = self.aim_t - self.ball_t
        sp = self.ball_vel_t.norm(dim=-1)
        return (self.ball_vel_t * g).sum(-1) / (sp * g.norm(dim=-1)).clamp(min=1e-6), sp

    def _reward_kick_wild(self):
        """p1f：蹴った時、ボールの向きが狙いから 45° より外（1 m/s 以上）：ボールの速さ（罰に使う）。試合で、ゴールでも味方でもない向きへ蹴った（ユーザー 12/18 ④）。"""
        cos, sp = self._kick_cos()
        return (self._kicked() & ~self.goto_mode & (cos < 0.7071) & (sp > 1.0)).float() * sp

    def _reward_kick_own(self):
        """p1f：狙いから 45° より外へ蹴り、その向きが自分のゴール（-x）の真ん中から 45° 以内：ボールの速さ（罰に使う。kick_wild に足す）。
        試合で、キーパーがクリアを後ろ（自分のゴールの方）へ蹴った（ユーザー 12/18 ⑥）。"""
        cos, sp = self._kick_cos()
        o = torch.stack([-self.goal_x - self.ball_t[:, 0], -self.ball_t[:, 1]], -1)
        co = (self.ball_vel_t * o).sum(-1) / (sp * o.norm(dim=-1)).clamp(min=1e-6)
        return (self._kicked() & ~self.goto_mode & (cos < 0.7071) & (co > 0.7071) & (sp > 1.0)).float() * sp

    def _reward_kick_off(self):
        """p2x：蹴って 0.25 秒後、ボールの向きが狙いから 60° より外（1 m/s 以上）なら速さ、90° より外なら 2 倍（1 回の蹴りで 1 度、罰に使う）。"""
        return self.ka_off / self.dt

    def _reward_kick_again(self):
        """p2x：前の自分の蹴りから kick_again_s 秒（4）以内に、もう一度狙いから 45° 以内へ 1.5 m/s より速く蹴った（1 回）。"""
        return self.ka_again.float() / self.dt

    def _reward_kick_behind(self):
        """p2y：ボールが遅い（kick_behind_slow m/s、1.0）間、ボールの kick_behind_near〜kick_behind_far m（0.25〜1.2）にいる時、
        自分 → ボールの向きと、ボール → 狙う所の向きの cos（ボールの後ろ、狙いの反対側にいると +1、狙いの側にいると -1）。
        p2x は蹴った後の向きを罰して（kick_off）、狙いから 60° より外への蹴りが 0.26 → 0.34 に増えた。蹴る前の立ち位置を教える。"""
        rc = self.cfg["rewards"]
        d = self.ball_t - self.base_t
        dist = d.norm(dim=-1)
        g = self.aim_t - self.ball_t
        cos = (d * g).sum(-1) / (dist * g.norm(dim=-1)).clamp(min=1e-6)
        on = (~self.goto_mode & (self.ball_vel_t.norm(dim=-1) < rc.get("kick_behind_slow", 1.0))
              & (dist > rc.get("kick_behind_near", 0.25)) & (dist < rc.get("kick_behind_far", 1.2)))
        return on.float() * cos

    def _reward_touch_good(self):
        """p3a：動いているボールに触れて 0.25 秒後、狙いから 45° 以内へ 1 m/s より速い（1）・1 m/s より遅く止めた（0.5）（1 回の触れで 1 度）。"""
        return self.tt_good / self.dt

    def _reward_path_in(self):
        """p3c：ボールが path_in_v m/s（1.5）より速く自分の方へ来ていて、path_in_s 秒（1.5）以内にいちばん近くなる時、
        胴の中心とボールの通り道（まっすぐの線）の横の距離が 0 で 1、path_in_far m（1.0）で 0。
        p3b（止めたら +60）は、止められることがほとんどなく（1 対 1 のすぐ近くを通るボールで 0.04）、100 回で何も変わらなかった。
        まず道に入ることを、毎歩のほうびで教える。試合の作業 12/20：胴から 0.5〜0.8 m を通るボールの 0.83 に触れなかった。"""
        rc = self.cfg["rewards"]
        rel = self.base_pos[:, :2] - self.ball_pos[:, :2]
        v = self.ball_vel[:, :2]
        sp2 = (v * v).sum(-1).clamp(min=1e-6)
        tc = (rel * v).sum(-1) / sp2
        lat = (rel[:, 0] * v[:, 1] - rel[:, 1] * v[:, 0]).abs() / sp2.sqrt()
        on = (~self.goto_mode & (sp2.sqrt() > rc.get("path_in_v", 1.5)) & (tc > 0) & (tc < rc.get("path_in_s", 1.5))
              & (self.ka_cnt == 0) & (self.ka_since > 0.5 / self.dt))
        return on.float() * (1.0 - lat / rc.get("path_in_far", 1.0)).clip(min=0.0)

    def _reward_touch_stop(self):
        """p3b：自分の方へ 1.5 m/s より速く来たボールに触れて、0.25 秒後に 1 m/s より遅い（止めた、1 回）。
        試合の作業 12/20（m0_v26b_pb、p2y 100）：相手が蹴って自分の方へ来たボールの 0.64 に触れなかった。胴から 0.5〜0.8 m を通ると 0.83。"""
        return self.tt_stop / self.dt

    def _reward_touch_bad(self):
        """p3a：動いているボールに触れて 0.25 秒後、狙いから 60° より外へ 1 m/s より速い：速さ、90° より外なら 2 倍（1 回の触れで 1 度、罰に使う）。"""
        return self.tt_bad / self.dt

    def _reward_goto_line(self):
        """p2x：行って待つ（キーパーでない、点が動かない）時、始めの所から点へのまっすぐの線から goto_line_free m（0.3）より外れた分（2 m まで、罰に使う）。
        p2g は真後ろ 1〜2 m の点へ弧を描いて回り込み（線からのずれの最大の中央値 0.76 m、goto_p2_p2g_300_back）、試合でゴールエリアに入った。
        その場で向きを変えてまっすぐ歩くか、後ろ歩きで下がるかはどちらでもよい（ユーザー 12/16：振り向いて走り、着いてから前を向くのもよい）。"""
        u = self.goto_pt - self.goto_p0
        L = u.norm(dim=-1)
        q = self.base_t - self.goto_p0
        lat = (u[:, 0] * q[:, 1] - u[:, 1] * q[:, 0]).abs() / L.clamp(min=1e-3)
        on = (self.goto_mode & ~self.keeper_mode & (self.goto_vd.norm(dim=-1) == 0) & (L > 0.5)
              & ((self.goto_pt - self.base_t).norm(dim=-1) > 0.3))
        return (lat - self.cfg["rewards"].get("goto_line_free", 0.3)).clip(0.0, 2.0) * on.float()

    def _reward_kick_weak(self):
        """p1f：蹴ってから 0.25 秒後、ボールが kick_weak_v m/s（1.5）より遅かった（1 回の蹴りで 1 度）。"""
        return self.ka_weak.float() / self.dt

    def _reward_kick_dir(self):
        """p3f：蹴ってから 0.25 秒後（1 m/s より速い）、ボールの向きが狙いから kick_dir_deg°（30）以内なら、ずれが 0° で 1 → kick_dir_deg° で 0（1 回の蹴りで 1 度）。
        kick_match は 45° 以内なら向きを問わないので、その中で狙いへ寄せる。"""
        c0 = np.cos(np.deg2rad(self.cfg["rewards"].get("kick_dir_deg", 30.0)))
        return self.ka_fire.float() * (self.ka_sp > 1.0).float() * ((self.ka_cos - c0) / (1.0 - c0)).clip(min=0.0) / self.dt

    def _reward_kick_fast(self):
        """p3g：中の点へのパスで、蹴ってから 0.25 秒後のボールが言われた強さより kick_fast_free m/s（0.3）を超えて速い分（m/s、2 まで。狙いから 45° 以内。1 回の蹴りで 1 度）。"""
        return self.ka_fast / self.dt

    def _reward_kick_slow(self):
        """ks1：シュートの強さ（4 m/s 以上）と言われて、蹴ってから 0.25 秒後のボールが言われた強さ − 0.16 − kick_slow_free m/s より遅い分（m/s、3 まで。狙いから 45° 以内。1 回の蹴りで 1 度）。"""
        return self.ka_slow / self.dt

    def _reward_kick_strong(self):
        """ks3：シュートの強さ（4 m/s 以上）と言われ、狙いから 30° 以内に蹴った時、0.25 秒後の速さが言われた強さ − 0.16 の 0.7 倍で 0 → 0.9 倍で 1（1 回の蹴りで 1 度）。"""
        return self.ka_strong / self.dt

    def _reward_kick_stand(self):
        """kc1：蹴り出しの場面で、蹴り始めてから 3 秒倒れずに立っていた（0.25 秒後に clear_strong_v m/s より速く蹴った時だけ、1 回の蹴りで 1 度）。"""
        return self.ks_ok.float() / self.dt

    def _reward_clear_dir(self):
        """kc2：蹴り出しの場面で、0.25 秒後のボールの向きが狙いから clear_dir_deg°（30）以内なら、0° で 1 → clear_dir_deg° で 0（1 回の蹴りで 1 度）。"""
        return self.kc_dir / self.dt

    def _reward_clear_back(self):
        """kc2：蹴り出しの場面で、0.25 秒後のボールが自分のゴールの線の方へ 1 m/s より速く飛んだ分（m/s、2 まで。1 回の蹴りで 1 度。罰に使う）。"""
        return self.kc_back / self.dt

    def _reward_kick_fall(self):
        """kc1：蹴り出しの場面で、蹴り始めてから 3 秒以内に倒れた（1 回の蹴りで 1 度）。"""
        return self.ks_bad.float() / self.dt

    def _reward_pass2_reach(self):
        """p4a：2 対 2 のパスで、蹴った後に受け手が初めに触れた（出し手と受け手の両方、1 回のパスで 1 度）。"""
        return self.p2_ev.float() / self.dt

    def _reward_kick_match(self):
        """p1f：蹴ってから 0.25 秒後、ボールの速さが言われた強さに近く（±1 m/s で 1 → 0）、狙いから 45° 以内（1 回の蹴りで 1 度）。
        p1e は 4〜5 m/s と言われて、シュートの中央値 3.11 m/s（soft_p1e_500_e_shot2）。"""
        return self.ka_match / self.dt

    def _reward_dive_block(self):
        """k2：セーブだけの場面で止めた（1 回）。"""
        return self.dive_blk.float() / self.dt

    def _reward_dive_down(self):
        """k2b：セーブだけの場面で、倒れた姿勢（胴の高さが terminate_height より低い）の歩（罰に使う。倒れずに止められる時は倒れない）。"""
        return self.dive_down.float()

    def _reward_dive_clear(self):
        """k2b：止めた場面の終わりに、ボールがゴールの真ん中から遠いほど大きい（1 m で 0・4 m 以上で 1、1 回）。こぼれ球をゴールの前に残さない。"""
        return self.dive_clr / self.dt

    def _reward_dive_miss(self):
        """k2：セーブだけの場面で入れられた（ゆっくりゴールへ転がり込むのも含む。1 回。罰に使う）。"""
        return self.dive_miss.float() / self.dt

    def _reward_save_block(self):
        """k1：セーブの場面で、ゴールへ向かうボールを止めた・はじいた（1 回）。"""
        return self.save_blk.float() / self.dt

    def _reward_save_miss(self):
        """k1：セーブの場面で、ゴールに入れられた（1 回。罰に使う）。"""
        return self.save_miss.float() / self.dt

    def _reward_save_track(self):
        """k1：セーブの場面で、ボールが自分の胴の x を通る時の横の位置と、自分の横の位置が近い（exp(-ずれ/0.3)）。"""
        b, v = self.ball_t, self.ball_vel_t
        t = (self.base_t[:, 0] - b[:, 0]) / v[:, 0].clamp(max=-1e-3)
        dy = (b[:, 1] + v[:, 1] * t.clip(min=0.0) - self.base_t[:, 1]).abs()
        return torch.exp(-dy / 0.3) * self.save_mode.float()

    def _reward_pass_reach(self):
        """S2：パスで蹴ったボールが、3 秒以内に受け手の味方の胴から pass_reach_dist（決まりは 0.6 m）以内に来た（1 回のパスで 1 度）。
        蹴った時に受け手が 1.5 m より近いパスは数えない。"""
        arm = self._kicked() & self.pass_mode & ~self.goto_mode & (self.pass_aim < 0)
        mate = self.others_a[:, 0]
        arm &= (self.ball_pos[:, :2] - self.base_pos[mate, :2]).norm(dim=-1) > 1.5
        self.pass_aim = torch.where(arm, mate, self.pass_aim)
        self.pass_left = torch.where(arm, torch.full_like(self.pass_left, 3.0 / self.dt), self.pass_left - 1)
        on = self.pass_aim >= 0
        d = (self.ball_pos[:, :2] - self.base_pos[self.pass_aim.clamp(min=0), :2]).norm(dim=-1)
        hit = on & (d < self.cfg["rewards"].get("pass_reach_dist", 0.6))
        self.pass_aim[hit | (self.pass_left <= 0)] = -1
        return hit.float() / self.dt

    def _reward_soft_reach(self):
        """p1c：ボールが点の soft_reach_dist m（決まりは 1.0）以内に来た。来たら次の歩で次の点と強さを選ぶ。"""
        hit = self.soft_mode & ~self.soft_new & ((self.ball_t - self.soft_pt).norm(dim=-1) < self.cfg["env"].get("soft_reach_dist", 1.0))
        # p1d：着いた時の速さが soft_reach_v m/s より遅い時だけ（p1c は強く蹴って点のそばを通り過ぎても数え、すぐ次の点になるので行き過ぎの罰もなかった）
        hit &= self.ball_vel_t.norm(dim=-1) < self.cfg["env"].get("soft_reach_v", 1e9)
        self.soft_new |= hit
        return hit.float() / self.dt

    def _reward_pass_dir(self):
        """S2：パスを蹴った時、ボールの向きが狙い（味方）から pass_dir_deg（決まりは 30°）以内なら、近いほど大きいほうび（0〜1）。
        ずれても罰はなし（s2a は横ずれの罰を 3 倍にして、パスの蹴りのほうびが負になり、向きは良くならなかった）。"""
        g = self.aim_t - self.ball_t
        cos = (self.ball_vel_t * g).sum(-1) / (self.ball_vel_t.norm(dim=-1) * g.norm(dim=-1)).clamp(min=1e-6)
        c0 = float(np.cos(np.radians(self.cfg["rewards"].get("pass_dir_deg", 30.0))))
        return (self._kicked() & self.pass_mode & ~self.goto_mode).float() * ((cos - c0) / (1.0 - c0)).clip(0.0, 1.0)

    def _reward_contest_hold(self):
        """相手がボールのそば（contest_opp m 以内）にいるのに、自分がボールのそば（contest_near m 以内）で蹴らずにいる（ボールが contest_slow m/s より遅い）。
        取り合いでもつれるより、ボールに近づいてすぐ蹴るように（ユーザー 12/15「選手同士で喧嘩するよりも、ボールにより近づいて蹴るように」）。"""
        if self.R == 1:
            return torch.zeros(self.num_envs, device=self.device)
        rc = self.cfg["rewards"]
        near = (self.ball_pos[:, :2] - self.base_pos[:, :2]).norm(dim=-1) < rc.get("contest_near", 0.5)
        slow = self.ball_vel.norm(dim=-1) < rc.get("contest_slow", 1.0)
        opp = self.base_pos[self.others_a][:, self.n_mates:, :2]
        od = (opp - self.ball_pos[:, None, :2]).norm(dim=-1).min(-1).values
        return (near & slow & (od < rc.get("contest_opp", 1.5)) & ~self.goto_mode).float()

    def _reward_goto_distance(self):
        """行って待つ時：行く点へ近づいた距離。速さ goto_vmax（m/s）を超えた分は数えない（急いで倒れないように。s1g で倒れる数が約 3 倍になった）。"""
        s = self.team.unsqueeze(-1)
        last = (self.goto_pt - self.last_base_pos * s).norm(dim=-1)
        now = (self.goto_pt - self.base_t).norm(dim=-1)
        return (last - now).clip(max=self._goto_vmax() * self.dt) * self.goto_mode.float()

    def _reward_goto_vel(self):
        """行って待つ時：点へ向かう速さが「点までの距離に合わせた速さ」（遠いと goto_vmax、近いほど遅く、点で 0）に近い。
        s1j では点に着いても 0.70 m/s のまま通り過ぎ、点に 3 秒止まれたことが 1 度もなかった（goto_diag.py）。止まる手前で遅くすることを教える。"""
        s = self.team.unsqueeze(-1)
        v = (self.base_t - self.last_base_pos * s) / self.dt
        to = self.goto_pt - self.base_t
        d = to.norm(dim=-1, keepdim=True)
        v_des = to / d.clamp(min=1e-3) * torch.minimum((d - 0.1).clip(min=0.0), self._goto_vmax(0.8).unsqueeze(-1))
        return self.goto_mode.float() * torch.exp(-(v - v_des).square().sum(-1) / 0.1)

    def _goto_vmax(self, default=1e9):
        """行って待つの速さの上限（1 体ごと）。キーパーの練習は keeper_vmax（ボールの通り道へ素早く）。"""
        rc = self.cfg["rewards"]
        v = torch.full((self.num_envs,), rc.get("goto_vmax", default), device=self.device)
        return torch.where(self.keeper_mode, rc.get("keeper_vmax", rc.get("goto_vmax", default)), v)

    def _reward_keeper_fall(self):
        """キーパーの練習の間に倒れた（termination に足す罰。ユーザー 12/15「キーパーが１人で転ぶというのは致命傷」）。"""
        return (self.fall_buf & self.keeper_mode).float()

    def _reward_goto_spin(self):
        """行って待つ時：体が 1 rad/s より速く回った分（試合では、ボールを追っていない間に 1 試合・1 体あたり 12.1 回転した。#8）。"""
        return self.goto_mode.float() * (self.base_ang_vel[:, 2].abs() - 1.0).clip(min=0.0)

    def _reward_fall_near(self):
        """倒れた時、ほかのロボットが fall_near_dist m（0.6）より近かった（termination に足す罰。試合で、くっついて押し合って倒れた）。"""
        d = (self.base_pos[self.others_a, 0:2] - self.base_pos[:, None, 0:2]).norm(dim=-1).min(-1).values
        return (self.fall_buf & (d < self.cfg["rewards"].get("fall_near_dist", 0.6))).float()

    def _reward_goto_ball(self):
        """行って待つ時：ボールへ近づいた距離のうち、行く点へ近づいた分を超えた分（罰に使う。キーパーの練習は除く。受けてシュートの 1 体は
        行って待つではない）。ユーザー 12/16「視野を拡げても、そこに行く選手は１人です。他の選手は自分に適した場所に移動します」"""
        b = self.ball_pos[:, :2]
        app = ((b - self.last_base_pos).norm(dim=-1) - (b - self.base_pos[:, :2]).norm(dim=-1)).clip(min=0.0)
        s = self.team.unsqueeze(-1)
        prog = ((self.goto_pt - self.last_base_pos * s).norm(dim=-1) - (self.goto_pt - self.base_t).norm(dim=-1)).clip(min=0.0)
        return (app - prog).clip(min=0.0) * (self.goto_mode & ~self.keeper_mode).float()

    def _reward_goto_touch(self):
        """行って待つ時：足の端がボールから 0.25 m 以内（罰に使う。キーパーの練習は除く）。"""
        e2b = (self.feet_edge_pos[..., 0:2] - self.ball_pos[:, None, None, 0:2]).norm(dim=-1).min(-1).values.min(-1).values
        return (e2b < 0.25).float() * (self.goto_mode & ~self.keeper_mode).float()

    def _reward_goto_face(self):
        """行って待つで、点から goto_face_dist m より遠い間：胴の向きと点の方向のずれ（rad）の 2 乗（罰に使う）。後ろ歩きで戻らず、
        点の方を向いて前向きに歩き、着いてからボールの方を向く。ユーザー 12/16 13:24「蹴った後、体を捻って後ろに走り、定位置についたときに
        また体を捻って前向きになればいいのではないですか」"""
        to = self.goto_pt - self.base_t
        far = self.goto_mode & (to.norm(dim=-1) > self.cfg["rewards"].get("goto_face_dist", 1.0))
        d = torch.atan2(to[:, 1], to[:, 0]) - self.base_yaw_t
        d = torch.atan2(torch.sin(d), torch.cos(d))
        return d.square() * far.float()

    def _reward_goto_hold(self):
        """行って待つ時：行く点から 0.3 m 以内で、ゆっくり（胴の速さ）。"""
        at = (self.goto_pt - self.base_t).norm(dim=-1) < 0.3
        return (self.goto_mode & at).float() * torch.exp(-2.0 * self.root_lin_vel[:, :2].norm(dim=-1))

    def _reward_goto_close(self):
        """行って待つ時（キーパーでない）：点に近いほど大きい（exp(-距離/goto_close_scale)、点で 1・0.7 m で 0.37・1.5 m で 0.12）。s3b：0.3 m 以内だけの goto_hold は
        めったにもらえず（role_reach_s2d_150：5 秒後に 0.5 m 以内 0.04、点が前 0.10・横 0.01・後ろ 0.00）、遠い分の罰 goto_far（s3a）では立ち止まりが 0.45 → 0.72 に増えた。"""
        d = (self.goto_pt - self.base_t).norm(dim=-1)
        return torch.exp(-d / self.cfg["rewards"].get("goto_close_scale", 0.7)) * (self.goto_mode & ~self.keeper_mode).float()

    def _reward_goto_far(self):
        """行って待つ時（キーパーでない）：行く点から goto_far_dist m より遠い分（3 m まで。罰に使う）。s3a：試合でも学習の場でも、点の 1〜2.5 m 手前で
        立ち止まった（role_reach_s2c_50：5 秒後に点の 0.5 m 以内は 0.035・点まで 1 m より遠い間の 53 % は立ち止まっていた）。近づいた距離のほうびだけでは、止まっても損をしない。"""
        d = (self.goto_pt - self.base_t).norm(dim=-1)
        return (d - self.cfg["rewards"].get("goto_far_dist", 0.3)).clip(0.0, 3.0) * (self.goto_mode & ~self.keeper_mode).float()

    def _reward_goto_fall(self):
        """行って待つ（キーパーでない）の間に倒れた（termination に足す罰）。s3e：試合で s3c_200 は、自分だけで倒れた時の命令が「受ける所へ」18 → 92（s2c_50 から 5 倍）。
        倒れた罰（-3000 × dt = -60）は、点で止まる goto_close（1 歩 +2）の 30 歩分しかなく、急いで点へ行くほうが得だった。"""
        return (self.fall_buf & self.goto_mode & ~self.keeper_mode).float()

    def _reward_goto_look(self):
        """p1g：行って待つで点から 0.5 m 以内の時、胴の向きとボールの方向のずれの cos（試合の作業 12/18「点へ歩いて 0.5 m 以内で止まり、ボールの方を向いて立つ」）。"""
        to = self.ball_pos[:, :2] - self.base_pos[:, :2]
        d = torch.atan2(to[:, 1], to[:, 0]) - self.base_yaw
        at = self.goto_mode & ~self.keeper_mode & ((self.goto_pt - self.base_t).norm(dim=-1) < self.cfg["rewards"].get("goto_look_dist", 0.5))   # p2w：1.0 m
        return torch.cos(d) * at.float()

    def _reward_keeper_look(self):
        """k1：位置取りの間（行って待つのキーパー）、胴の向きとボールの方向のずれの cos。"""
        to = self.ball_pos[:, :2] - self.base_pos[:, :2]
        near = (self.goto_pt - self.base_t).norm(dim=-1) < self.cfg["rewards"].get("keeper_look_dist", 1e9)   # k1b：1 m（遠い間は前向きに歩いて戻ってよい）
        return torch.cos(torch.atan2(to[:, 1], to[:, 0]) - self.base_yaw) * (self.goto_mode & self.keeper_mode & near).float()

    def _reward_keeper_close(self):
        """k1b：位置取りの間、点に近いほど大きい（exp(-距離/goto_close_scale)）。遠くから持ち場へ戻り、ボールが遠い時も点から動かない（試合の作業 12/18：
        k1_200 は蹴り出した後に持ち場へ戻れず、ゴールの真ん中から 3.5 m より離れていた時間が 1 試合 53 秒）。"""
        d = (self.goto_pt - self.base_t).norm(dim=-1)
        return torch.exp(-d / self.cfg["rewards"].get("goto_close_scale", 0.7)) * (self.goto_mode & self.keeper_mode).float()

    def _reward_goto_fast(self):
        """行って待つ（キーパーでない）時：胴の速さが goto_fast_v m/s（0.7）を超えた分（罰に使う。ゆっくり歩いて倒れない）。"""
        v = self.root_lin_vel[:, :2].norm(dim=-1)
        return (v - self.cfg["rewards"].get("goto_fast_v", 0.7)).clip(min=0.0) * (self.goto_mode & ~self.keeper_mode).float()

    def _reward_goto_yield(self):
        """p2g：行って待つ（キーパーでない）時、いちばん近いほかのロボット（敵味方を問わない）が goto_yield_dist m（1.0）より近いのに、
        そのロボットの方へ進む速さ（m/s、罰に使う）。試合の作業 12/19：p1g を行って待つに使うと、ほかのロボットをよけないまま点へ
        歩き続け、ぶつかって倒れたのが 344 → 670。近ければ止まるか、よけて回る。"""
        if self.R == 1:
            return torch.zeros(self.num_envs, device=self.device)
        rel = self.base_pos[self.others_a, 0:2] - self.base_pos[:, None, 0:2]
        d = rel.norm(dim=-1)
        j = d.argmin(-1)
        ar = torch.arange(self.num_envs, device=self.device)
        dn, u = d[ar, j], rel[ar, j] / d[ar, j].clamp(min=1e-3).unsqueeze(-1)
        v = ((self.base_pos[:, :2] - self.last_base_pos) / self.dt * u).sum(-1)
        near = dn < self.cfg["rewards"].get("goto_yield_dist", 1.0)
        return v.clip(min=0.0) * (near & self.goto_mode & ~self.keeper_mode).float()

    # ------------ 左右の反転（upstream/code/envs/t1.py と同じ。ほかのロボットは横を反転） ------------
    @staticmethod
    def _mirror_mat58(device):
        mat = torch.zeros(58, 58, dtype=torch.float, device=device)
        mat[0:16, 0:16] = torch.eye(16)
        mat[16:22, 22:28] = torch.eye(6)
        mat[22:28, 16:22] = torch.eye(6)
        mat[28:31, 28:31] = torch.eye(3)
        mat[31:37, 37:43] = torch.eye(6)
        mat[37:43, 31:37] = torch.eye(6)
        mat[43:46, 43:46] = torch.eye(3)
        mat[46:52, 52:58] = torch.eye(6)
        mat[52:58, 46:52] = torch.eye(6)
        flip_val = torch.ones(58, dtype=torch.float, device=device)
        flip_val[[1, 3, 5, 7, 10, 12, 13, 15, 17, 18, 21, 23, 24, 27, 28, 30, 32, 33, 36, 38, 39, 42, 43, 45, 47, 48, 51, 53, 54, 57]] = -1
        return mat @ torch.diag(flip_val)

    def mirror_obs(self, obs):
        return obs @ self.mirror_mat.T

    @staticmethod
    def mirror_act(act):
        mat = torch.zeros(15, 15, dtype=torch.float, device=act.device)
        mat[0:3, 0:3] = torch.eye(3)
        mat[3:9, 9:15] = torch.eye(6)
        mat[9:15, 3:9] = torch.eye(6)
        flip_val = torch.ones(15, dtype=torch.float, device=act.device)
        flip_val[[0, 2, 4, 5, 8, 10, 11, 14]] = -1
        return (mat @ torch.diag(flip_val) @ act.unsqueeze(-1)).squeeze(-1)


class StackObservationWrapper:
    """upstream/code/utils/wrapper.py と同じ（50 回分の観測を重ねる）。"""

    def __init__(self, env, num_stack):
        self.env, self.num_stack = env, num_stack
        self.stacked_obs = torch.zeros(env.num_envs, num_stack, env.num_obs, device=env.device)

    def __getattr__(self, name):
        return getattr(self.env, name)

    def reset(self):
        obs, infos = self.env.reset()
        self.stacked_obs[:] = obs.unsqueeze(1)
        infos.update({"stacked_obs": self.stacked_obs})
        return obs, infos

    def step(self, action):
        obs, rew, done, infos = self.env.step(action)
        self.stacked_obs = torch.roll(self.stacked_obs, 1, dims=1)
        self.stacked_obs[done, :, :] = obs[done, :].unsqueeze(1)
        self.stacked_obs[:, 0, :] = obs
        infos.update({"stacked_obs": self.stacked_obs})
        return obs, rew, done, infos
