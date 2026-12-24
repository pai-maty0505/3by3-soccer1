"""kicker_and_keeper で学習した 2 つの方策を、numpy だけで動かす（M0 の仮の試合で使う。重みは models/*.npz、export_brax.py で作った）。

- keeper1：目標の位置と向き（x, y, yaw）へ歩いて、着いたら止まって立つ（kicker_and_keeper の keeper.KeeperController と同じ）
- keeper3：セーブ（keeper1 の観測にボールの位置・速さとゴールの真ん中を足したもの。kicker_and_keeper の keeper.SaveController と同じ）
- getup_k3：倒れた所から起き上がる（kicker_and_keeper の match.Player.getup_step と同じ）

どちらも腕・腰・脚の 21 関節を、kicker_and_keeper の学習の体の強さ（models/shoot_mirror.npz の kp・kv）で動かす。
清華大学の方策（15 関節、別の強さ）へ戻す時は release() で元の強さに戻してから、tsinghua.TsinghuaKicker.engage() を呼ぶ。
"""
import mujoco
import numpy as np

import scene

MODELS = scene.ROOT / "models"
DUTY_WALK = 0.55                  # kicker_and_keeper の scripts/learn/keeper_cmd.py と同じ
GO_D, GO_YAW = 0.10, 0.15
STOP_D, STOP_YAW = 0.05, 0.08
OBS_D = 2.0
GETUP_MAX, GETUP_SCALE = 7.0, 1.5  # kicker_and_keeper の match.py と同じ
WALK_SCALE = 0.5
N_STATE = 76


class MLP:
    """Brax の PPO の方策（観測の正規化 → swish の層 → 最後の層）。出力の前半（行動の平均、tanh の前）を返す。"""

    def __init__(self, name):
        z = np.load(MODELS / f"{name}.npz")
        self.mean, self.std = z["mean"], z["std"]
        n = sum(k.startswith("W") for k in z.files)
        self.W = [z[f"W{i}"] for i in range(n)]
        self.b = [z[f"b{i}"] for i in range(n)]

    def __call__(self, o):
        x = (np.asarray(o, np.float32) - self.mean) / self.std
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            x = x @ W + b
            if i < len(self.W) - 1:
                x = x / (1.0 + np.exp(-x))                       # swish
        return x[:x.shape[0] // 2]


class OwnBody:
    """1 体ぶん：21 関節（＋首 2）を、kicker_and_keeper の学習の体の強さで動かす。"""

    def __init__(self, m, prefix=""):
        z = np.load(MODELS / "shoot_mirror.npz")
        self.m, self.prefix = m, prefix
        self.kp, self.kv, self.ctrl0 = z["kp"], z["kv"], z["ctrl0"]
        self.names = [str(n) for n in z["names"]]
        self.s_perm, self.s_sign = z["s_perm"][:N_STATE], z["s_sign"][:N_STATE]
        self.a_perm, self.a_sign = z["a_perm"], z["a_sign"]
        A = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, prefix + n)
        self.all_act = np.array([A(n) for n in self.names])
        self.act = self.all_act[2:23]
        tj = [m.actuator_trnid[a][0] for a in self.act]
        self.qadr = np.array([m.jnt_qposadr[j] for j in tj])
        self.dadr = np.array([m.jnt_dofadr[j] for j in tj])
        self.trunk = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, prefix + scene.TORSO)
        self.base_v = m.jnt_dofadr[m.body_jntadr[self.trunk]]
        self.saved = None

    def engage(self):
        m, a = self.m, self.all_act
        if self.saved is None:
            self.saved = (m.actuator_gainprm[a].copy(), m.actuator_biasprm[a].copy())
        m.actuator_gainprm[a, 0], m.actuator_biasprm[a, 1], m.actuator_biasprm[a, 2] = self.kp, -self.kp, -self.kv

    def release(self):
        if self.saved is not None:
            self.m.actuator_gainprm[self.all_act], self.m.actuator_biasprm[self.all_act] = self.saved
            self.saved = None

    def base_obs(self, d, last):
        R = d.xmat[self.trunk].reshape(3, 3)
        return [R.T @ np.array([0.0, 0.0, -1.0]), d.qvel[self.base_v + 3:self.base_v + 6], d.qpos[self.qadr] - self.ctrl0,
                d.qvel[self.dadr] * 0.1, last]

    def pose(self, d):
        R = d.xmat[self.trunk].reshape(3, 3)
        return d.xpos[self.trunk, :2].copy(), float(np.arctan2(R[1, 0], R[0, 0]))


class Walker:
    """keeper1：目標（x, y, yaw）へ歩いて止まる。0.02 秒ごとに step を呼ぶ。"""
    freq = 2.0

    def __init__(self, body, policy):
        self.body, self.policy = body, policy
        self.s_perm, self.s_sign = body.s_perm, body.s_sign
        self.target = None
        self.reset()

    def reset(self):
        self.last, self.phase, self.gait = np.zeros(21), 0.0, 0.0

    def extra(self, d):
        """観測の後ろに足すもの（Saver が使う）。"""
        return []

    def rel(self, d):
        p, yaw = self.body.pose(d)
        e = self.target[:2] - p
        cy, sy = np.cos(yaw), np.sin(yaw)
        da = self.target[2] - yaw
        return np.array([cy * e[0] + sy * e[1], -sy * e[0] + cy * e[1], np.arctan2(np.sin(da), np.cos(da))])

    def step(self, d):
        b = self.body
        r = self.rel(d)
        dist = np.linalg.norm(r[:2])
        if dist > GO_D or abs(r[2]) > GO_YAW:
            self.gait = 1.0
        elif dist < STOP_D and abs(r[2]) < STOP_YAW:
            self.gait = 0.0
        r[:2] *= min(1.0, OBS_D / max(dist, 1e-6))
        g = self.gait
        o = np.hstack(b.base_obs(d, self.last) + [r, g * np.cos(2 * np.pi * self.phase), g * np.sin(2 * np.pi * self.phase),
                                                  DUTY_WALK, g * self.freq] + self.extra(d)).astype(np.float32)
        a = np.tanh((self.policy(o) + self.policy(o[self.s_perm] * self.s_sign)[b.a_perm] * b.a_sign) / 2)
        self.last = a
        d.ctrl[b.act] = b.ctrl0 + a * WALK_SCALE
        d.ctrl[b.all_act[:2]] = 0.0
        self.phase = (self.phase + self.freq * 0.02) % 1.0 if g > 0 else 0.0


class Saver(Walker):
    """keeper3：セーブ（倒れた時の罰をつけて学んだもの。kicker_and_keeper の keeper.SaveController と同じ）。keeper1 の観測の後ろに、
    ボールの位置・速さ（胴から）とゴールの真ん中（胴から）を足す。target は位置取りの点とボールの向き。"""

    def __init__(self, body, policy):
        super().__init__(body, policy)
        self.s_perm = np.r_[body.s_perm, N_STATE + np.arange(6)]
        self.s_sign = np.r_[body.s_sign, np.tile([1.0, -1.0], 3)]
        self.ball, self.goal = np.zeros(4), np.zeros(2)      # ボールの位置・速さ、自分のゴールの真ん中（部屋の座標）

    def extra(self, d):
        p, yaw = self.body.pose(d)
        cy, sy = np.cos(yaw), np.sin(yaw)
        to = lambda v: np.array([cy * v[0] + sy * v[1], -sy * v[0] + cy * v[1]])
        return [to(self.ball[:2] - p), to(self.ball[2:]), to(self.goal - p)]


class Getup:
    """getup_k3：起き上がる。start(t) の後、0.02 秒ごとに step を呼ぶ。"""

    def __init__(self, body, policy):
        self.body, self.policy = body, policy
        self.start(0.0)

    def start(self, t):
        self.t0, self.last = t, np.zeros(21)

    def step(self, d):
        b = self.body
        t = (d.time - self.t0) % GETUP_MAX
        o = np.hstack(b.base_obs(d, self.last) + [t / GETUP_MAX]).astype(np.float32)
        self.last = np.tanh(self.policy(o))
        d.ctrl[b.act] = b.ctrl0 + self.last * GETUP_SCALE
        d.ctrl[b.all_act[:2]] = 0.0

    def up(self, d):
        """立てたか（kicker_and_keeper の match.py と同じ決め方）。"""
        b = self.body
        q = self.body.m.jnt_qposadr[self.body.m.body_jntadr[b.trunk]]
        return d.qpos[q + 2] > 0.58 and float(d.xmat[b.trunk][8]) > 0.9 and np.linalg.norm(d.qvel[b.base_v:b.base_v + 3]) < 1.2
