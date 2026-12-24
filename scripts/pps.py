"""biped-pass-shoot（ユーザーの前の作品）の「止まったボールを決めた速さで蹴る出し手 pass12」と「走りながら転がるボールをゴールへ蹴る
受け手 recv8・recv5」を、3 対 3 の場で動かす（2026-12-23 ユーザー：前の作品のパスとシュートを 3 対 3 に持ち込む）。

- 方策は Brax（JAX）で学習したもの。export_pps.py で npz にして、numpy だけで動かす（左右対称の包みも同じ計算をする）
- 体の強さは own_policies.OwnBody（kicker_and_keeper・biped-pass-shoot と同じ Booster の実機の設定）
- 頭脳（Agent）は biped-pass-shoot の scripts/pass_play.py の Agent・run_pass を写したもの。数字は、合格した時の設定
  （scripts/presets/r17_two.env）。出し手が、受け手の蹴る 1 歩の真ん中の時刻に、受け手の蹴る足の前へ決めた速さでボールが着くように、
  パスの向きと強さを決める（plan_pass）
- ボールの位置と速さは、呼ぶ側が毎回 agent.ball に入れる（目で測った値。調べる時だけ正解）。この先の位置は、転がりの減速
  （scene.ROLL_DECEL）で読む。3 対 3 のボールは滑らず転がるだけ（scene.step）なので、前の作品の「滑らないボール」と同じ式
"""
import numpy as np

import own_policies
import scene

CTRL_DT, FREQ = 0.02, 1.8
FOOT_Y = 0.106                    # 股関節の横の位置（胴の中心から）
X_OFF = 0.28                      # 蹴る 1 歩の真ん中で、ボールの中心は胴の前この距離
SPEED_GAIN = 1.14                 # 実際の走る速さ ÷ 指令
SHOW_STATIC, SHOW_MOVING = 0.75, 1.25
V_WAIT, V_RANGE, V_SLOW = float(__import__('os').environ.get('PPS_V_WAIT', 1.2)), (0.85, 1.75), 0.6   # V_WAIT：蹴る 1 歩が決まるまでの受け手の走る速さの指令
LAT_RATE, BALL_V_MIN, VY_MAX, K_LAT, K_HEAD = 0.6, 0.35, 0.3, 1.0, 2.0
LAT_COMMIT, LAT_COMMIT_WIDE, STEER_STOP = 0.12, 0.7, 0.2
KICKED_V, WZ_AFTER, V_AFTER_GOAL = 6.0, 0.3, 1.0
LEAD, RECV_LEAD, RECV_FAR_LEAD, RECV_FAR_D = 1.6, 0.8, 1.6, 5.5
RECV_RUN_WIN, RECV_RUN_T0, RECV_RUN_T1 = 30.0, 1.2, 2.2
PLAN_COMMIT_T = 0.3
STAND_VX_KICK = __import__('os').environ.get('PPS_VX_KICK', '1') == '1'
STAND_X0 = float(__import__('os').environ.get('PPS_STAND_X0', 0.38))   # 出し手を立たせる時の、胴からボールまでの前後の間（方策に替えた直後の足踏みでボールに触れないように、蹴る時の 0.30 より遠く）
NECK_TRACK, NECK_YAW = __import__('os').environ.get('PPS_NECK', '1') == '1', 1.2
PLAN_EARLY = __import__('os').environ.get('PPS_PLAN_EARLY', '0') == '1'
GO_COMMIT = __import__('os').environ.get('PPS_GO_COMMIT', '0') == '1'
TELL_T = 0.16                     # 出し手は、当ててこれだけ後に、自分が測ったボールの向き・速さ・位置を受け手へ伝える
V_RUN0 = float(__import__('os').environ.get('PPS_V_RUN0', round(1.3 * V_WAIT / 1.2, 2)))   # 走り出したばかりの受け手の、走る速さの見込み（m/s）
AIM_HALF = 0.3                    # 受け手の胴の向きは、狙う点の左右これだけ（m）の内（前の作品は幅 7.32 m のゴールでポストの 1 m 内。ここは幅 2.6 m）
# 出し手（止まって蹴る pass12）
PASS_TOL, PASS_HEAD_BIAS, PASS_HEAD_BIAS_VT, PASS_HEAD_VT0 = 0.1, 4.0, 1.0, 2.24
PASS_V0_PLAN, VT_CLIP = (1.8, 6.6), (1.5, 6.5)
PASS_VT_TABLE = ((1.80, 1.85), (2.07, 2.15), (2.22, 2.29), (2.43, 2.47), (2.54, 2.74), (3.17, 3.34), (3.76, 3.89), (4.09, 4.16), (4.54, 4.54))
PASS_WEAK_VT, PASS_WEAK_OUT, PASS_WEAK_BIAS, PASS_WEAK_BIAS_VT = 3.1, 0.10, -3.84, 3.19
PASS_STAND_X, PASS_STAND_K, PASS_STRONG_K, PASS_STAND_VY, PASS_STAND_LAT, PASS_STAND_WAIT = 0.30, 1.5, 1.0, 0.1, 0.05, 0.6
PASS_V_END_ALL, NEAR_D, NEAR_V_LO, V_END_AIM = (1.0, 2.0), 5.0, 0.3, 1.5
T_MIN_PLAN, LAT_DEG = float(__import__('os').environ.get('PPS_T_MIN', 1.9)), 55.0   # T_MIN_PLAN：パスが着くまでの時間の下限（秒）


# 出し手の設定の組（前の作品の presets）。stand：止まって蹴る pass12（r17_two.env）。run：走りながら蹴る pass9（r12_run30.env）
PRESET = dict(
    stand=dict(net="pass12", stand=True, head_bias=PASS_HEAD_BIAS, bias_vt=PASS_HEAD_BIAS_VT, table=PASS_VT_TABLE, weak_vt=PASS_WEAK_VT),
    # run の換算は、この場で軽く走って（約 1.0 m/s）蹴った時の測り（out/eval/pps_r1、種 1〜48）で合わせた：実際の速さ ≒ 0.722 × 目標 ＋ 0.747、
    # 胴の向きの差し引き 11.98 − 2.90 ×（目標 − 2.24）°。前の作品の値（もっと速い助走）は 0.994・0.669、7.0 ＋ 3.58 ×（目標 − 2.24）
    run=dict(net="pass9", stand=False, head_bias=11.98, bias_vt=-2.90, vt_ab=(0.722, 0.747), weak_vt=0.0))
RUN_V_PREF = float(__import__('os').environ.get('PPS_RUN_V', 0.95))   # 走りながら蹴る出し手：蹴る 1 歩へ走る速さの指令は、これに近いものを選ぶ（軽く走る。2026-12-23 に言われた）
RUN_BD = float(__import__('os').environ.get('PPS_RUN_BD', 3.5))                      # 走りながら蹴る出し手：ボールのこれだけ後ろから走り出す（m）
V_AFTER_PASS = 0.6


def rot(a, v):
    c, s = np.cos(a), np.sin(a)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def kicked_ball(v0, tau):
    """蹴り出しの速さ v0 のボールが、tau 秒後に進んだ距離と速さ（転がりの減速だけ）。"""
    tt = min(max(tau, 0.0), v0 / scene.ROLL_DECEL)
    return v0 * tt - 0.5 * scene.ROLL_DECEL * tt ** 2, max(v0 - scene.ROLL_DECEL * tt, 0.0)


def roll(p, v, tt):
    sp = float(np.linalg.norm(v))
    if sp < 1e-6:
        return p.copy(), np.zeros(2)
    x, s = kicked_ball(sp, tt)
    return p + v / sp * x, v / sp * s


def vt_for(v, pr=None):
    pr = pr or PRESET["stand"]
    if "table" in pr:
        vs, vts = zip(*pr["table"])
        return float(np.clip(np.interp(v, vs, vts), *VT_CLIP))
    a, b = pr["vt_ab"]
    return float(np.clip((v - b) / a, *VT_CLIP))


def pass_bias(vt, pr=None):
    """出し手の胴の向きを、狙う向きから受け手の側へ戻す角（°）。止まって蹴る出し手は、弱いパスと強いパスで違う。"""
    pr = pr or PRESET["stand"]
    if vt < pr["weak_vt"]:
        return PASS_WEAK_BIAS + PASS_WEAK_BIAS_VT * (vt - PASS_HEAD_VT0)
    return pr["head_bias"] + pr["bias_vt"] * (vt - PASS_HEAD_VT0)


def stand_pose(K, M, side, T=2.23, pr=None):
    """止まって蹴る出し手の立つ所と向き：ボール K を M へ、T 秒で着く強さで蹴る時に、横へ寄ったり回ったりしなくてよい所。
    戻り値：(胴の位置, 向き, 方策に渡す速さの目標)。"""
    K, M = np.asarray(K, float), np.asarray(M, float)
    D = float(np.linalg.norm(M - K))
    lo, hi = PASS_V0_PLAN
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if kicked_ball(mid, T)[0] < D else (lo, mid)
    pr = pr or PRESET["stand"]
    vt = vt_for(0.5 * (lo + hi), pr)
    sg = 1.0 if side == 1 else -1.0
    yaw = float(np.arctan2(M[1] - K[1], M[0] - K[0]) - np.radians(pass_bias(vt, pr)) * sg)
    if not pr["stand"]:                                       # 走りながら蹴る：助走の線の上、ボールの RUN_BD 後ろ（蹴る足の線がボールを通る）
        return K + rot(yaw, np.array([-RUN_BD, sg * FOOT_Y])), yaw, vt
    lat = FOOT_Y + (PASS_WEAK_OUT if vt < PASS_WEAK_VT else 0.0)
    return K + rot(yaw, np.array([-STAND_X0, sg * lat])), yaw, vt


class Net:
    """左右対称の包みつきの方策：( f(s) + M_a f(M_s s) ) / 2 の tanh（Brax の deterministic と同じ）。"""

    def __init__(self, name):
        z = np.load(own_policies.MODELS / f"pps_{name}.npz")
        self.z = z
        self.mean, self.std = z["mean"], z["std"]
        n = sum(k.startswith("W") for k in z.files)
        self.W, self.b = [z[f"W{i}"] for i in range(n)], [z[f"b{i}"] for i in range(n)]
        self.s_perm, self.s_sign, self.a_perm, self.a_sign = z["s_perm"], z["s_sign"], z["a_perm"], z["a_sign"]
        self.duty, self.scale, self.vt_obs = float(z["duty"]), float(z["action_scale"]), bool(z["kick_vt_obs"])
        self.lim_vy, self.lim_wz = float(z["kick_vy"][1]), float(z["kick_wz"][1])

    def f(self, o):
        x = (o - self.mean) / self.std
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            x = x @ W + b
            if i < len(self.W) - 1:
                x = x / (1.0 + np.exp(-x))
        return x[:21]

    def __call__(self, o):
        o = np.asarray(o, np.float32)
        return np.tanh((self.f(o) + self.f(o[self.s_perm] * self.s_sign)[self.a_perm] * self.a_sign) / 2)


class RollFilter:
    """受け手が、転がるパスを目で見定める（前の作品の KickedBallKF の代わり）。位置と速さを転がりの減速で先へ進め、目で測った位置で少しずつ直す。
    始めの値は、出し手が伝えた道筋。試合のカルマンフィルタ（等速）の速さは、蹴られた直後に遅れるので使わない。"""
    A, B = 0.35, 2.0                  # 位置の直しの割合・速さの直し（1/秒）

    def __init__(self, t, p, v):
        self.t, self.p, self.v = t, np.asarray(p, float).copy(), np.asarray(v, float).copy()

    def to(self, t):
        if t > self.t:
            self.p, self.v = roll(self.p, self.v, t - self.t)
            self.t = t

    def update(self, t, z):
        self.to(t)
        r = np.asarray(z, float) - self.p
        if np.linalg.norm(r) > 1.0:                           # 大きく外れた測り（横の目の粗い測り・見まちがい）は使わない
            return
        self.p += self.A * r
        self.v += self.B * CTRL_DT * r


class Agent:
    """1 体ぶんの頭脳（pass_play.Agent と同じ）。role="pass"：止まったボールを aim_fn() の所へ蹴る。role="shoot"：転がってくるボールを goal（x, y）へ蹴る。
    0.02 秒ごとに control(d) を呼ぶ。その前に self.ball = (位置, 速さ) か None を入れる。ボールに触れたら touched(d) を呼ぶ。"""

    def __init__(self, body, net, side, role, goal=None, aim_fn=None, phase0=0.0, t_kick=0.0, pr=None):
        self.body, self.net, self.side, self.role, self.goal, self.aim_fn = body, net, side, role, goal, aim_fn
        self.phase, self.freq, self.cmd, self.last = phase0, FREQ, np.zeros(3), np.zeros(21)
        self.lat_sign = 1.0 if side == 0 else -1.0
        self.x_off = 0.0 if role == "pass" else X_OFF
        self.static = role == "pass"
        self.t_roll = 0.0 if self.static else None
        self.pr = pr or PRESET["stand"]
        self.stand = self.static and self.pr["stand"]
        self.mode = "run" if self.stand else "wait"
        self.ball, self.ball_known = None, None
        self.k_start = self.k_end = self.cmd_fixed = None
        self.touch_t, self.yaw_touch, self.ball_touch = None, None, None
        self.yaw0, self.vt, self.prefer_lat = 0.0, 0.0, False
        self.lead = RECV_LEAD if role == "shoot" else LEAD
        self.lat_tgt = FOOT_Y
        self.planned, self.on_plan, self.on_commit = None, None, None
        self.t_kick = t_kick                                  # 出し手：これより早くは蹴らない（当たる時刻）
        self.hist, self.log, self.neck = [], {}, np.array([0.0, 0.3])
        self.kobs = self._ko(np.zeros(9))

    def _ko(self, ko):
        return np.hstack([ko, self.vt * ko[0]]) if self.net.vt_obs else ko

    @property
    def lat_commit(self):
        return LAT_COMMIT if self.net.lim_vy <= 0.1 + 1e-6 else LAT_COMMIT_WIDE

    def planned_at(self, tt_abs):
        pp = self.planned
        tau = tt_abs - pp["t0"]
        if tau <= 0:
            return pp["K"].copy(), np.zeros(2)
        x_, v_ = kicked_ball(pp["v0"], tau)
        return pp["K"] + pp["u"] * x_, pp["u"] * v_

    def start_roll(self, t):
        if self.t_roll is None:
            self.t_roll = t

    def touched(self, d):
        if self.touch_t is None:
            self.touch_t, self.yaw_touch = float(d.time), self.body.pose(d)[1]
            self.ball_touch = self._ball_at(0.0)[0] if self._ball_at(0.0)[0] is not None else None

    def window(self, d, b):
        if self.role == "shoot":
            dx = max(abs(self.goal[0] - b[0]), 1.0)
            c = float(np.arctan2(self.goal[1] - b[1], self.goal[0] - b[0]))
            tol = float(np.arctan(AIM_HALF / dx))
            return c - tol, c + tol
        dv = self.aim_fn() - b
        c = float(np.arctan2(dv[1], dv[0]))
        bias = pass_bias(self.vt, self.pr) if self.vt > 0.0 else self.pr["head_bias"]
        c -= np.radians(bias) * (1.0 if self.side == 1 else -1.0)
        tol = float(np.arctan(PASS_TOL / max(np.linalg.norm(dv), 1.0)))
        return c - tol, c + tol

    def control(self, d):
        t, side, net, log = float(d.time), self.side, self.net, self.log
        p_now, yaw = self.body.pose(d)
        bv_ = self.body.base_v
        v_now = float(rot(-yaw, d.qvel[bv_:bv_ + 2])[0])
        self.hist.append((t, v_now))
        est = self.ball
        live = est is not None and (self.static or self.t_roll is not None)   # 受け手：パスが出てからは、測ったボールで先を読む

        def ball_at(tt):
            """tt 秒後のボールの位置と速さ（速さは、分からなければ None）。"""
            if live and not self.static:
                return roll(est[0], est[1], tt)
            if self.planned is not None and not self.static:
                return self.planned_at(t + tt)
            if est is not None:
                return est[0].copy(), None
            return (None if self.ball_known is None else self.ball_known.copy()), None
        self._ball_at = ball_at
        ang = lambda a: (a + np.pi) % (2 * np.pi) - np.pi  # noqa: E731

        if self.mode == "wait":
            self.cmd = np.array([V_WAIT, 0.0, float(np.clip(-2.0 * ang(yaw - self.yaw0), -0.5, 0.5))])
            if self.planned is not None or (live and t > self.t_roll + 0.5):
                self.mode = "run"
        if self.mode == "run" and self.stand:
            b_aim = ball_at(0.0)[0]
            if b_aim is None:
                self.cmd = np.zeros(3)
            else:
                rel = rot(-yaw, b_aim - p_now)
                weak = self.vt < PASS_WEAK_VT
                self.lat_tgt = FOOT_Y + (PASS_WEAK_OUT if weak else 0.0)
                e_lat = -rel[1] + self.lat_sign * self.lat_tgt
                plan = None
                for k in range(12):
                    ph = (self.phase + (0.0 if side == 0 else 0.5)) % 1.0
                    t_start = (((net.duty - ph) % 1.0) + k) / self.freq
                    t_c = t + t_start + 0.48 * (1 - net.duty) / self.freq
                    if t_start >= self.lead and t_c >= self.t_kick - 0.25:
                        plan = (0.0, t_start, t_start + (1 - net.duty) / (2 * self.freq), b_aim)
                        break
                planned_ = plan is not None and self.on_plan is not None and self.on_plan(t, plan)
                lo_, hi_ = self.window(d, b_aim)
                wz = float(np.clip(2.0 * ang(0.5 * (lo_ + hi_) - yaw), -0.5, 0.5))
                vx = float(np.clip(0.8 * (rel[0] - PASS_STAND_X), 0.0, 0.2))
                vy = float(np.clip(-(PASS_STAND_K if weak else PASS_STRONG_K) * e_lat, -PASS_STAND_VY, PASS_STAND_VY))
                self.cmd = np.array([vx, vy, wz])
                wait_ = weak and t < self.t_kick - self.lead + PASS_STAND_WAIT
                lat_ok = abs(e_lat) < (PASS_STAND_LAT if wait_ else self.lat_commit)
                log["e_lat"], log["e_yaw"] = round(float(e_lat), 3), round(float(np.degrees(ang(0.5 * (lo_ + hi_) - yaw))), 1)
                if planned_ and plan[1] <= self.lead + 1.0 / self.freq and lat_ok:
                    self._commit(t, plan, vx, vy, wz, e_lat)
        elif self.mode == "run":
            plan, v_need, cands = None, [], []
            for k in range(8):
                ph = (self.phase + (0.0 if side == 0 else 0.5)) % 1.0
                t_start = (((net.duty - ph) % 1.0) + k) / self.freq
                if t_start < self.lead:
                    continue
                t_mid = t_start + (1 - net.duty) / (2 * self.freq)
                if self.planned is not None and self.t_roll is None and abs(t + t_mid - self.planned["tm"]) > 0.15:
                    continue                                 # パスの前は、出し手が合わせた 1 歩に向けて走るだけ
                b, vb_ = ball_at(t_mid)
                if b is None:
                    break
                rel_k = rot(-yaw, b - p_now)
                vb_mid = float(np.linalg.norm(vb_)) if vb_ is not None else None
                rolling = vb_mid is None or vb_mid >= BALL_V_MIN
                v = (float(rel_k[0]) - self.x_off) / t_mid / SPEED_GAIN
                if rolling:
                    v_need.append(v)
                lat_abs = abs(-rel_k[1] + self.lat_sign * self.lat_tgt)
                lat_over = lat_abs - LAT_RATE * t_mid - self.lat_commit
                if V_RANGE[0] <= v <= V_RANGE[1] and rolling:
                    cands.append((lat_over, (v, t_start, t_mid, b), lat_abs))
                    if lat_over <= 0.0 and not self.prefer_lat and not self.static:
                        break
            if cands and self.static:                          # 走りながら蹴る出し手：軽く走る速さに近い 1 歩
                plan = None                                   # （受け手に合うパスが作れる 1 歩だけ。作れない間は、蹴る予定を決めずに走る）
                for c_ in sorted(cands, key=lambda c: abs(c[1][0] - RUN_V_PREF)):
                    if self.on_plan is None or self.on_plan(t, c_[1]):
                        plan = c_[1]
                        break
            elif cands and self.prefer_lat:
                plan = min(cands, key=lambda c: c[2])[1]
            elif cands:
                plan = cands[-1][1] if cands[-1][0] <= 0.0 else min(cands, key=lambda c: c[0])[1]
            b_aim = plan[3] if plan is not None else ball_at(1.5)[0]
            if b_aim is None:
                self.cmd = np.array([V_WAIT, 0.0, float(np.clip(-2.0 * ang(yaw - self.yaw0), -0.5, 0.5))])
            else:
                rel = rot(-yaw, b_aim - p_now)
                e_lat = -rel[1] + self.lat_sign * self.lat_tgt
                vy = float(np.clip(-K_LAT * e_lat, -VY_MAX, VY_MAX))
                head = yaw - np.arctan(K_HEAD * e_lat / max(rel[0] - self.x_off, 0.8))
                lo_, hi_ = self.window(d, b_aim)
                if self.t_roll is not None and not self.static:   # 蹴る 1 歩が遠い間は、斜めに走って寄ってよい
                    t_k_ = plan[2] if plan is not None else RECV_RUN_T1
                    wide_ = np.radians(RECV_RUN_WIN) * float(np.clip((t_k_ - RECV_RUN_T0) / (RECV_RUN_T1 - RECV_RUN_T0), 0.0, 1.0))
                    lo_, hi_ = lo_ - wide_, hi_ + wide_
                head = yaw + float(np.clip(ang(head - yaw), ang(lo_ - yaw), ang(hi_ - yaw))) if ang(lo_ - yaw) <= ang(hi_ - yaw) else head
                wz = float(np.clip(2.0 * ang(head - yaw), -0.5, 0.5))
                if plan is not None:
                    vx = plan[0]
                elif v_need and max(v_need) < V_RANGE[0]:
                    vx = V_SLOW
                else:
                    vx = V_RANGE[1]
                vx = min(vx, max(v_now, 0.3) + 0.5)
                self.cmd = np.array([vx, vy, wz])
                if plan is None:
                    why = "none" if not v_need else ("close" if max(v_need) < V_RANGE[0] else "far")
                elif plan[1] > self.lead + 1.0 / self.freq:
                    why = "lead"
                else:
                    bad_v, bad_l = abs(plan[0] * SPEED_GAIN - v_now) >= 0.35, abs(e_lat) >= self.lat_commit
                    why = "dv_lat" if bad_v and bad_l else ("dv" if bad_v else ("lat" if bad_l else "ok"))
                w_ = log.setdefault("wait_why", {})
                w_[why] = w_.get(why, 0) + 1
                time_ok = self.t_roll is not None and t > self.t_roll + (0.8 if self.static else PLAN_COMMIT_T)
                if (plan is not None and time_ok and plan[1] <= self.lead + 1.0 / self.freq
                        and abs(plan[0] * SPEED_GAIN - v_now) < 0.35 and abs(e_lat) < self.lat_commit):
                    self._commit(t, plan, plan[0], vy, wz, e_lat)
        if self.mode == "kick":
            k_start, k_end = self.k_start, self.k_end
            t_to, t_mid_rem = k_start - t, (k_start + k_end) / 2 - t
            during = k_start <= t <= k_end
            b_mid, _ = ball_at(max(t_mid_rem, 0.0))
            rel = rot(-yaw, b_mid - p_now) if b_mid is not None else np.zeros(2)
            if t < k_start - STEER_STOP and b_mid is not None:
                e_lat = -rel[1] + self.lat_sign * self.lat_tgt
                head = yaw - np.arctan(K_HEAD * e_lat / max(rel[0], 0.5))
                lo_, hi_ = self.window(d, b_mid)
                head = yaw + float(np.clip(ang(head - yaw), ang(lo_ - yaw), ang(hi_ - yaw)))
                vx_ = self.cmd_fixed[0]
                if self.stand and STAND_VX_KICK:             # 止まって蹴る出し手：蹴る 1 歩を待つ間も、ボールとの前後の間を保つ
                    vx_ = float(np.clip(0.8 * (rel[0] - PASS_STAND_X), 0.0, 0.2))   # （前へ 0.02 m/s の指令のままだと、3 秒で 0.2 m 後ろへ下がった）
                self.cmd = np.array([vx_, float(np.clip(-K_LAT * e_lat, -net.lim_vy, net.lim_vy)),
                                     float(np.clip(2.0 * ang(head - yaw), -net.lim_wz, net.lim_wz))])
            show = t_mid_rem <= SHOW_MOVING if not self.static else t_to <= SHOW_STATIC
            bvel_ = ball_at(0.0)[1]
            bvel = rot(-yaw, bvel_) if bvel_ is not None else np.zeros(2)
            self.kobs = self._ko(np.hstack([1.0, side == 0, side == 1, np.clip(t_to, 0.0, 1.5), during,
                                            rel if show else np.zeros(2), bvel if show else np.zeros(2)]))
            if self.touch_t is not None:
                if self.ball_touch is not None:
                    u = np.array([np.cos(self.yaw_touch), np.sin(self.yaw_touch)])
                    b_est = self.ball_touch + u * KICKED_V * (t - self.touch_t)
                    self.kobs = self._ko(np.hstack([1.0, side == 0, side == 1, 0.0, during, rot(-yaw, b_est - p_now), rot(-yaw, u * KICKED_V)]))
                self.cmd = np.array([self.cmd_fixed[0], 0.0, float(np.clip(-2.0 * ang(yaw - self.yaw_touch), -WZ_AFTER, WZ_AFTER))])
            if t >= ((self.touch_t + 0.3) if self.touch_t is not None else k_end + 0.6):
                self.mode = "after"
        if self.mode == "after":
            y0 = self.yaw_touch if self.yaw_touch is not None else yaw
            v_after = V_AFTER_GOAL if self.role == "shoot" else (0.0 if self.stand else V_AFTER_PASS)
            self.cmd = np.array([v_after, 0.0, float(np.clip(-2.0 * ang(yaw - y0), -WZ_AFTER, WZ_AFTER))])
            if getattr(self, "veer", None) is not None:        # 蹴った後・蹴れなかった時：遅く走りながら、決めた側へ回って相手のゴールから離れる
                self.cmd = np.array([V_SLOW, 0.0, self.veer])
            if getattr(self, "brake_net", None) is not None:   # 蹴った後に止まる：その場で足踏みする方策（pass12）に替えて、前への指令を 0 にする
                if self.net is not self.brake_net:
                    self.net, net = self.brake_net, self.brake_net
                self.cmd = np.array([0.0, 0.0, 0.0])
            self.kobs = self._ko(np.zeros(9))
        # 首：ボール（測った所。見えていなければ、味方が伝えた道筋の上の今の所）の方へ回す（前の作品と同じ。目は頭についている）
        b_now = ball_at(0.0)[0]
        if NECK_TRACK and b_now is not None:
            rel_b = rot(-yaw, b_now - p_now)
            goal_ = float(np.clip(np.arctan2(rel_b[1], rel_b[0]), -NECK_YAW, NECK_YAW))
            self.neck[0] += float(np.clip(goal_ - self.neck[0], -6.0 * CTRL_DT, 6.0 * CTRL_DT))
        # 方策の 1 回
        b = self.body
        o = np.hstack(b.base_obs(d, self.last) + [self.cmd, np.cos(2 * np.pi * self.phase), np.sin(2 * np.pi * self.phase), net.duty, self.freq,
                                                  self.kobs]).astype(np.float32)
        a = net(o)
        self.last = a
        d.ctrl[b.act] = b.ctrl0 + a * net.scale
        d.ctrl[b.all_act[:2]] = self.neck
        self.phase = (self.phase + self.freq * CTRL_DT) % 1.0

    def shot_plan(self, t, p_now, yaw, ball_p, ball_v):
        """今の体の位置・向きと、測ったボール（位置・速さ）から、走りながら蹴れる 1 歩があるか（control の受け手の選び方と同じ）。
        あれば (走る速さの指令, 蹴る 1 歩の真ん中までの秒数, その時のボールの位置, 横のずれ)、なければ None。"""
        net, side = self.net, self.side
        for k in range(8):
            ph = (self.phase + (0.0 if side == 0 else 0.5)) % 1.0
            t_start = (((net.duty - ph) % 1.0) + k) / self.freq
            if t_start < self.lead:
                continue
            t_mid = t_start + (1 - net.duty) / (2 * self.freq)
            b, vb = roll(ball_p, ball_v, t_mid)
            if np.linalg.norm(vb) < BALL_V_MIN:
                continue
            rel = rot(-yaw, b - p_now)
            v = (float(rel[0]) - self.x_off) / t_mid / SPEED_GAIN
            lat = abs(-rel[1] + self.lat_sign * self.lat_tgt)
            if V_RANGE[0] <= v <= V_RANGE[1] and lat - LAT_RATE * t_mid - self.lat_commit <= 0.0:
                return v, t_mid, b, lat
        return None

    def _commit(self, t, plan, vx, vy, wz, e_lat):
        net = self.net
        self.mode = "kick"
        self.k_start, self.k_end = t + plan[1], t + plan[1] + (1 - net.duty) / self.freq
        self.cmd_fixed = np.array([vx, float(np.clip(vy, -net.lim_vy, net.lim_vy)), float(np.clip(wz, -net.lim_wz, net.lim_wz))])
        self.cmd = self.cmd_fixed.copy()
        self.log.update(commit_t=round(t, 2), v_cmd=round(float(vx), 2), e_lat_commit_cm=round(float(e_lat) * 100, 1))
        if self.on_commit is not None:
            self.on_commit(t)


class PassPlay:
    """出し手と受け手の 1 組（pass_play.run_pass の「相手に合わせるパス」）。出し手が蹴る予定を決める時に、受け手の今の位置・走る速さ・
    足の時間割から、受け手の蹴る 1 歩の真ん中の時刻に、受け手の蹴る足の前へ約 1.5 m/s で着くパスの向きと蹴り出しの速さを決めて、受け手へ伝える。"""

    def __init__(self, psr_body, rec_body, nets, goal, ball_xy, r_yaw, phase0=0.0, t_kick=0.0, vt0=None, preset="stand", rec_delay=0.0):
        self.nets, self.goal = nets, np.asarray(goal, float)
        self.psr_body, self.rec_body = psr_body, rec_body
        self.ball0, self.r_yaw, self.phase0, self.t_kick = np.asarray(ball_xy, float), r_yaw, phase0, t_kick
        self.plan, self.info = {}, {}
        self.go_commit = GO_COMMIT
        self.rec_delay, self.t_go = rec_delay, None              # 受け手は、始めてから rec_delay 秒たってから走り出す（それまでは呼ぶ側が立たせておく）
        self.pr = PRESET[preset]
        self.vt0 = vt_for(3.0, self.pr) if vt0 is None else vt0        # 蹴る予定を決めるまでの、速さの目標の見込み（胴の向きの差し引きに使う）
        self.psr = self.rec = None

    def start(self, d):
        pp, pr = self.psr_body.pose(d)[0], self.rec_body.pose(d)[0]
        left = rot(-self.r_yaw, pp - pr)[1] > 0               # 出し手が受け手の左にいる：出し手は右足・受け手は左足
        p_side, r_side = (1, 0) if left else (0, 1)
        self.psr = Agent(self.psr_body, self.nets["pass"], p_side, "pass", aim_fn=self.aim, phase0=self.phase0, t_kick=self.t_kick, pr=self.pr)
        self.psr.yaw0 = self.psr_body.pose(d)[1]
        self.rec = Agent(self.rec_body, self.nets["near"], r_side, "shoot", goal=self.goal, phase0=(self.phase0 + 0.5) % 1.0)
        self.rec.yaw0 = self.r_yaw
        self.psr.ball_known = self.ball0.copy()
        self.psr.on_plan, self.psr.on_commit = self.on_plan, self.on_commit
        self.t_go = float(d.time) + self.rec_delay
        if self.go_commit:                                    # 受け手は、出し手が蹴る予定を決めた時に走り出す（キックオフ：ボールが蹴られるまで
            self.t_go = float("inf")                          # センターラインを越えない。2026-12-24 ユーザー）
        self.psr.vt = self.vt0

    def aim(self):
        if "M" in self.plan:
            return self.plan["M"]
        pr = self.rec_body.pose(self.d)[0]
        return pr + rot(self.r_yaw, np.array([3.0, 0.0]))

    def plan_pass(self, t, t_contact, K):
        rec = self.rec
        ph = (rec.phase + (0.0 if rec.side == 0 else 0.5)) % 1.0
        duty = rec.net.duty
        vs = [v for tt, v in rec.hist[-25:]] or [V_WAIT * SPEED_GAIN]
        v_r = max(float(np.mean(vs)), 0.5)
        y_r, yaw_r = rec.body.pose(self.d)
        if rec.mode == "wait" and v_r < V_RUN0:               # 受け手が走り出したばかり：今の速さでなく、走る速さの見込みで受ける所を見込む
            v_r = V_RUN0                                      # （今の速さで見込むと、受ける所が手前になり、出し手が一度大きく回ってから戻った）
        best = None
        tb = max(t, self.t_go) if np.isfinite(self.t_go) else t                                # 受け手が走り出す時刻（もう走っていれば今）
        for k in range(30):
            ts = tb + (((duty - ph) % 1.0) + k) / rec.freq
            tm = ts + (1 - duty) / (2 * rec.freq)
            T = tm - t_contact
            if T < T_MIN_PLAN or ts - t < LEAD + 0.2:
                continue
            M = y_r + rot(self.r_yaw, np.array([v_r * (tm - tb) + X_OFF, rec.lat_sign * FOOT_Y]))
            D = float(np.linalg.norm(M - K))
            lo, hi = PASS_V0_PLAN
            if kicked_ball(hi, T)[0] < D or kicked_ball(lo, T)[0] > D:
                continue
            for _ in range(30):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if kicked_ball(mid, T)[0] < D else (lo, mid)
            v0 = 0.5 * (lo + hi)
            v_end = kicked_ball(v0, T)[1]
            ve_lo = NEAR_V_LO if D < NEAR_D else PASS_V_END_ALL[0]
            if ve_lo <= v_end <= PASS_V_END_ALL[1] and (best is None or abs(v_end - V_END_AIM) < abs(best["v_end"] - V_END_AIM)):
                best = dict(M=M, v0=v0, v_end=v_end, T=T, tm=tm, k=k, D=D, v_r=v_r)
                if PLAN_EARLY or getattr(self, "early", False):                                # 長いパス：着く速さが範囲に入る、いちばん早い 1 歩（約 1.5 m/s で着く 1 歩まで待つと、
                    break                                     # 受け手が相手のゴールの線まで走ってしまう：pps_gk_stand は受ける所が x 6.0）
        return best

    def K(self):
        return self.psr.ball[0].copy() if self.psr.ball is not None else self.ball0.copy()

    def on_plan(self, t, plan_):
        if self.plan.get("fixed"):
            return
        K = self.K()
        c = self.plan_pass(t, t + plan_[1] + 0.48 * (1 - self.psr.net.duty) / self.psr.freq, K)
        if c is not None:
            self.plan.update(c, K=K)
            self.psr.vt = vt_for(c["v0"], self.pr)
        return c is not None

    def on_commit(self, t):
        psr, rec = self.psr, self.rec
        if not np.isfinite(self.t_go):
            self.t_go = t
        K = self.K()
        t_c = psr.k_start + 0.48 * (psr.k_end - psr.k_start)
        c = self.plan_pass(t, t_c, K)
        if c is None:
            c = dict(self.plan) if "M" in self.plan else None
        if c is None:
            self.info["plan"] = "なし"
            return
        self.plan.update(c, K=K, fixed=True, t_c=t_c)
        psr.vt = vt_for(c["v0"], self.pr)
        u = (c["M"] - K) / max(np.linalg.norm(c["M"] - K), 1e-6)
        rec.planned = dict(K=K, u=u, v0=c["v0"], t0=t_c, tm=c["tm"])
        if c["D"] >= RECV_FAR_D:
            rec.net, rec.lead = self.nets["far"], RECV_FAR_LEAD
        ang_ = float(np.degrees(np.arccos(np.clip(u @ rot(self.r_yaw, np.array([1.0, 0.0])), -1, 1))))
        rec.prefer_lat = ang_ < LAT_DEG
        self.info.update(plan_v0=round(c["v0"], 2), plan_v_end=round(c["v_end"], 2), plan_T=round(c["T"], 2), plan_D=round(c["D"], 2),
                         plan_M=np.round(c["M"], 2).tolist(), vt_cmd=round(psr.vt, 2), plan_t=round(t, 2), plan_ang=round(ang_, 1),
                         far=bool(c["D"] >= RECV_FAR_D))

    def control(self, d, ball_p, ball_r, raw_p=None, raw_r=None, eyes=False):
        """0.02 秒ごと。ball_p・ball_r：出し手・受け手がそれぞれ測ったボールの (位置, 速さ)。測れていなければ None。
        eyes の時：raw_p・raw_r は、この回に目で測ったそのままの位置（見えなければ None）。パスの後は、速さを試合のカルマンフィルタから取らず、
        出し手は蹴った後の測りの並びから向きと速さを出して伝え、受け手はそれを始めの値にして RollFilter で見定める。"""
        self.d = d
        t = float(d.time)
        if self.psr is None:
            self.start(d)
            self.raw, self.rf = [], None
        psr, rec = self.psr, self.rec
        if eyes and psr.touch_t is not None:
            if raw_p is not None and "told" not in self.info:
                self.raw.append((t, np.asarray(raw_p, float)))
            ball_r = self._rf_step(t, raw_r)
        psr.ball, rec.ball = ball_p, ball_r
        if psr.touch_t is not None and "told" not in self.info and t >= psr.touch_t + TELL_T and rec.planned is not None:
            tau = t - psr.touch_t                             # 出し手が測った本当のパスを伝え、予定の道筋を直す
            b_, v_ = None, None
            if not eyes and ball_p is not None:
                b_, v_ = ball_p
            elif eyes:
                pts = [(tt, p) for tt, p in self.raw if tt >= psr.touch_t + 0.04]
                if len(pts) >= 4 and pts[-1][0] - pts[0][0] >= 0.08:
                    tt_ = np.array([q[0] for q in pts]) - t
                    P_ = np.array([q[1] for q in pts])
                    cx, cy = np.polyfit(tt_, P_[:, 0], 1), np.polyfit(tt_, P_[:, 1], 1)
                    b_, v_ = np.array([cx[1], cy[1]]), np.array([cx[0], cy[0]])
                elif tau > 0.5:
                    self.info["told"] = None                  # 測れなかった：予定のまま
            if v_ is not None and np.linalg.norm(v_) > 0.5:
                sp = float(np.linalg.norm(v_))
                u_, v0_ = v_ / sp, sp + scene.ROLL_DECEL * tau
                rec.planned.update(u=u_, v0=v0_, K=b_ - u_ * kicked_ball(v0_, tau)[0])
                self.info["told"] = [round(v0_, 2), round(float(np.degrees(np.arctan2(u_[1], u_[0]))), 1)]
                if eyes:
                    self.rf = RollFilter(t, b_, v_)
        psr.control(d)
        if t >= self.t_go - 1e-9:
            rec.control(d)

    def _rf_step(self, t, raw_r):
        """目の時：パスの後の、受け手が使うボールの (位置, 速さ)。出し手から伝わる前は、受け手自身の目の測りの並びから始める（出し手は、蹴った直後の
        足もとのボールが目に入らず、伝えられないことが多い：pps_e4 は 8 場面とも伝えられず 0/8）。どちらもまだなら None（予定の道筋を使う）。"""
        if self.rf is None and raw_r is not None:
            self.raw_r = [q for q in getattr(self, "raw_r", []) if t - q[0] < 0.3] + [(t, np.asarray(raw_r, float))]
            pts = [q for q in self.raw_r if q[0] >= self.psr.touch_t + 0.1]
            if len(pts) >= 6 and pts[-1][0] - pts[0][0] >= 0.12:
                tt_ = np.array([q[0] for q in pts]) - t
                P_ = np.array([q[1] for q in pts])
                cx, cy = np.polyfit(tt_, P_[:, 0], 1), np.polyfit(tt_, P_[:, 1], 1)
                v_ = np.array([cx[0], cy[0]])
                if np.linalg.norm(v_) > 0.5:
                    self.rf = RollFilter(t, np.array([cx[1], cy[1]]), v_)
                    self.info["rf_own"] = round(t - self.psr.touch_t, 2)
        if self.rf is None:
            return None
        if raw_r is not None:
            self.rf.update(t, raw_r)
        self.rf.to(t)
        return self.rf.p.copy(), self.rf.v.copy()

    def control_rec(self, d, ball_r, raw_r=None, eyes=False):
        """出し手が蹴り終えて離れた後：受け手だけ動かす。"""
        t = float(d.time)
        if eyes:
            ball_r = self._rf_step(t, raw_r)
        self.rec.ball = ball_r
        self.rec.control(d)

    def touch(self, d, who):
        """who（"pass" か "shoot"）がボールに触れた。"""
        if who == "pass":
            self.psr.touched(d)
            if self.rec.planned is not None and self.rec.t_roll is None:
                self.rec.planned["t0"] = self.psr.touch_t
            self.rec.start_roll(float(d.time))
        elif self.psr.touch_t is not None:
            self.rec.touched(d)
