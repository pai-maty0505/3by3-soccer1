"""前の作品（biped-pass-shoot）のパスとシュート（pps.py）を、3 対 3 の試合のキックオフで使う（M0_FIX_ADD=ppsko。2026-12-23 ユーザー）。

- 置き方：キックオフを蹴る側のキッカー 2 体を、決まり（README 1.1 の「始めの置き方」：自分の側の真ん中から 1.5〜3.5 m、1 体目は横 +0.5〜+3 m、
  2 体目は −0.5〜−3 m）の範囲の中で、パスの形に置く。受け手は相手のゴールを向き、出し手はボールの RUN_BD 後ろで助走の線を向く。
  どちらが出し手かは、種の乱数で決める
- 始め：置いた直後から、出し手は走り込んで蹴り、受け手は走り出す（pps.PassPlay）。蹴らない側は、今までどおりボールから 2 m 離れて待つ
- 終わり：受け手が蹴った・パスが受け手に届かなかった・倒れた・ほかのロボットがボールに触れた・時間切れ。終わったら、清華大学の方策（試合の頭脳）に戻す
- ボールは 2 体それぞれの目で測る（--ball truth の時だけ正解）。相手のキーパーは目で見た相手から（いない側の隅を狙う）
"""
import os

import numpy as np

import pps
import scene

if "PPS_V_WAIT" not in os.environ:                       # キックオフの形の 2 体の試験（out/eval/pps_ko2_v105：44/48。0.9 は 34/48）で選んだ値
    pps.V_WAIT, pps.V_RUN0 = 1.05, round(1.3 * 1.05 / 1.2, 2)
KO_Y = tuple(float(x) for x in os.environ.get("PPS_KO_Y", "2.6,3.0").split(","))   # キックオフ：受け手を置く横の位置（m）
KO_DELAY = float(os.environ.get("PPS_KO_DELAY", 2.6))     # キックオフ：受け手はこの秒数だけ立って待ってから走り出す（2 体の試験 pps_ko4_c3：2.2 秒で成功 31/48・線を越えた 9/48）
KO_GO_COMMIT = os.environ.get("PPS_KO_GO_COMMIT", "0") == "1"   # キックオフ：受け手は、出し手が蹴る 1 歩を決めた時に走り出す（ボールが蹴られるまでセンターラインを
LINE_X = -0.15                                          # 越えない：README 1.1。2026-12-24 ユーザー）。記録：蹴られた時に胴がこれより前なら「越えた」
KO_RUN = float(os.environ.get("PPS_KO_RUN", 5.6))       # 受け手が受けるまでに走る道のりの見込み（出し手を置く向きを決めるだけ）
AIM_Y = float(os.environ.get("PPS_AIM_Y", 0.9))         # 相手のキーパーが見えた時に狙う、ゴールの真ん中からの横（キーパーのいない側）
T_MAX = 9.0                                             # 始めてからこれだけたったら終える
REC_AFTER, PSR_AFTER, MISS_AFTER = float(os.environ.get('PPS_REC_AFTER', 0.2)), 1.0, 1.5
BRAKE = os.environ.get('PPS_BRAKE', '0') == '1'          # 受け手は蹴った後、その場で足踏みする方策（pass12）で止まってから頭脳に戻す（走ったまま戻すと、ゴールエリアに入った：m0_ppsko1 15 回。ただし止まれずに、入った回数は m0_ppsko3 18・m0_ppsko4 38 に増えたので、ふつうは使わない）        # 受け手が蹴った後・出し手が蹴った後・パスが着くはずの時刻の後、これだけたったら試合の頭脳に戻す
SEEN_HOLD = 0.3
# ppsgk：キープを数え始めてからこの秒数までに始める・受け手の走り出す所（攻める向きを＋にした前後、横）・着いたとみなす距離（キーパー・受け手）
GK_T, GK_R0X, GK_R0Y, GK_TOL_P, GK_TOL_R = float(os.environ.get('PPS_GK_T', 5.0)), -1.8, 2.0, 0.45, float(os.environ.get('PPS_GK_TOL_R', 0.7))
GK_ROOM, GK_RX = 0.7, (-3.5, 0.3)                           # ボールが自分のゴールの線からこれより近いと始めない・受け手のいる前後の範囲（攻める向きを＋）
# ppsshot：ボールの速さの範囲（m/s）・自分の前後の範囲（攻める向きを＋）・ボールまでの距離の下限・相手のゴールへの向きのずれの上限（°）・
# 蹴る所のまわりに見えた相手がいない半径・蹴る 1 歩を決められないまま走る秒数の上限・終わった後に次を始めない秒数
SHOT_BALL_V, SHOT_X, SHOT_D_MIN, SHOT_YAW = (0.6, 3.5), (-2.0, 4.0), 1.2, float(os.environ.get('PPS_SHOT_YAW', 50.0))
SHOT_FREE, SHOT_T_RUN, SHOT_COOL = float(os.environ.get('PPS_SHOT_FREE', 1.0)), 2.5, 2.0
# ppsopen：始める時の形。ボールの速さの上限・ボールのまわりに見えた相手がいない半径・出し手からボールまでの距離・パスの来る向き（°）・
# 出し手の寄る向きとパスの向きのずれの上限（°）・受け手の向きのずれの上限（°）
OPEN_BALL_V, OPEN_FREE = 0.3, float(os.environ.get('PPS_OPEN_FREE', 2.5))
OPEN_BD, OPEN_PHI, OPEN_ALIGN, OPEN_REC_YAW = (2.5, 4.5), (15.0, 60.0), float(os.environ.get('PPS_OPEN_ALIGN', 20.0)), float(os.environ.get('PPS_OPEN_REC_YAW', 45.0))
# 形を作る時：ボールの前後の範囲（攻める向きを＋）・受ける所はボールよりこれだけ前・横・2 体の歩く道のりの合計の上限・着いたとみなす距離・待つ秒数
OPEN_KX, OPEN_MX, OPEN_MY, OPEN_COST, OPEN_TOL, OPEN_T = tuple(float(x) for x in os.environ.get('PPS_OPEN_KX', '-2.5,2.5').split(',')), 3.6, 1.6, float(os.environ.get('PPS_OPEN_COST', 9.0)), float(os.environ.get('PPS_OPEN_TOL', 0.5)), 12.0
VEER, VEER_WZ = os.environ.get('PPS_VEER', '0') == '1', 0.5   # 受け手は、蹴った後・蹴れなかった時に、遅く走りながら外へ回ってから頭脳に戻す（m0_ppsko5：回りきれずにエリアに入った回数が 45 に増えたので、ふつうは使わない）
BRAKE_X, BRAKE_T, DEEP_X0 = 3.0, 1.5, float(os.environ.get('PPS_DEEP_X0', 4.3))               # 止まってから戻すのは、受け手がこの x より奥にいる時・止まる時間・蹴る 1 歩を決めていない受け手を終える x
DEEP_X = 5.3                                             # 受け手がここより奥（相手のゴールエリアの線は 6.0）へ行ったら終える（m0_ppsko1：エリアに入った 15 回）
NETS = {}


def nets():
    if not NETS:
        NETS.update({"pass": pps.Net(pps.PRESET["run"]["net"]), "near": pps.Net("recv8"), "far": pps.Net("recv5"), "brake": pps.Net("pass12"),
                     "stand": pps.Net("pass12")})
    return NETS


def formation(team_dir, rng):
    """キックオフを蹴る側の 2 体の置き方：(出し手は 1 体目か, 出し手の位置, 向き, 受け手の位置, 向き, 速さの目標の見込み)。ボールは真ん中。"""
    first = bool(rng.integers(2))                                   # 出し手が 1 体目（横 +）か
    ys = -1.0 if first else 1.0                                     # 受け手の横の側（1 体目は +、2 体目は −）
    r = rng.uniform(3.2, 3.5)                                       # 受け手は横の端（±2.6〜3.0 m）から、相手のゴールの真ん中へ向かって斜めに走る
    y = ys * rng.uniform(*KO_Y)                                  # （まっすぐ前へ走る形は、パスが受け手の道と浅い角で交わり、2 体の試験で 16/48：pps_ko_v09）
    r0 = np.array([-team_dir * np.sqrt(r * r - y * y), y])
    r_yaw = float(np.arctan2(-r0[1], team_dir * scene.FIELD_X - r0[0]))
    K = np.zeros(2)
    left = pps.rot(-r_yaw, K - r0)[1] > 0                           # 出し手（ボールの側）が受け手の左：出し手は右足
    p0, yaw, vt0 = pps.stand_pose(K, r0 + pps.rot(r_yaw, np.array([KO_RUN, 0.0])), 1 if left else 0, pr=pps.PRESET["run"])
    return first, p0, yaw, r0, r_yaw, vt0


def try_open(team, mt, ref):
    """ppsopen：試合の流れの中のパスとシュート。止まったボールのそばに相手が見えない時、頭脳が 2 体をパスの形へ行かせ（出し手はボールの RUN_BD 後ろの
    助走の線の上、受け手は受ける所から KO_RUN 手前）、そろったら始める。試合の頭脳が命令を決めた後に、0.1 秒ごとに呼ぶ。始めた時は KickoffPlay を返す。
    位置は、ボールと相手は目で見たもの、味方は自分の体。"""
    d, t = mt.d, float(mt.d.time)
    st = getattr(team, "pps_set", None)
    if not hasattr(mt, "pps_why"):
        mt.pps_why = {}

    def no(why):                                                     # 記録：形を作り始めなかった理由（0.1 秒ごとの回数）
        if st is None:
            mt.pps_why[why] = mt.pps_why.get(why, 0) + 1
        return None

    def drop(why=None, cool=0.0):
        if st is not None and why is not None:
            mt.pps_log.append(dict(t=round(st["t0"], 2), team=team.team, kind="set", end=why, t_end=round(t, 2), geo=st["geo"]))
        team.pps_set, team.pps_cool = None, t + cool
        return None
    if team.pp is not None or ref.must_wait(team.team) or (ref.kickoff is not None and not ref.kick_touched) or ref.restart is not None \
            or ref.keep[team.team] is not None or t < getattr(team, "pps_cool", 0.0):
        no("ref")
        return drop("ref" if st is not None else None)
    K = team.ball(t, fresh=0.5)
    ks = [k for k in team.kickers if not k.fallen and k.mode in ("ts", "walk") and not getattr(k, "pps_on", False)]
    if K is None or len(ks) < 2:
        no("lost" if K is None else "mates")
        return drop("lost" if st is not None else None)
    seen = max(team.kickers + [team.keeper], key=lambda b: b.seen_t)
    bv = seen.ball_est(d)[1]
    if bv is None or np.hypot(*bv) > OPEN_BALL_V or any(np.hypot(*(o - K)) < OPEN_FREE for o in team.opps(t)):
        no("nov" if bv is None else ("rolling" if np.hypot(*bv) > OPEN_BALL_V else "opp_near"))
        return drop("moved" if st is not None else None, cool=1.0 if st is not None else 0.0)
    gx = team.dir * mt.FX
    if st is None or np.hypot(*(K - st["K"])) > 0.3:
        if st is not None:
            return drop("moved", cool=1.0)
        if not (OPEN_KX[0] <= K[0] * team.dir <= OPEN_KX[1]) or abs(K[1]) > 3.5:
            return no("ball_x" if abs(K[1]) <= 3.5 else "ball_y")
        psr = min(ks, key=lambda k: float(np.hypot(*(k.xy(d) - K))))
        rec = next(k for k in ks if k is not psr)
        best = None
        for ys in (1.0, -1.0):                                       # 受ける所：ボールより前、横は左右の 2 通り。2 体の歩く道のりが短いほうを選ぶ
            Mp = np.array([team.dir * min(K[0] * team.dir + OPEN_MX, 4.6), float(np.clip(K[1] + ys * OPEN_MY, -2.5, 2.5))])
            r_yaw = float(np.arctan2(-Mp[1], gx - Mp[0]))
            r0 = Mp - pps.rot(r_yaw, np.array([KO_RUN, 0.0]))
            left = pps.rot(-r_yaw, K - r0)[1] > 0
            p0, p_yaw, vt0 = pps.stand_pose(K, Mp, 1 if left else 0, pr=pps.PRESET["run"])
            if abs(r0[0]) > 6.3 or abs(r0[1]) > 3.9 or abs(p0[0]) > 6.3 or abs(p0[1]) > 3.9:
                continue
            cost = float(np.hypot(*(rec.xy(d) - r0)) + np.hypot(*(psr.xy(d) - p0)))
            if best is None or cost < best[0]:
                best = (cost, Mp, r_yaw, r0, p0, p_yaw, vt0)
        if best is None or best[0] > OPEN_COST:
            return no("nofit" if best is None else "far")
        _, Mp, r_yaw, r0, p0, p_yaw, vt0 = best
        st = team.pps_set = dict(t0=t, K=K.copy(), M=Mp, r_yaw=r_yaw, r0=r0, p0=p0, p_yaw=p_yaw, vt0=vt0, psr=psr, rec=rec,
                                 geo=dict(K=np.round(K, 2).tolist(), M=np.round(Mp, 2).tolist(), cost=round(best[0], 1)))
    psr, rec = st["psr"], st["rec"]
    if psr not in ks or rec not in ks:
        return drop("down", cool=2.0)
    if t - st["t0"] > OPEN_T:
        return drop("time", cool=5.0)
    ang = lambda x: abs((x + np.pi) % (2 * np.pi) - np.pi)  # noqa: E731
    pp, pr = psr.xy(d), rec.xy(d)
    u, a = st["M"] - K, K - pp
    ok_p = (np.hypot(*(pp - st["p0"])) < OPEN_TOL and OPEN_BD[0] <= np.hypot(*a) <= OPEN_BD[1]
            and np.degrees(ang(np.arctan2(a[1], a[0]) - np.arctan2(u[1], u[0]))) < OPEN_ALIGN and np.degrees(ang(psr.body.pose(d)[1] - st["p_yaw"])) < OPEN_REC_YAW)
    ok_r = np.hypot(*(pr - st["r0"])) < OPEN_TOL and np.degrees(ang(rec.body.pose(d)[1] - st["r_yaw"])) < OPEN_REC_YAW
    if ok_p and ok_r:
        team.pps_set = None
        for b in (psr, rec):
            b.hold_walk = False
        return KickoffPlay(mt, team, psr, rec, st["r_yaw"], st["vt0"], kind="open", geo=dict(st["geo"], t_set=round(t - st["t0"], 1)))
    face = lambda p, yaw: p + pps.rot(yaw, np.array([3.0, 0.0]))  # noqa: E731
    psr.cmd, psr.why = ("goto", st["p0"], face(st["p0"], st["p_yaw"])), "pps"
    rec.cmd, rec.why = ("goto", st["r0"], face(st["r0"], st["r_yaw"])), "pps"
    return None


def try_shot(team, mt, ref):
    """ppsshot：試合の流れの中で、転がっているボールを、前の作品の受け手（recv8）で走りながら相手のゴールへ蹴る。キッカーのうち、今の位置と向きから
    蹴れる 1 歩がある 1 体（ボールに触れている・倒れている・相手のゴールを向いていないものは除く）に始めさせる。0.1 秒ごとに呼ぶ。"""
    d, t = mt.d, float(mt.d.time)
    if team.pp is not None or ref.must_wait(team.team) or (ref.kickoff is not None and not ref.kick_touched) or t < getattr(team, "shot_cool", 0.0):
        return None
    gx = team.dir * mt.FX
    for k in team.kickers:
        if k.fallen or k.mode != "ts" or getattr(k, "pps_on", False):
            continue
        bp, bv = k.ball_est(d)
        if bp is None or t - k.seen_t > SEEN_HOLD or not (SHOT_BALL_V[0] <= np.hypot(*bv) <= SHOT_BALL_V[1]):
            continue
        p, yaw = k.body.pose(d)
        if not (SHOT_X[0] <= p[0] * team.dir <= SHOT_X[1]) or np.hypot(*(bp - p)) < SHOT_D_MIN:
            continue
        g_yaw = float(np.arctan2(-p[1], gx - p[0]))
        if abs((yaw - g_yaw + np.pi) % (2 * np.pi) - np.pi) > np.radians(SHOT_YAW):
            continue
        left = pps.rot(-g_yaw, bp - p)[1] > 0                         # ボールが左から来る：左足
        ag = pps.Agent(k.body, nets()["near"], 0 if left else 1, "shoot", goal=np.array([gx, 0.0]))
        pl = ag.shot_plan(t, p, yaw, bp, bv)
        if pl is None or pl[2][0] * team.dir > SHOT_X[1] + 0.8 or abs(pl[2][1]) > 3.8:
            continue
        if any(np.hypot(*(o - pl[2])) < SHOT_FREE for o in team.opps(t)):
            continue
        return ShotPlay(mt, team, k, ag, dict(v=round(pl[0], 2), t_mid=round(pl[1], 2), b=np.round(pl[2], 2).tolist(), bv=round(float(np.hypot(*bv)), 2),
                                              xy=np.round(p, 2).tolist()))
    return None


class ShotPlay:
    """ppsshot の 1 回：1 体が、転がっているボールを走りながら蹴る。終わったら試合の頭脳に戻す。"""

    def __init__(self, mt, team, bot, agent, geo):
        self.mt, self.team, self.b, self.ag = mt, team, bot, agent
        d = mt.d
        self.t0 = float(d.time)
        ag = agent
        ag.yaw0, ag.mode, ag.t_roll = bot.body.pose(d)[1], "run", self.t0 - 1.0
        self.n_t, self.t_next, self.rf, self.raw = len(mt.touches), None, None, []
        self.log = dict(t=round(self.t0, 2), team=team.team, rec=bot.pre, psr=None, kind="shot", geo=geo, passed=False)
        bot.pps_on = True
        bot.k.release()
        bot.body.engage()
        bot.mode, bot.t_mode = "pps", self.t0
        if bot.k.eyes is not None and not hasattr(bot, "raw_pos"):
            look_ = bot.k.eyes.look

            def look_raw(d_, look_=look_, b=bot):
                o_ = look_(d_)
                b.raw_pos = None if o_["pos"] is None else np.asarray(o_["pos"][:2], float).copy()
                return o_
            bot.k.eyes.look = look_raw

    def finish(self, why):
        b, mt = self.b, self.mt
        self.log.update(end=why, t_end=round(float(mt.d.time), 2), rec_touch=self.ag.touch_t is not None, info={}, commit=self.ag.log.get("commit_t"),
                        why=self.ag.log.get("wait_why"))
        mt.pps_log.append(self.log)
        if getattr(b, "pps_on", False):
            b.pps_on = False
            b.set_mode(mt.d, "ts")
            b.t_next = None
        self.team.pp = None
        self.team.shot_cool = float(mt.d.time) + SHOT_COOL

    def step(self):
        mt, d, ag, b = self.mt, self.mt.d, self.ag, self.b
        t = float(d.time)
        if d.xpos[b.k.trunk, 2] < mt.FALL_Z or d.xmat[b.k.trunk][8] < 0.3:
            self.log["fell"] = b.pre
            return self.finish("fell")
        for tt, pre, foot in mt.touches[self.n_t:]:
            if pre == b.pre:
                if ag.touch_t is None:
                    self.log.update(t_rec=round(tt, 2), rec_foot=bool(foot), rec_xy=np.round(mt.ball_xy(), 2).tolist(), bv0=round(float(np.hypot(*mt.bv_prev)), 2))
                ag.touched(d)
            elif ag.touch_t is None and tt > self.t0 + 0.05:
                self.n_t = len(mt.touches)
                return self.finish("other")
        self.n_t = len(mt.touches)
        if self.t_next is not None and t < self.t_next - 1e-9:
            return
        self.t_next = t + 0.02
        if ag.touch_t is not None and t >= ag.touch_t + REC_AFTER:
            return self.finish("shot")
        if ag.mode == "run" and t - self.t0 > SHOT_T_RUN:
            return self.finish("noplan")
        if ag.touch_t is None and ag.k_end is not None and t >= ag.k_end + 0.4:
            return self.finish("miss")
        if b.xy(d)[0] * self.team.dir > DEEP_X or t - self.t0 > 6.0:
            return self.finish("deep")
        p_, yaw_ = b.body.pose(d)
        b.raw_pos = None
        b.see(d, p_, yaw_, d.qpos[mt.bq:mt.bq + 3].copy())
        if b.k.eyes is None:
            ball = (d.qpos[mt.bq:mt.bq + 2].copy(), d.qvel[mt.bv:mt.bv + 2].copy())
        else:                                                        # 目：測りの並びから向きと速さを出して、転がりの式で見定める（パスの受け手と同じ）
            if b.raw_pos is not None:
                self.raw = [q for q in self.raw if t - q[0] < 0.3] + [(t, b.raw_pos)]
                if self.rf is None and len(self.raw) >= 6 and self.raw[-1][0] - self.raw[0][0] >= 0.12:
                    tt_ = np.array([q[0] for q in self.raw]) - t
                    P_ = np.array([q[1] for q in self.raw])
                    cx, cy = np.polyfit(tt_, P_[:, 0], 1), np.polyfit(tt_, P_[:, 1], 1)
                    self.rf = pps.RollFilter(t, np.array([cx[1], cy[1]]), np.array([cx[0], cy[0]]))
                elif self.rf is not None:
                    self.rf.update(t, b.raw_pos)
            if self.rf is not None:
                self.rf.to(t)
                ball = (self.rf.p.copy(), self.rf.v.copy())
            else:
                x_, v_ = b.ball_est(d)
                ball = None if x_ is None else (x_, v_)
        if ball is not None and ag.touch_t is None and np.hypot(*ball[1]) < 0.2 and ag.mode == "run":
            return self.finish("stopped")
        ag.ball = ball
        ag.control(d)


def try_gk(team, mt, ref):
    """ppsgk：キーパーがボールをキープしている間（相手は 2 m 以内に入れない。最長 8 秒）に、守りから攻めへの長いパスを始める。キーパーは
    ボールの後ろの蹴る所へ寄り（止まって蹴る pass12）、そろった時に、自分の側にいて相手のゴールの方を向いているキッカーが受け手になって走り出す。
    受け手を走り出す所へ歩かせることはしない（試合の「行って待つ」は、後ろの点へ歩けずに立ったままになった：m0_ppsgk1）。0.1 秒ごとに呼ぶ。"""
    d, t = mt.d, float(mt.d.time)
    t_keep = ref.keep[team.team]
    kp = team.keeper
    st = getattr(team, "gk_set", None)
    if not hasattr(mt, "pps_why"):
        mt.pps_why = {}

    def drop(why):
        if st is not None:
            mt.pps_log.append(dict(t=round(st["t0"], 2), team=team.team, kind="gkset", end=why, t_end=round(t, 2), geo=st["geo"]))
        elif why is not None and t_keep is not None:
            mt.pps_why["gk_" + why] = mt.pps_why.get("gk_" + why, 0) + 1
        team.gk_set = None
        return None
    if team.pp is not None:
        return None
    if t_keep is None:
        return drop("nokeep" if st is not None else None)
    K = team.ball(t, fresh=0.5)
    if K is None or kp.fallen or kp.mode not in ("walk", "ts") or t - t_keep > GK_T:
        return drop("lost" if K is None else ("keeper" if kp.fallen or kp.mode not in ("walk", "ts") else "time"))
    gx = team.dir * mt.FX
    if (K[0] + gx) * team.dir < GK_ROOM:                             # ボールが自分のゴールの線に近すぎて、キーパーが後ろに立てない
        return drop("noroom")
    ang = lambda x: abs((x + np.pi) % (2 * np.pi) - np.pi)  # noqa: E731
    best = None
    for k in team.kickers:                                           # 受け手：自分の側にいて、相手のゴールの方を向いているキッカー
        if k.fallen or k.mode not in ("ts", "walk") or getattr(k, "pps_on", False):
            continue
        pr, yr = k.body.pose(d)
        if not (GK_RX[0] <= pr[0] * team.dir <= GK_RX[1]) or abs(pr[1]) > 3.3:
            continue
        r_yaw = float(np.arctan2(-pr[1], gx - pr[0]))
        if np.degrees(ang(yr - r_yaw)) > OPEN_REC_YAW or any(np.hypot(*(o - pr)) < 1.0 for o in team.opps(t)):
            continue
        c = abs(pr[0] * team.dir + 1.5)
        if best is None or c < best[0]:
            best = (c, k, pr, r_yaw)
    if best is None:
        return drop("norec")
    _, rec, pr, r_yaw = best
    Mp = pr + pps.rot(r_yaw, np.array([KO_RUN, 0.0]))
    left = pps.rot(-r_yaw, K - pr)[1] > 0
    p0, p_yaw, vt0 = pps.stand_pose(K, Mp, 1 if left else 0, T=2.6, pr=pps.PRESET["stand"])
    if st is None or np.hypot(*(K - st["K"])) > 0.3:
        if st is not None:
            return drop("moved")
        st = team.gk_set = dict(t0=t, K=K.copy(), geo=dict(K=np.round(K, 2).tolist()))
    pk, yk = kp.body.pose(d)
    relb = pps.rot(-yk, K - pk)
    ok_p = kp.mode == "walk" and np.hypot(*(pk - p0)) < GK_TOL_P and np.degrees(ang(yk - p_yaw)) < 40.0 and relb[0] > 0.2
    st["geo"]["last"] = (bool(ok_p), round(float(np.hypot(*(pk - p0))), 2), round(float(np.degrees(ang(yk - p_yaw)))), kp.mode, rec.pre, np.round(pr, 1).tolist())
    if ok_p:
        team.gk_set = None
        return KickoffPlay(mt, team, kp, rec, r_yaw, vt0, kind="gk", geo=dict(st["geo"], t_set=round(t - st["t0"], 1), t_keep=round(t - t_keep, 1)),
                           preset="stand")
    kp.cmd, kp.why = ("goto", p0, p0 + pps.rot(p_yaw, np.array([3.0, 0.0]))), "pps"
    return None


class KickoffPlay:
    def __init__(self, mt, team, psr, rec, r_yaw, vt0, kind="ko", geo=None, preset="run"):
        self.mt, self.team, self.psr_b, self.rec_b = mt, team, psr, rec
        d = mt.d
        self.t0 = float(d.time)
        self.play = pps.PassPlay(psr.body, rec.body, dict(nets(), **{"pass": nets()["stand"]}) if preset == "stand" else nets(), goal=(team.dir * mt.FX, 0.0), ball_xy=mt.ball_xy(), r_yaw=r_yaw,
                                 phase0=float(mt.rng.uniform(0, 1)), t_kick=0.0, vt0=vt0, preset=preset,
                                 rec_delay=KO_DELAY if kind == "ko" else 0.0)
        if kind == "ko":
            self.play.go_commit = KO_GO_COMMIT
            p_, yaw_ = rec.body.pose(d)
            rec.walker.reset()
            rec.walker.target = np.array([p_[0], p_[1], yaw_])       # 走り出すまでは、keeper1 でその場に立つ
        self.play.early = kind == "gk"                               # 長いパス：着く速さが範囲に入る、いちばん早い 1 歩（pps_gk3_e1）
        self.n_t = len(mt.touches)
        self.t_brake = None
        self.t_next = None
        self.end = None
        self.log = dict(t=round(self.t0, 2), team=team.team, psr=psr.pre, rec=rec.pre, kind=kind, geo=geo)
        for b in (psr, rec):
            b.pps_on = True
            if b.mode == "ts":                                       # 試合の流れの中：清華大学の方策から、体の強さを替えて受け取る
                b.k.release()
                b.body.engage()
            b.mode, b.t_mode = "pps", self.t0                       # 体の強さは、置いた時の keeper1 と同じ（OwnBody）
            if b.k.eyes is not None and not hasattr(b, "raw_pos"):  # 目で測ったそのままの位置も取っておく
                look_ = b.k.eyes.look

                def look_raw(d_, look_=look_, b=b):
                    o_ = look_(d_)
                    b.raw_pos = None if o_["pos"] is None else np.asarray(o_["pos"][:2], float).copy()
                    return o_
                b.k.eyes.look = look_raw

    def veer_wz(self):
        """受け手が相手のゴールから離れる時の回る向き：今いる側（横）の外へ。"""
        y = float(self.rec_b.xy(self.mt.d)[1])
        return VEER_WZ * (1.0 if y >= 0 else -1.0) * self.team.dir

    def release(self, b):
        if getattr(b, "pps_on", False):
            b.pps_on = False
            b.hold_walk = False
            if b.role == "keeper":                                   # キーパー（止まって蹴った）は、keeper1 でその場に立つ
                b.mode = "pps_end"
                b.set_mode(self.mt.d, "walk")
                b.t_next = None
                return
            b.set_mode(self.mt.d, "ts")                             # 走っているので、清華大学の方策に渡す（keeper1 は走っている体を受け取れない）
            b.t_next = None

    def finish(self, why):
        if ((BRAKE or VEER) and self.end is None and why in ("deep", "miss", "other", "shot", "time") and self.play.rec is not None and self.rec_b.pps_on
                and self.rec_b.xy(self.mt.d)[0] * self.team.dir > BRAKE_X and self.t_brake is None):
            self.t_brake, self.why_brake = float(self.mt.d.time), why   # 受け手が相手のゴールの近くを走っている：止まってから頭脳に戻す
            rec = self.play.rec
            rec.mode = "after"
            if BRAKE:
                rec.brake_net = nets()["brake"]
            else:
                rec.veer = self.veer_wz()
            self.release(self.psr_b)
            return
        if self.end is None:
            self.end = why
            pl = self.play
            self.log.update(end=why, t_end=round(float(self.mt.d.time), 2), passed=pl.psr is not None and pl.psr.touch_t is not None,
                            rec_touch=pl.rec is not None and pl.rec.touch_t is not None, info=pl.info)
            self.mt.pps_log.append(self.log)
        for b in (self.psr_b, self.rec_b):
            self.release(b)
        self.team.pp = None

    def step(self):
        mt, d, pl = self.mt, self.mt.d, self.play
        t = float(d.time)
        for b in (self.psr_b, self.rec_b):
            if getattr(b, "pps_on", False) and (d.xpos[b.k.trunk, 2] < mt.FALL_Z or d.xmat[b.k.trunk][8] < 0.3):
                self.log["fell"] = b.pre
                return self.finish("fell")
        for tt, pre, foot in ([] if self.t_brake is not None else mt.touches[self.n_t:]):
            if pre == self.psr_b.pre and pl.psr is not None:
                if pl.psr.touch_t is None:
                    self.log["t_pass"] = round(tt, 2)
                    self.log["rec_x_pass"] = round(float(self.rec_b.xy(d)[0] * self.team.dir), 2)   # 記録：蹴られた時の受け手の前後の位置（＋が相手の側）
                pl.touch(d, "pass")
            elif pre == self.rec_b.pre and pl.rec is not None and pl.psr.touch_t is not None:
                if pl.rec.touch_t is None:
                    self.log.update(t_rec=round(tt, 2), rec_foot=bool(foot), rec_xy=np.round(mt.ball_xy(), 2).tolist())
                pl.touch(d, "shoot")
            else:
                self.n_t = len(mt.touches)
                return self.finish("other" if pre not in (self.psr_b.pre, self.rec_b.pre) else "early")
        self.n_t = len(mt.touches)
        if self.t_next is not None and t < self.t_next - 1e-9:
            return
        self.t_next = t + 0.02
        psr, rec = pl.psr, pl.rec
        if self.t_brake is not None:                                 # 止まる途中：受け手だけ動かす
            if t >= self.t_brake + BRAKE_T:
                self.t_brake = -1e9
                return self.finish(self.why_brake)
            p_, yaw_ = self.rec_b.body.pose(d)
            self.rec_b.see(d, p_, yaw_, d.qpos[mt.bq:mt.bq + 3].copy())
            rec.ball = None
            rec.control(d)
            return
        if psr is not None:
            if BRAKE and rec.touch_t is not None:
                rec.brake_net = nets()["brake"]
            if VEER and rec.touch_t is not None and getattr(rec, "veer", None) is None and t >= rec.touch_t + 0.3:
                rec.veer = self.veer_wz()
            if rec.touch_t is not None and t >= rec.touch_t + REC_AFTER:
                return self.finish("shot")
            if psr.touch_t is not None and t >= psr.touch_t + PSR_AFTER:
                self.release(self.psr_b)
            if psr.touch_t is not None and rec.touch_t is None and t >= psr.touch_t + pl.plan.get("T", 2.5) + MISS_AFTER:
                return self.finish("miss")
            if psr.touch_t is None and psr.k_end is not None and t >= psr.k_end + 1.0:
                return self.finish("nokick")
        xr_ = self.rec_b.xy(d)[0] * self.team.dir
        if rec is not None and rec.touch_t is None and (xr_ > DEEP_X or (xr_ > DEEP_X0 and rec.mode != "kick")):
            return self.finish("deep")                               # 受け手が相手のゴールエリアに近づいた：蹴っていなくても終える
        if t - self.t0 > T_MAX:
            return self.finish("time")
        ball3 = d.qpos[mt.bq:mt.bq + 3].copy()
        est, raw = [], []
        for b in (self.psr_b, self.rec_b):
            p_, yaw_ = b.body.pose(d)
            b.raw_pos = None
            b.see(d, p_, yaw_, ball3)                                # 目は動かし続ける（頭脳のための記録も）
            if b.k.eyes is None:                                     # 正解（調べるためだけ）
                est.append((ball3[:2].copy(), d.qvel[mt.bv:mt.bv + 2].copy()))
            else:
                x_, v_ = b.ball_est(d)
                est.append(None if x_ is None or t - b.seen_t > SEEN_HOLD else (x_, v_))
            raw.append(b.raw_pos)
        eyes = self.rec_b.k.eyes is not None
        if rec is not None and rec.mode in ("wait", "run") and AIM_Y > 0:   # 受け手：相手のキーパー（ゴールの前に見えた相手）のいない側の隅を狙う
            gx = self.team.dir * mt.FX
            ks = [o for o in self.team.opps(t) if abs(o[0] - gx) < 1.5 and abs(o[1]) < 1.6]
            if ks:
                ky = float(min(ks, key=lambda o: abs(o[0] - gx))[1])
                if abs(ky) > 0.1 or rec.goal[1] == 0.0:
                    rec.goal = np.array([gx, -AIM_Y if ky >= 0 else AIM_Y])
        if pl.t_go is not None and t < pl.t_go - 1e-9 or (pl.t_go is None and pl.go_commit):
            self.rec_b.walker.step(d)                                # 受け手は、走り出すまで立って待つ
        if self.psr_b.pps_on:
            pl.control(d, est[0], est[1], raw[0], raw[1], eyes=eyes)
        else:                                                        # 出し手は試合の頭脳に戻った：受け手だけ動かす
            pl.control_rec(d, est[1], raw[1], eyes=eyes)
