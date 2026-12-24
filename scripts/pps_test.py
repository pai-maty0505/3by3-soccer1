"""前の作品（biped-pass-shoot）の出し手 pass12 と受け手 recv8・recv5 を、3 対 3 の場（14 m × 9 m、ゴールの幅 2.6 m）で試す（pps.py）。
相手なしの 2 体：青のキッカー 2 体のうち 1 体が止まったボールを味方の走る先へパスし、もう 1 体が走りながらそれを蹴って赤のゴールへ入れる。
試合（match3v3.py）の場・体・ボール・審判の記録をそのまま使い、ほかの 4 体は遠くに立たせる（頭脳は止める）。

  ../.venv/bin/python pps_test.py --seeds 1 48 --name pps_a1
  ../.venv/bin/python pps_test.py --name pps_a1 --merge

場面（種ごとに決まる）：受け手は自分の側（x −5.5〜−4.5）から赤のゴール（+x）へ走り出す。ボールは受け手の横 2〜3.5 m・前 1〜6 m に止まっていて、
出し手はそのすぐ後ろに立つ。出し手は T_KICK 秒より後に蹴る。--keeper 1 で、赤のキーパーをゴールの前に立たせる（頭脳は止めたまま、動かない）。
成功：出し手の足 → 受け手の足の順に触れ、板にもほかのロボットにも当たらずに、青の点になる。2 体とも倒れない。
ボールの位置と速さは、--ball truth（調べるためだけ）は正解、eyes は受け手・出し手それぞれの目（試合と同じ測り方）。
"""
import argparse
import json

import numpy as np

import match3v3 as M
import pps
import scene
import tsinghua

T_MAX, T_KICK = 14.0, float(__import__("os").environ.get("PPS_T_KICK", 3.8))
OLD_POSE = __import__("os").environ.get("PPS_OLD_POSE", "0") == "1"
SEEN_HOLD = 0.3
SCN = __import__("os").environ.get("PPS_SCN", "")
KO_Y = tuple(float(x) for x in __import__("os").environ.get("PPS_KO_Y", "2.6,3.0").split(","))   # キックオフの形 2：受け手の横の位置（m）
LINE_X = -0.15                                                   # キックオフの形：出し手が蹴った時、受け手の胴はこれより手前（体の厚みの分、センターラインの手前）
GK_RUN = float(__import__("os").environ.get("PPS_GK_RUN", 5.6))
REC_DELAY = float(__import__("os").environ.get("PPS_REC_DELAY", 0.0))   # 受け手が走り出すのを遅らせる秒数（受ける所を手前にする）
DIR_KIND, DIR_RUN = __import__("os").environ.get("PPS_DIR", "side"), float(__import__("os").environ.get("PPS_DIR_RUN", 5.8))
KO_RUN = float(__import__("os").environ.get("PPS_KO_RUN", 5.5))    # キックオフの形：受け手が受けるまでに走る道のりの見込み（出し手を置く向きを決めるだけ）
KO_OPP = __import__("os").environ.get("PPS_KO_OPP", "0") == "1"   # キックオフの形：赤のキッカー 2 体を、待つ所に立たせる（動かない）
AIM_CORNER = float(__import__("os").environ.get("PPS_AIM_Y", 0.9))   # 赤のキーパーがいる時に狙う、ゴールの真ん中からの横（m。ゴールの半分の幅は 1.3）
NARROW = __import__("os").environ.get("PPS_NARROW", "0") == "1"
SCN_RUN = __import__("os").environ.get("PPS_SCN_RUN", "0") == "1"
PARK = {"b_": (-6.3, 4.0), "d_": (-6.3, -4.0), "f_": (6.3, 4.0)}


def scenario(seed, preset="stand"):
    rng = np.random.default_rng(2000 + seed)
    if SCN == "gk":                                                 # 守りから攻めへの長いパス：ボールは自分のゴールの前（キーパーが止めた後の所）。受け手は真ん中あたりの
        sg = 1.0 if seed % 2 else -1.0                              # 横から、相手のゴールの真ん中へ向かって走る（最終目標の「守備の選手 → 前の味方 → シュート」）
        K = np.array([-M.FX + rng.uniform(0.8, 2.0), sg * rng.uniform(0.0, 1.5)])
        r0 = np.array([rng.uniform(-2.5, -1.0), -sg * rng.uniform(1.0, 2.8)])
        r_yaw = float(np.arctan2(-r0[1], M.FX - r0[0]))
        Mp = r0 + pps.rot(r_yaw, np.array([GK_RUN, 0.0]))
        left = pps.rot(-r_yaw, K - r0)[1] > 0
        p0, yaw, vt0 = pps.stand_pose(K, Mp, 1 if left else 0, T=2.6, pr=pps.PRESET[preset])
        return dict(r0=r0, K=K, p0=p0, p_yaw=yaw, phase0=float(rng.uniform(0, 1)), vt0=vt0, r_yaw=r_yaw)
    if SCN == "dir":                                                # パスの来る向き（受け手の走る向きから測る）：後ろから・横から・前から。左右は種の奇数・偶数
        lo, hi = dict(behind=(15, 40), side=(70, 110), front=(120, 150))[DIR_KIND]   # （2026-12-23 ユーザー：左右で、後ろから、横から、前からやってみる）
        sg = 1.0 if seed % 2 else -1.0                              # ＋：受け手の左から来る
        while True:
            Mp = np.array([rng.uniform(1.5, 3.5), -sg * rng.uniform(0.0, 2.5)])     # 受ける所の見込み
            th = float(np.arctan2(-Mp[1], M.FX - Mp[0]))            # 受け手は、相手のゴールの真ん中へ向かって走る
            r0 = Mp - pps.rot(th, np.array([DIR_RUN, 0.0]))
            phi = np.radians(rng.uniform(lo, hi))
            u = pps.rot(th - sg * phi, np.array([1.0, 0.0]))        # ボールの進む向き（左から来るボールは右へ進む）
            K = Mp - rng.uniform(3.0, 5.0) * u
            p0, yaw, vt0 = pps.stand_pose(K, Mp, 1 if sg > 0 else 0, pr=pps.PRESET[preset])
            if all(abs(q[0]) < 6.4 and abs(q[1]) < 3.9 for q in (r0, K, p0)):
                return dict(r0=r0, K=K, p0=p0, p_yaw=yaw, phase0=float(rng.uniform(0, 1)), vt0=vt0, r_yaw=th, phi=float(np.degrees(phi)), left=sg)
    if SCN == "ko2":                                                # キックオフの形 2：受け手は横の端（±2.6〜3.0 m）から、相手のゴールの真ん中へ向かって斜めに走る
        sg = 1.0 if rng.random() < 0.5 else -1.0                    # （まっすぐ前へ走る形 ko は、パスが受け手の道と浅い角で交わり、16/48 だった）
        r_, y_ = rng.uniform(3.2, 3.5), -sg * rng.uniform(*KO_Y)
        r0 = np.array([-np.sqrt(r_ * r_ - y_ * y_), y_])
        r_yaw = float(np.arctan2(-r0[1], M.FX - r0[0]))
        K = np.zeros(2)
        p0, yaw, vt0 = pps.stand_pose(K, r0 + pps.rot(r_yaw, np.array([KO_RUN, 0.0])), 1 if sg > 0 else 0, pr=pps.PRESET[preset])
        return dict(r0=r0, K=K, p0=p0, p_yaw=yaw, phase0=float(rng.uniform(0, 1)), vt0=vt0, r_yaw=r_yaw)
    if SCN == "ko":                                                 # キックオフの形：ボールは真ん中。受け手は自分の側（エリアの外）の横から走り出す。出し手はボールの後ろから走り込む
        sg = 1.0 if rng.random() < 0.5 else -1.0
        r0 = np.array([rng.uniform(-3.3, -2.7), -sg * rng.uniform(1.0, 2.2)])
        K = np.zeros(2)
        p0, yaw, vt0 = pps.stand_pose(K, r0 + np.array([KO_RUN, 0.0]), 1 if sg > 0 else 0, pr=pps.PRESET[preset])
        opp = [np.array([np.sqrt(max(r_ ** 2 - y_ ** 2, 0.25)), y_ * s_]) for r_, y_, s_ in
               ((rng.uniform(2.0, 3.5), rng.uniform(0.5, 3.0), 1), (rng.uniform(2.0, 3.5), rng.uniform(0.5, 3.0), -1))]   # 赤のキッカーの待つ所（Match.place と同じ決め方で、2 m より遠く）
        return dict(r0=r0, K=K, p0=p0, p_yaw=yaw, phase0=float(rng.uniform(0, 1)), vt0=vt0, opp=np.array(opp))
    if preset == "run" or SCN_RUN:                                  # 走りながら蹴る出し手：ボールの RUN_BD 後ろから走り出すので、その所が場の中に入る場面だけを選ぶ
        while True:
            r0 = np.array([rng.uniform(-5.5, -4.5), rng.uniform(-2.5, 2.5)])
            s, xk = rng.uniform(2.0, 3.5), rng.uniform(1.0, 6.0)
            sg = 1.0 if rng.random() < 0.5 else -1.0
            if NARROW:                                              # 受け手は真ん中寄り（横 ±1.2 m）を走る（広いと、受け手が横 2 m からゴールを狙うことになる）
                r0[1], s = rng.uniform(-1.2, 1.2), rng.uniform(1.5, 2.8)
            K = r0 + np.array([xk, sg * s])
            p0, yaw, vt0 = pps.stand_pose(K, r0 + np.array([7.5, 0.0]), 1 if sg > 0 else 0, pr=pps.PRESET["run"])
            if abs(K[1]) < 3.8 and abs(p0[1]) < 3.9 and abs(p0[0]) < 6.3:
                if preset != "run":                                 # 比べるため：同じ場面で、止まって蹴る出し手（PPS_SCN_RUN=1）
                    p0, yaw, vt0 = pps.stand_pose(K, r0 + np.array([7.5, 0.0]), 1 if sg > 0 else 0, pr=pps.PRESET[preset])
                return dict(r0=r0, K=K, p0=p0, p_yaw=yaw, phase0=float(rng.uniform(0, 1)), vt0=vt0)
    r0 = np.array([rng.uniform(-5.5, -4.5), rng.uniform(-1.5, 1.5)])
    s, xk = rng.uniform(2.0, 3.5), rng.uniform(1.0, 6.0)
    sg = 1.0 if rng.random() < 0.5 else -1.0
    if abs(r0[1] + sg * s) > 3.8:
        sg = -sg
    K = r0 + np.array([xk, sg * s])
    m_est = r0 + np.array([7.5, 0.0])                              # 受け手が受ける所の見込み（出し手を置く向きを決めるだけ）
    side = 1 if sg > 0 else 0                                       # 出し手が受け手の左（+y）なら右足
    if OLD_POSE:                                                    # 前の置き方（pps_a1）：狙う向きにまっすぐ、蹴る足の線をボールに合わせる
        u = (m_est - K) / np.linalg.norm(m_est - K)
        n_left = np.array([-u[1], u[0]])
        p0 = K - pps.PASS_STAND_X * u + n_left * pps.FOOT_Y * (1.0 if side == 1 else -1.0)
        return dict(r0=r0, K=K, p0=p0, p_yaw=float(np.arctan2(u[1], u[0])), phase0=float(rng.uniform(0, 1)), vt0=pps.vt_for(3.0))
    p0, yaw, vt0 = pps.stand_pose(K, m_est, side, pr=pps.PRESET[preset])                   # 横へ寄ったり回ったりしなくてよい所に置く（2026-12-23 に言われた：出し手の横ステップ）
    return dict(r0=r0, K=K, p0=p0, p_yaw=yaw, phase0=float(rng.uniform(0, 1)), vt0=vt0)


def trial(seed, model, kmodel, ball_mode, keeper, video=None, preset="stand"):
    scn = scenario(seed, preset)
    M.SECONDS = T_MAX
    mt = M.Match(seed, model, ball_mode, kmodel, None, None)
    d = mt.d
    psr_b, rec_b = mt.bots[""], mt.bots["c_"]
    nets = dict(**{"pass": pps.Net(pps.PRESET[preset]["net"])}, near=pps.Net("recv8"), far=pps.Net("recv5"))
    play = pps.PassPlay(psr_b.body, rec_b.body, nets, goal=(M.FX, 0.0), ball_xy=scn["K"], r_yaw=float(scn.get("r_yaw", 0.0)), phase0=scn["phase0"], t_kick=T_KICK, vt0=scn["vt0"], preset=preset, rec_delay=REC_DELAY)
    st = dict(setup=False, n_t=0, wall=False, v_pass=None, other=False)
    for tm in mt.teams.values():
        tm.think = lambda d_, ref: None
    rec_step = rec_b.step
    psr_b.step = lambda d_, b3: None
    rec_b.step = (lambda d_, b3: rec_step(d_, b3) if play.t_go is None or d_.time < play.t_go - 1e-9 else None) if (REC_DELAY > 0 or pps.GO_COMMIT) else psr_b.step   # 走り出すまでは、試合と同じく keeper1 で立つ
    vid = None
    if video:
        import video_match3v3
        vid = video_match3v3.Video(video, seed)

    def put(b, xy, yaw=None):
        q = b.k.tq
        d.qpos[q:q + 2] = xy
        if yaw is not None:
            d.qpos[q + 3:q + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]

    def cb(mt):
        t = float(d.time)
        if mt.goals:
            M.SECONDS = t
            return
        if not st["setup"]:
            st["setup"] = True
            d.qpos[mt.bq:mt.bq + 2], d.qvel[mt.bv:mt.bv + 2] = scn["K"], 0.0
            put(psr_b, scn["p0"], scn["p_yaw"]); put(rec_b, scn["r0"], float(scn.get("r_yaw", 0.0)))
            for pre, xy in PARK.items():
                if pre != "f_" or not keeper:
                    put(mt.bots[pre], xy)
            if KO_OPP and "opp" in scn:
                for pre, xy in zip(("b_", "d_"), scn["opp"]):
                    put(mt.bots[pre], xy, float(np.arctan2(-xy[1], -xy[0])))
            mt.ref.kickoff, mt.ref.kick_touched = None, True
            if keeper and AIM_CORNER > 0:                           # 受け手は、赤のキーパーのいない側の隅を狙う（キーパーの位置はこの試験では正解。試合では目で見た相手）
                ky = float(mt.bots["f_"].xy(d)[1])
                play.goal = np.array([M.FX, -AIM_CORNER if ky >= 0 else AIM_CORNER])
            return
        for tt, pre, foot in mt.touches[st["n_t"]:]:
            if pre == "":
                play.touch(d, "pass")
                st.setdefault("t_pass", tt)
            elif pre == "c_":
                if "rec" not in st:
                    st["rec"] = dict(t=round(tt, 2), foot=bool(foot), bv=round(float(np.hypot(*mt.bv_prev)), 2), xy=np.round(mt.ball_xy(), 2).tolist())
                play.touch(d, "shoot")
            else:
                st["other"] = True
        st["n_t"] = len(mt.touches)
        st["wall"] = st["wall"] or mt.ball_wall
        if "t_pass" in st and "rec_x_pass" not in st:                # 記録：出し手が蹴った時の、受け手の前後の位置（キックオフ：センターラインを越えていないか）
            st["rec_x_pass"] = round(float(rec_b.xy(d)[0]), 2)
        if "t_pass" in st and st["v_pass"] is None and t >= st["t_pass"] + 0.25:
            st["v_pass"] = round(mt.ball_speed(), 2)
        if "t_pass" not in st:                                      # 記録：出し手が蹴るまでの、胴の位置と向きの動き
            p_, y_ = psr_b.body.pose(d)
            st.setdefault("ptr", []).append((p_[0], p_[1], y_))
        if ball_mode == "truth":
            ball = (d.qpos[mt.bq:mt.bq + 2].copy(), d.qvel[mt.bv:mt.bv + 2].copy())
            play.control(d, ball, ball)
        else:
            est, raw = [], []
            for b_ in (psr_b, rec_b):
                p_, yaw_ = b_.body.pose(d)
                if not hasattr(b_, "raw_pos"):                      # 目で測ったそのままの位置も取っておく
                    look_ = b_.k.eyes.look

                    def look_raw(d_, look_=look_, b_=b_):
                        o_ = look_(d_)
                        b_.raw_pos = None if o_["pos"] is None else np.asarray(o_["pos"][:2], float).copy()
                        return o_
                    b_.k.eyes.look = look_raw
                b_.raw_pos = None
                b_.see(d, p_, yaw_, d.qpos[mt.bq:mt.bq + 3].copy())
                raw.append(b_.raw_pos)
                x_, v_ = b_.ball_est(d)
                est.append(None if x_ is None or t - b_.seen_t > SEEN_HOLD else (x_, v_))   # 見えなくなって SEEN_HOLD 秒より後は「測れていない」
                if x_ is not None:
                    e_ = float(np.hypot(*(x_ - d.qpos[mt.bq:mt.bq + 2])))
                    st.setdefault("eye_err", {}).setdefault(b_.pre, []).append(e_)
            play.control(d, est[0], est[1], raw[0], raw[1], eyes=True)
            if play.rf is not None and "rec" not in st:
                st.setdefault("rf_err", []).append(float(np.hypot(*(play.rf.p - d.qpos[mt.bq:mt.bq + 2]))))
        if vid is not None:
            vid.frame(mt)

    r = mt.run(cb)
    if vid is not None:
        vid.close()
    fell = [f["who"] for f in r["falls"] if f["who"] in ("", "c_")] if r["falls"] and "who" in r["falls"][0] else len(r["falls"])
    goal = bool(r["goals"]) and r["goals"][0]["team"] == M.BLUE
    ok = goal and "rec" in st and st["rec"]["foot"] and not st["wall"] and not st["other"]
    ptr = np.array(st.get("ptr", [(0, 0, 0)]))
    sm = np.array([ptr[max(i - 14, 0):i + 14].mean(0) for i in range(len(ptr))])     # 足踏みの 1 周期（0.56 秒）でならす
    mv = dict(path=round(float(np.sum(np.hypot(*np.diff(sm[:, :2], axis=0).T))), 3), net=round(float(np.hypot(*(sm[-1, :2] - sm[0, :2]))), 3),
              yaw_path=round(float(np.degrees(np.sum(np.abs(np.diff(np.unwrap(sm[:, 2])))))), 1),
              yaw_net=round(float(np.degrees(abs(np.unwrap(sm[:, 2])[-1] - sm[0, 2]))), 1))
    pv = [v for tt, v in play.psr.hist if st.get("t_pass") and st["t_pass"] - 1.0 <= tt <= st["t_pass"]]
    if SCN.startswith("ko") and st.get("rec_x_pass") is not None and st["rec_x_pass"] > LINE_X:
        ok = False                                                  # キックオフの形：受け手が、パスの前にセンターラインを越えたら失敗（2026-12-24 ユーザー）
    return dict(seed=seed, ok=bool(ok), rec_x_pass=st.get("rec_x_pass"), psr_move=mv, psr_v=round(float(np.mean(pv)), 2) if pv else None, goal=goal, t_goal=r["goals"][0]["t"] if r["goals"] else None, t_pass=st.get("t_pass"), v_pass=st["v_pass"],
                rec=st.get("rec"), wall=bool(st["wall"]), other=st["other"], fell=fell, info=play.info, psr_log=play.psr.log, rec_log=play.rec.log,
                rf_err=[round(float(np.median(st['rf_err'])), 3), round(float(np.max(st['rf_err'])), 2)] if st.get('rf_err') else None, eye_err={k: [round(float(np.median(v)), 3), round(float(np.max(v)), 2), len(v)] for k, v in st.get('eye_err', {}).items()}, psr_mode=play.psr.mode, rec_mode=play.rec.mode, scn={k: np.round(v, 2).tolist() for k, v in scn.items()}, psr_xy0=np.round(scn["p0"], 2).tolist())


def merge(name):
    dd = scene.ROOT / "out" / "eval" / name
    rs = [r for f in sorted(dd.glob("pp_*.json")) for r in json.load(open(f))]
    n = len(rs)
    passed = [r for r in rs if r["t_pass"] is not None]
    got = [r for r in rs if r["rec"] is not None]
    lines = [f"# {name}", "", f"前の作品の出し手と受け手を 3 対 3 の場で試す（pps_test.py）。{n} 場面", "", "| 数えたもの | 値 |", "|---|---|",
             f"| **成功（パス → 受け手の足 → 青の点。板・ほかのロボットに当たらない）** | **{sum(r['ok'] for r in rs)}/{n}** |",
             f"| 出し手が蹴った | {len(passed)}/{n} |",
             f"| 受け手がボールに触れた（うち足） | {len(got)}（{sum(r['rec']['foot'] for r in got)}） |",
             f"| 青の点になった | {sum(r['goal'] for r in rs)} |",
             f"| ボールが板・ゴールの枠に当たった | {sum(r['wall'] for r in rs)} |",
             f"| 2 体のどちらかが倒れた場面 | {sum(bool(r['fell']) for r in rs)} |",
             f"| パスの速さ（蹴って 0.25 秒後）：中央値・計画の蹴り出しの中央値 | {np.median([r['v_pass'] for r in passed if r['v_pass']]) if passed else float('nan'):.2f}・{np.median([r['info']['plan_v0'] for r in rs if 'plan_v0' in r['info']]) if any('plan_v0' in r['info'] for r in rs) else float('nan'):.2f} m/s |",
             f"| 出し手が蹴るまでに胴が動いた道のり・回った角の合計（足踏みの 1 周期でならした値の中央値） | {np.median([r['psr_move']['path'] for r in rs if 'psr_move' in r]) if any('psr_move' in r for r in rs) else float('nan'):.2f} m・{np.median([r['psr_move']['yaw_path'] for r in rs if 'psr_move' in r]) if any('psr_move' in r for r in rs) else float('nan'):.0f}° |",
             f"| 出し手が蹴る前の 1 秒の、胴の前への速さ（中央値） | {np.median([r['psr_v'] for r in rs if r.get('psr_v') is not None]) if any(r.get('psr_v') is not None for r in rs) else float('nan'):.2f} m/s |",
             f"| 出し手が蹴った時、受け手がセンターラインを越えていた（胴が x {LINE_X} より前） | {sum(1 for r in rs if r.get('rec_x_pass') is not None and r['rec_x_pass'] > LINE_X)} |",
             f"| 受け手が触れる前のボールの速さ：中央値 | {np.median([r['rec']['bv'] for r in got]) if got else float('nan'):.2f} m/s |"]
    (dd / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs=2, type=int, default=[1, 1])
    ap.add_argument("--name", default="pps")
    ap.add_argument("--weights", default="out/train/ks4/model_100.pth")
    ap.add_argument("--kicker_weights", default="out/train/s2c/model_50.pth")
    ap.add_argument("--ball", default="truth", choices=["eyes", "truth"])
    ap.add_argument("--keeper", type=int, default=0)
    ap.add_argument("--passer", default="run", choices=["stand", "run"], help="stand：止まって蹴る pass12。run：走りながら蹴る pass9")
    ap.add_argument("--video", default=None)
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    if a.merge:
        return merge(a.name)
    dd = scene.ROOT / "out" / "eval" / a.name
    dd.mkdir(parents=True, exist_ok=True)
    model, km = tsinghua.load_model(a.weights), tsinghua.load_model(a.kicker_weights)
    out = []
    for s in range(a.seeds[0], a.seeds[1] + 1):
        out.append(trial(s, model, km, a.ball, a.keeper, a.video, a.passer))
        print(json.dumps(out[-1], ensure_ascii=False), flush=True)
    json.dump(out, open(dd / f"pp_{a.seeds[0]}_{a.seeds[1]}.json", "w"), ensure_ascii=False)


if __name__ == "__main__":
    main()
