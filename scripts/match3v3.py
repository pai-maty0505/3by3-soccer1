#!/usr/bin/env python3
"""M0：仮の試合（README 3.）。青と赤が、キッカー 2 体・キーパー 1 体の 3 体ずつで、120 秒の試合をする（README 1.1）。

- 方策は 3 つを替えて使う（仮の試合だけ。README 1.5 の「方策を替えない」は、S1・S3 の学習で目指す）：
    ボールを追う   今の方策（清華大学の方策から続けた p1a。--weights で替える）。目とカルマンフィルタで測ったボールの位置を渡し、
                   goal は狙う所（相手のゴールの線の上の横 ±AIM_Y、パスの時は味方の前）
    ある所へ行く   kicker_and_keeper の keeper1（目標の位置へ歩いて止まる）。清華大学の方策は止まって立てない
                   （見えない時は歩き続け、仮の点を渡すと周りを回って 5〜12 秒で倒れた。2026-12-12 に試した）
    起き上がる     kicker_and_keeper の getup_k3
  ほかのロボットの位置は方策にも頭脳にも渡さない（目で相手を測る所はまだない）。味方の位置と、味方が見たボールの位置は、味方どうしで伝え合う
- キッカー：味方の 2 体のうちボールに近いほうが追い、もう 1 体は前で待つ（パスの受け手）。味方が前にいて、自分がゴールから遠ければ味方へパスする（1.5 の④）
  キーパーエリアの中や、そのすぐそばのボールへは行かない（A5・⑫）
- キーパー：ゴールの前に立ち、ボールの横の位置に合わせて動く。ボールが自分のエリアに入ったら、寄って相手のゴールの方へ蹴り出す（⑨）
- 審判（シミュレーターの正解）：ゴール・キックオフ・キープの 8 秒（A8）・エリアの出入り・倒れた・ボールに触れたもの
- 倒れたら起き上がって続ける（数える）
- 記録：goal_kind（1.2）と「パスからの点」（味方のキッカーの足のボールを、別のキッカーの足で入れた）

    .venv/bin/python scripts/match3v3.py --seeds 1 48 --name m0_v1
    .venv/bin/python scripts/match3v3.py --seeds 1 1 --video out/video/m0_seed1.mp4
"""
import argparse
import colorsys
import json
import os
import sys
import weakref
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # 何試合も同時に動かすので、1 試合は 1 本で（1 つが 70 本ずつ立てて取り合い、
    os.environ.setdefault(_v, "1")                                          # GPU の学習まで 3 倍遅くなった。2026-12-14）
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scene  # noqa: E402
import solo  # noqa: E402
import own_policies  # noqa: E402
import tsinghua  # noqa: E402
import track_ball  # noqa: E402
import wide_eyes  # noqa: E402


class _HsvOnce:
    """目の画像の色の変換（RGB → HSV）を、同じ画像には 1 回だけにする（ボールと相手を探すたびに 2208×1242 の画像を変換していた）。
    結果は同じ。2-by-2-soccer の match2v2.py と同じもの。"""

    def __init__(self, cv):
        self.cv, self.cache = cv, {}

    def __getattr__(self, name):
        return getattr(self.cv, name)

    def cvtColor(self, img, code):
        k = (id(img), code)
        hit = self.cache.get(k)
        if hit is not None and hit[0]() is img:
            return hit[1]
        out = self.cv.cvtColor(img, code)
        if len(self.cache) > 64:
            self.cache.clear()
        self.cache[k] = (weakref.ref(img), out)
        return out


track_ball.cv2 = _HsvOnce(track_ball.cv2)
track_ball.cv2.setNumThreads(1)

SECONDS = 120.0
FX, GY = scene.FIELD_X, scene.GOAL_Y
# キッカーが入れない所＝ゴールエリア（README 1.1 の A5：奥行き 1 m・幅 4 m。2026-12-18 に、キーパーエリア 3 m × 6 m から小さくした）。
# キーパーが自分で蹴り出しに行くのも、ここと、そのすぐ外（AREA_KEEP_OUT）のボール（A4）。線を引いてあるキーパーエリアは scene.AREA_D・AREA_Y（3 m・3 m）
AREA_D, AREA_Y = float(os.environ.get("M0_AREA_D", "1.0")), float(os.environ.get("M0_AREA_Y", "2.0"))
BLUE, RED = "blue", "red"
# 名前の頭 → (チーム, 役割, 何体目)。青は +x を攻め、−x のゴールを守る
ROSTER = {"": (BLUE, "kicker", 1), "c_": (BLUE, "kicker", 2), "e_": (BLUE, "keeper", 0),
          "b_": (RED, "kicker", 1), "d_": (RED, "kicker", 2), "f_": (RED, "keeper", 0)}
DIR = {BLUE: 1.0, RED: -1.0}
RGBA = {BLUE: (0.12, 0.30, 0.85, 1), RED: (0.80, 0.05, 0.20, 1)}
OPP_HUE = {t: int(round(colorsys.rgb_to_hsv(*RGBA[other][:3])[0] * 180)) % 180
           for t, other in ((BLUE, RED), (RED, BLUE))}   # 相手のチームの色の色相（OpenCV の 0〜179）
AIM_Y = 1.0                      # 狙う所：相手のゴールの線の上の横 ±1.0 m
BRAIN_DT = 0.1
BALL_STALE = 3.0                 # 味方の誰もこの秒数ボールを見ていなければ「分からない」
AREA_KEEP_OUT = float(os.environ.get("M0_BAND", "1.5"))              # キッカーは、エリアの線からこの距離の中のボールへは行かない（⑫。0.6 m では種 1〜8 で 73 回入った）
AREA_GUARD = float(os.environ.get("M0_AREA_GUARD", "1.2"))                 # キッカーがエリアの線からこれより近づいたら、エリアから離れる所へ寄り直す
LIM_X = FX - AREA_D - 1.5        # 待つ所（受け手・離れて待つ）の x の上限（清華大学の方策は着いても周りを動くので、エリアから離しておく）
FIX = set(os.environ.get("M0_FIX", "band,areawait,mix,prestand,defend,areawide,save,kcalm,kstep,kpass,block,spass,goalwait,kwide,kclear,lanes2,kturn,kret,kbrake,mixsee,kmate,dsupport,klost,pgoto,remember,kocenter,kzone,recv,defmax,kslow,kquick,predchase,pfix,aroute,gfar,kcorner,kunstick").split(","))   # 直しを入れるか（比べるため）：band・defend・spread・slowcap・lanes・areawait・mix・settle・kostand・prestand・areafar・areawide（out/eval/m0_fx_*・m0s1k_*）
SLOW_MAX = 1.5                   # 遅くなるのをこれ以上は待たない（見えないと渡すと、この方策はその場で回ってボールを探す）
APART_D, APART_T, APART_R, APART_HOLD = 0.8, 2.0, 1.5, 2.0
DEFEND_MARGIN = float(os.environ.get("M0_DEFEND_MARGIN", "0.45"))              # 相手のほうがこれだけボールに近ければ、取りに行かずに守る（⑪）
DEFEND_R = 1.5                   # 守る時は、ボールから自分のゴールの方へこれだけ離れた所に立つ
SPREAD = 1.2                     # 待つ所は、味方・見えた相手からこれだけ離す
OPP_STALE = 1.0                  # 相手の位置は、この秒数の中に味方の誰かが目で見たものだけ使う
CALM_V = 0.5                     # 清華大学の方策から keeper1 へ替えるのは、胴がこれより遅い時だけ
CHASE_SWAP = 1.5                 # 追う役を替えるのは、もう 1 体がこれだけ近い時（0.5 m では行ったり来たりして、方策を替えるたびに倒れた）
WAIT_R = 2.5                     # 相手のキックオフ・相手のキープの間、ボールからこの距離より離れて待つ
KICKOFF_MAX = KEEP_MAX = 8.0
GST_R, GST_MAX = float(os.environ.get('M0_GST_R', 1.0)), float(os.environ.get('M0_GST_MAX', 6.0))   # gstagger：待つのは、先に倒れたロボットがこの距離より近い時・倒れてからこの秒数まで
FALL_Z, UP_Z = solo.FALL_Z, 0.55
GETUP_HOLD, HAND_V, HAND_MAX = 0.3, 0.3, 1.5   # 起き上がり → keeper1 の替え方（kicker_and_keeper の keeper_brain.py と同じ数）
STAND, STAND_MAX, STILL_T = 0.5, 3.0, 0.5
STILL_D, STILL_YAW, STILL_UP = 0.12, 0.05, 0.97
POS_STEP, POS_YAW = 0.15, 0.2    # keeper1 の目標は、これだけ（m・rad）ずれた時だけ置き直す（少しずつ動かすと前へずれて倒れた。kicker_and_keeper の keeper_brain.py）
HOP, HOP_REACH = 0.6, 0.15     # keeper1 で遠くへ行く時の 1 区切りの長さと、着いたと見なす距離（1 体の試験で 5 m 先へも倒れずに行けた）
# save：キーパーのセーブ（kicker_and_keeper の keeper_brain.py の v27b と同じ数：keeper3・SAVE_T 1.2・SAVE_Y 0.1）
SAVE_V, SAVE_Y, SAVE_T, SAVE_X = float(os.environ.get("M0_SAVE_V", "1.0")), 0.1, float(os.environ.get("M0_SAVE_T", "1.0")), 7.0   # これより速く・ポストの外 SAVE_Y までへ・線に着くまで SAVE_T 秒以内・線から SAVE_X 以内
SAVE_LAG, SAVE_MIN, SAVE_MAX, SAVE_SLOW, SAVE_CALM = 0.15, 0.4, 3.0, 0.3, 0.3
DEPTH, MIN_X = 1.0, 0.9          # 位置取りの点：ゴールの真ん中からボールの方へ DEPTH。ゴールの線から MIN_X は前
STOP_V, STOP_MAX = 0.15, 1.5     # prestand：胴がこれより遅くなるまで（長くてこの秒数）止まってから渡す
SETTLE = 1.0                     # settle：置いた後、初めて方策を替えるまでに立つ秒数
KHOP, KDEAD, KDEAD_YAW = float(os.environ.get("M0_KHOP", 0.3)), float(os.environ.get("M0_KDEAD", 0.4)), 0.5   # 比べるために環境変数で替えられる
KYAW = float(os.environ.get("M0_KYAW", 0.4))   #                       # kstep：キーパーが 1 回に変える向き（rad）
GOALWAIT_X, GOALWAIT_Y = float(os.environ.get("M0_GOALWAIT_X", "4.5")), 1.2  # goalwait：待つ所（真ん中から相手のゴールの方へ 3.0 m・横 ±1.2 m。エリアの線は 4.0 m）
KWAIT_IN, KWAIT_OUT = 1.0, 1.8     # kwait：待つ所からこれより近づいたら立ち、これより離れたらまた S1 で動く
KAWAY = 3.5
SHARE_FRESH = 1.0                # share：味方が見たボールの位置は、この秒数の中のものだけ渡す
KRET_V = float(os.environ.get("M0_KRET_V", 0.5))   # kret：S1 から keeper1 へ渡すのは、胴がこれより遅い時（m/s）
KTURN_R, KTURN_HOP = 1.2, float(os.environ.get("M0_KTURN_HOP", 1.0))   # kturn：持ち場からこれより遠い時・その時の 1 歩
KCATCH_T, KCATCH_D = float(os.environ.get("M0_KCATCH_T", 0.2)), float(os.environ.get("M0_KCATCH_D", 0.6))
KBRAKE_D, KBRAKE_MIN, KBRAKE_W, KBRAKE_MAX = 0.8, 0.6, 0.6, 6.0
KCALM_V = float(os.environ.get("M0_KCALM_V", 0.5))   # キーパーが p1a から keeper1 へ替わるのは、胴がこれより遅い時（比べるため）
KRET2_R = float(os.environ.get("M0_KRET2_R", 1.2))   # kret2：持ち場からこれより遠い間は p1a で戻る
KRET_R, KRET_MAX = 1.0, 12.0     # kret：持ち場からこれより近くなったら keeper1 に渡す。長くてこの秒数
KWIDE_Y = float(os.environ.get("M0_KWIDE_Y", 3.0))
KSOFT_V = float(os.environ.get("M0_KSOFT_V", 3.5))   # ksoft：キーパーの蹴り出しの強さ（m/s。S1 はパス 3〜4・シュート 8 で学習）
KSIDE_X = 2.5
AREAW_X = float(os.environ.get("M0_AREAW_X", "2.0"))   # エリアのそばのボールを待つ時、守る側が真ん中から下がる距離
LOST_T, LOST_X = float(os.environ.get("M0_LOST_T", "2.5")), 3.0   # lost：キーパーが見る向きを替える間かく（秒）、キッカーが探しに行く所の x
DEFMAX_T, DEFMAX_GO = 2.0, 6.0
MIXSEE_T = float(os.environ.get("M0_MIXSEE_T", "2.0"))   # mixsee：p1a がこの秒数ボールを見ていなければ、S1 の出力で向き直る
if "M0_FOV" not in os.environ:
    tsinghua.FOV_H = 180.0            # truth（調べるためだけ）の時の視野も、広い視野の目（1.4）に合わせる
PASS_MODEL = None
PASS2_MODEL = None
CLEAR_MODEL = None
SAVE_MODEL = None
KSLOW_D = float(os.environ.get("M0_KSLOW_D", "2.0"))
TRUE_HOLD = 0.8
PRED_T, PRED_V, PRED_SWAP = float(os.environ.get("M0_PRED_T", "1.5")), 0.8, float(os.environ.get("M0_PRED_SWAP", "0.6"))
AIM_MAX = float(os.environ.get("M0_AIM_MAX", "1.1"))
P1_FRAME = os.environ.get("M0_P1_FRAME", "team")   # p1c〜 の胴の向きの基準：kick（ボールから狙う所への向き。p1a のころの形）か team（攻める向き。学習の場と同じ）
KSLOW_V = float(os.environ.get("M0_KSLOW_V", "1.0"))
FIX |= set(x for x in os.environ.get("M0_FIX_ADD", "").split(",") if x)   # ふつうの形に足して比べる時
FIX -= set(x for x in os.environ.get("M0_FIX_DEL", "").split(",") if x)
P1_NOBS = (tsinghua.NOBS + 1, tsinghua.NOBS + 4)   # p1c〜（蹴る強さつき 59）と p2（＋近い相手 1 体、62）
K1_HOLD = float(os.environ.get("M0_K1_HOLD", "1.5"))
DEFEND_HYS, DEFEND_NEAR = float(os.environ.get("M0_DEFEND_HYS", "0.3")), float(os.environ.get("M0_DEFEND_NEAR", "0.8"))
PG_CLEAR = float(os.environ.get("M0_PG_CLEAR", "1.0"))
KZONE_HYS, RECV_T = 0.4, 5.0
KFOLLOW_T = float(os.environ.get("M0_KFOLLOW_T", "3.0"))
TRACE = os.environ.get("M0_TRACE", "")
DIRECT_R = 1.5                   # 記録：パスが受け手のこの距離の中で止まれば「届いた」と数える
KUS_T, KUS_GO = float(os.environ.get("M0_KUS_T", "3.0")), float(os.environ.get("M0_KUS_GO", "3.0"))
KOPASS_T, KOPASS_AHEAD = float(os.environ.get("M0_KOPASS_T", "6.0")), float(os.environ.get("M0_KOPASS_AHEAD", "3.5"))
KCORNER_X = float(os.environ.get("M0_KCORNER_X", "1.8"))
CORNER_X, CORNER_Y = float(os.environ.get("M0_CORNER_X", "1.6")), float(os.environ.get("M0_CORNER_Y", "0.8"))
GFAR_D = float(os.environ.get("M0_GFAR_D", "2.0"))
GVEL_T = float(os.environ.get("M0_GVEL_T", "1.2"))
ROUTE_M = float(os.environ.get("M0_ROUTE_M", "1.2"))
ROUTE_W = float(os.environ.get("M0_ROUTE_W", "0.6"))        # 回る時に目指す点は、見る幅 ROUTE_M よりこれだけ外（行って待つは点から 0.4〜1 m ずれるので、小さいと行き来する）
SLINE_OFF = float(os.environ.get("M0_SLINE_OFF", "0.6"))
ICEPT_V, ICEPT_D = float(os.environ.get("M0_ICEPT_V", "1.5")), float(os.environ.get("M0_ICEPT_D", "5.0"))
# pfix・plane・pstop・rstop（2026-12-21。ふつうの形には入れていない。M0_FIX_ADD=pfix,plane,pstop,rstop で足す。説明と測った数字は notes/pass_brain_20261221.md）
PLANE_W, PLANE_HYS = float(os.environ.get("M0_PLANE_W", "1.0")), 0.4      # plane：パスの道（ボール → 狙う所）のそば PLANE_W に見えた相手がいれば、パスしない
PSTOP_END, PSTOP_K = float(os.environ.get("M0_PSTOP_END", "0.8")), float(os.environ.get("M0_PSTOP_K", "0.85"))   # pstop：パスは狙う所に PSTOP_END m/s で着く強さ × PSTOP_K（方策は言われたより速く蹴る）
PSTOP_MIN, PSTOP_LEAD = float(os.environ.get("M0_PSTOP_MIN", "2.5")), float(os.environ.get("M0_PSTOP_LEAD", "0.5"))   # 学習の幅（soft_speed 2.5〜3.5）より弱くは言わない。狙う所は味方の PSTOP_LEAD 前
RSTOP_V, RSTOP_NEAR = float(os.environ.get("M0_RSTOP_V", "0.8")), float(os.environ.get("M0_RSTOP_NEAR", "0.7"))   # rstop：ボールがこれより速く、自分からこれより遠い間だけ先回りする
RSTOP_WALK, RSTOP_LEAD = float(os.environ.get("M0_RSTOP_WALK", "0.6")), float(os.environ.get("M0_RSTOP_LEAD", "0.3"))   # 受け手の歩く速さの見積もり（m/s）と、ボールより先に着く余裕（秒）
AVOID_W, AVOID_D, AVOID_SIDE = float(os.environ.get("M0_AVOID_W", "0.5")), float(os.environ.get("M0_AVOID_D", "2.0")), float(os.environ.get("M0_AVOID_SIDE", "1.0"))
BACKARC_A, BACKARC_S, BACKARC_R = float(os.environ.get("M0_BACKARC_A", "1.75")), float(os.environ.get("M0_BACKARC_S", "1.2")), float(os.environ.get("M0_BACKARC_R", "1.5"))
SMOVE_R, SMOVE_T = float(os.environ.get("M0_SMOVE_R", "0.7")), float(os.environ.get("M0_SMOVE_T", "8.0"))
AREAW_ATT = float(os.environ.get("M0_AREAW_ATT", "-2.0"))   # エリアのそばのボールを待つ時、攻める側が真ん中から下がる距離（負は、ボールのある側へ出る。-2.0：エリアの線の 4 m 手前で待つ。0.0 だと 4 体が真ん中へ集まり、青と赤が 0.8 m より近い時間が 43 → 32 秒：m0_v27_ks4_100 → _awa20）
VG_CLEAR, VG_AREA = float(os.environ.get("M0_VG_CLEAR", "1.2")), 0.6
VG_ON, VG_OFF = float(os.environ.get("M0_VG_ON", "1.2")), float(os.environ.get("M0_VG_OFF", "0.6"))
REMEMBER_T = float(os.environ.get("M0_REMEMBER_T", "30"))
STALE_T = 30.0
FORCE_T, FORCE_T_BAND = float(os.environ.get("M0_FORCE_T", "5.0")), float(os.environ.get("M0_FORCE_T_BAND", "10.0"))
GOFAR_D, GOFAR_MIN = float(os.environ.get("M0_GOFAR_D", "0.8")), 0.5
UNSTICK_D, UNSTICK_T, UNSTICK_GO = 0.8, 3.0, 2.5
WALL_K = float(os.environ.get("M0_WALL_K", "0.6"))   # wallaim：板からこれより近いボール
SHOT_V = float(os.environ.get("M0_SHOT_V", "5.0"))   # p1c・p1d：シュートと、味方を狙わない蹴り出しの強さ（m/s）
ATT_BAND = float(os.environ.get("M0_ATT_BAND", "9"))
STILL_V = 0.15                    # 記録：これより遅ければ「立ち止まっている」（m/s）
PRESS_D = float(os.environ.get("M0_PRESS_D", "0.4"))
PASS_END = float(os.environ.get("M0_PASS_END", "2.0"))
PASS_LEAD = float(os.environ.get("M0_PASS_LEAD", "1.0"))     # パスは味方のこれだけ前（相手のゴールの側）を狙う
PASS_MAX = float(os.environ.get("M0_PASS_MAX", "8.0"))      # パスの強さの上限（m/s）。ユーザーの決めたパスの幅は 2.5〜3.5（2026-12-17）
PASS_MIN = float(os.environ.get("M0_PASS_MIN", "3.0"))        # パスの強さの下限（m/s）。2.5 にすると、4.9 m 先で止まる
DSUP_X = float(os.environ.get("M0_DSUP_X", "4.5"))
DEFEND_OPP = float(os.environ.get("M0_DEFEND_OPP", "99"))   # ゆずるのは、相手がボールからこの距離の中にいる時だけ
P1A_FOV = float(os.environ.get("M0_FOV_P1A", "87"))
LANE_Y = {(BLUE, 1): 3.0, (BLUE, 2): -1.2, (RED, 1): 1.2, (RED, 2): -3.0}   # lanes2：キッカーごとの横の筋
BLOCK_V = 0.5                    # block：これより速く自分のゴールの枠へ転がってくるボールは、通り道に立つ
WALL_NEAR = 1.0                  # kclear：ゴールの線（後ろの板）からこれより近いボール
MODE_MIN = 0.5                   # 方策を替えた後、これだけは替えない（倒れた時は別）


def team_of(pre):
    return ROSTER[pre][0]


def other(team):
    return RED if team == BLUE else BLUE


def pass_v(dist):
    """パスの強さ（m/s）：dist 先に 2 m/s ほどで着く速さ（ボールは 0.643 m/s² で遅くなる）。p1c の学習の幅 3〜8 m/s に収める。"""
    return float(np.clip(np.sqrt(PASS_END ** 2 + 2 * 0.643 * dist), PASS_MIN, PASS_MAX))


def own_goal_x(team):
    return -DIR[team] * FX


def in_area(p, gx, margin=0.0):
    """p がゴールの線 x = gx の前のキーパーエリアの中か（margin だけ広げて見る）。"""
    depth = (FX - abs(p[0])) if np.sign(p[0]) == np.sign(gx) else 99.0
    return depth < AREA_D + margin and abs(p[1]) < AREA_Y + margin


def big_area(p, gx):
    """p が、ゴールの線 x = gx の前のキーパーエリア（線を引いてある 3 m × 6 m）の中か。"""
    depth = (FX - abs(p[0])) if np.sign(p[0]) == np.sign(gx) else 99.0
    return depth < scene.AREA_D and abs(p[1]) < scene.AREA_Y


def any_area(p, margin=0.0):
    return in_area(p, FX, margin) or in_area(p, -FX, margin)


def paint(m, pre, rgba):
    for g in range(m.ngeom):
        b = m.geom_bodyid[g]
        n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ""
        if b != 0 and n != "ball" and scene.PREFIXES[scene.robot_index(n)] == pre and m.geom_contype[g] == 0:
            m.geom_matid[g] = -1
            m.geom_rgba[g] = rgba


class Bot:
    """1 体ぶん。3 つの方策を、頭脳の命令（cmd）と倒れたかで替える：
      ts     清華大学の方策（ボールを追って goal の点へ蹴る）。cmd = ("ball", None, 狙う点)
      ts → walk  走っている清華大学の方策から keeper1 へすぐ替えると、替えて 2 秒の中で倒れることが多かった（種 1 の 60 秒で 27 回）。
             行く所を仮の「ボール」として清華大学の方策で寄らせると、その周りを回って倒れた（種 1〜8 で 111 回）。
             そこで、ボールを見せずに（見えていないと渡して）遅くなるのを待ち、胴が CALM_V より遅くなってから keeper1 に替える
      walk   keeper1（目標の位置へ歩いて止まり、向く点の方を向く）。cmd = ("goto", 行く所, 向く点)。行く所が None ならその場に立つ。
             キーパーと、キックオフ（止まって立った所から始まる）で待つキッカーが使う
      getup  getup_k3（倒れたら起き上がる。立てたら GETUP_HOLD 秒その場に立ってから命令に戻る）
    ボールはどの方策の間も目で測り続け、頭脳のために覚える。"""

    def __init__(self, m, model, pre, ball_mode, renderer, walk_pol, getup_pol, c0, chase_model=None, save_pol=None, soft_model=None, ret_model=None):
        self.pre, (self.team, self.role, self.num) = pre, ROSTER[pre]
        self.m = m
        self.s1 = getattr(model, "nobs", tsinghua.NOBS) > tsinghua.NOBS + 4   # S1 の方策：行って待つも同じ方策でする（keeper1 へ替えない）
        p1f_ = P1_FRAME if getattr(model, "nobs", tsinghua.NOBS) in P1_NOBS else "kick"   # p1c〜・k1・p2 は、学習の場と同じ「攻める向きを +x」の向きで渡す（P1_FRAME）
        self.k = tsinghua.TsinghuaKicker(m, model, pre, goal=(DIR[self.team] * FX, 0.0), ball=ball_mode,
                                         renderer=renderer, frame="team" if self.s1 else p1f_, attack=DIR[self.team],
                                         extra=self.s1_extra if self.s1 else None)
        if not self.s1:
            self.k.opp_fn = self.p2_opp
        self.k1 = self.role == "keeper" and "k1" in FIX and self.k.nobs in P1_NOBS   # k1：キーパーの位置取り・セーブ・蹴り出しを、p1 系の 1 つの方策（k1）でする
        self.k1_until = -1e9
        self.match = None
        self._see = self.k.see_ball
        self.k.see_ball = self.see
        self.kc = None                                                # mix：S1 の方策と並べて p1a も動かし、ボールを追う時だけ p1a の出力を使う
        if self.s1 and chase_model is not None:                       # （同じ関節・同じ強さなので、両方の記録を毎回進めておけば替えても途切れない）
            self.kc = tsinghua.TsinghuaKicker(m, chase_model, pre, goal=(DIR[self.team] * FX, 0.0), ball=ball_mode,
                                              renderer=renderer, attack=DIR[self.team],
                                              frame=P1_FRAME if getattr(chase_model, "nobs", tsinghua.NOBS) in P1_NOBS else "kick")
            self.kc.see_ball = self.kc_see
            self.kc.opp_fn = self.p2_opp
        self.kv = None                                                # --keeper_save_weights：キーパーのセーブ（k1save の間）だけ、別の p1 系の重み（k2 など）で動かす
        if self.role == "keeper" and SAVE_MODEL is not None:
            self.kv = tsinghua.TsinghuaKicker(m, SAVE_MODEL, pre, goal=(DIR[self.team] * FX, 0.0), ball=ball_mode, renderer=renderer,
                                              attack=DIR[self.team], frame=P1_FRAME)
            self.kv.see_ball = lambda d, p, yaw, bt: self.last_see
            self.kv.opp_fn = self.p2_opp
        self.kx = None                                                # --keeper_clear_weights：キーパーの蹴り出し（ボールへ寄って蹴る間）だけ、別の p2 系の重みで動かす
        if self.role == "keeper" and CLEAR_MODEL is not None and not self.s1:
            self.kx = tsinghua.TsinghuaKicker(m, CLEAR_MODEL, pre, goal=(DIR[self.team] * FX, 0.0), ball=ball_mode, renderer=renderer,
                                              attack=DIR[self.team], frame=P1_FRAME)
            self.kx.see_ball = lambda d, p, yaw, bt: self.last_see
            self.kx.opp_fn = self.p2_opp
        self.kq = None                                                # --pass2_weights：味方へのパスの時だけ、別の p2 系の重みの出力で寄って蹴る（強く蹴る学習 ks4 は、
        if self.kc is not None and self.role == "kicker" and PASS2_MODEL is not None:   # パスも 4.5 m/s ほどで蹴り、受け手を通り過ぎる：m0_v28k_eyes で届いた 0.09）
            self.kq = tsinghua.TsinghuaKicker(m, PASS2_MODEL, pre, goal=(DIR[self.team] * FX, 0.0), ball=ball_mode, renderer=renderer,
                                              attack=DIR[self.team], frame=P1_FRAME)
            self.kq.see_ball = lambda d, p, yaw, bt: self.last_see
            self.kq.opp_fn = self.p2_opp
        self.is_pass = False
        self.kp = None                                                # --pass_weights：味方へのパスの蹴りだけ、別の S1 の重み（S2）の出力を使う
        if self.s1 and self.role == "kicker" and PASS_MODEL is not None:
            self.kp = tsinghua.TsinghuaKicker(m, PASS_MODEL, pre, goal=(DIR[self.team] * FX, 0.0), ball=ball_mode,
                                              renderer=renderer, frame="team", attack=DIR[self.team], extra=self.s1_extra)
            self.kp.see_ball = lambda d, p, yaw, bt: self.last_see
        self.ks = None                                                # ksoft：キーパーの蹴り出しを、弱く蹴れる S1 の出力でする（p1a は強くしか蹴れず、
        soft_model = ret_model if ret_model is not None else soft_model   # kret：蹴り出した後、S1（キーパーの練習をした重み）の「行って待つ」で持ち場へ戻る
        if soft_model is not None and self.role == "keeper" and not self.s1 and not self.k1:   # 10 m/s のボールが板で跳ね返って自分のゴールまで戻った）
            self.ks = tsinghua.TsinghuaKicker(m, soft_model, pre, goal=(DIR[self.team] * FX, 0.0), ball=ball_mode,
                                              renderer=renderer, frame="team", attack=DIR[self.team], extra=self.s1_extra)
            self.ks.see_ball = lambda d, p, yaw, bt: self.last_see
            self.kick_v = KSOFT_V if "ksoft" in FIX else 8.0
        self.last_see = (0.0, np.zeros(2))
        self.body = own_policies.OwnBody(m, pre)
        self.walker = own_policies.Walker(self.body, walk_pol)
        self.getup = own_policies.Getup(self.body, getup_pol)
        self.saver = own_policies.Saver(self.body, save_pol) if self.role == "keeper" and save_pol is not None else None
        self.gx = own_goal_x(self.team)
        self.c0 = c0[self.body.all_act].copy()
        self.opp_true = None                                          # truth の時だけ：相手の正しい位置を返す関数（調べるためだけ）
        if self.k.eyes is not None and scene.EYE_YAW:                 # 広い視野の目（M0_EYE_YAW）
            self.k.eyes = wide_eyes.WideEyes(m, pre, renderer=renderer)
        if self.k.eyes is not None and (self.s1 or FIX & {"defend", "spread"}):   # 目で相手（チームの色の塊）も探す（使う時だけ）
            self.k.eyes.opp_hue = OPP_HUE[self.team]
            self.k.eyes.pick = lambda c: c
            look = self.k.eyes.look

            def look_keep(d):
                out = look(d)
                self.last_opp = [np.asarray(c[0][:2], float) for c in (out["opp"] or [])]
                return out
            self.k.eyes.look = look_keep
        self.reset()

    def reset(self):
        self.k.reset()
        self.k.kf = type(self.k.kf)()
        self.walker.reset()
        self.walker.target = None
        self.cmd = ("goto", None, None)
        self.mode, self.t_mode, self.t_next = None, -1e9, None
        self.t_hold, self.t_stood, self.hist = -1.0, None, []
        self.prev_mode, self.fall_from = None, (None, None, None, None)
        self.seen_t, self.seen_xy = -1e9, None
        self.opps, self.last_opp = [], []                             # 目で見た相手：(時刻, 位置)
        self.t_slow = None
        self.kick_v = KSOFT_V if getattr(self, "ks", None) is not None and "ksoft" in FIX else 8.0
        self.hold_walk = self.stop_walk = False
        self.t_shot, self.save_P = None, None
        self.brake_pt = None
        self.t_close, self.apart = None, None
        self.t_stop = None
        self.why = "keeper" if self.role == "keeper" else "none"     # 記録：頭脳がこの命令を出した理由
        self.fallen = False
        self.switches = 0

    def p2_opp(self, d, p, yaw):
        """p2 の方策に足す観測：目で見たいちばん近い相手 1 体の（胴から見た前・横 m、見えたか）。見えなければ 0（8 m まで）。"""
        t = float(d.time)
        opps = [c for tt, c in self.opps if t - tt < 0.1 and np.hypot(*(c - p[:2])) < 8.0]
        if "opptrue" in FIX and self.match is not None:              # opptrue（調べるためだけ）：相手の位置を、正解の位置（胴の前から左右 90° の中・8 m まで）にする。
            opps = []                                                # 学習の場は横 180° で相手が見える。試合の目は前の 2 つの目（横 約 90°）でしか相手を測っていない
            for b in self.match.bots.values():
                e_ = b.xy(d) - p[:2]
                if b.team != self.team and np.hypot(*e_) < 8.0 and abs(np.arctan2(np.sin(np.arctan2(e_[1], e_[0]) - yaw), np.cos(np.arctan2(e_[1], e_[0]) - yaw))) < np.pi / 2:
                    opps.append(b.xy(d))
        if (("pgoto" in FIX and self.cmd[0] == "goto") or "mateopp" in FIX) and self.match is not None:   # 行って待つの間は、味方も入れて、いちばん近いロボットを渡す（p2g）
            opps = opps + [b.xy(d) for b in self.match.bots.values() if b.team == self.team and b is not self and np.hypot(*(b.xy(d) - p[:2])) < 8.0]
        if not opps:
            return np.zeros(3, np.float32)
        c = min(opps, key=lambda c: float(np.hypot(*(c - p[:2]))))
        cy, sy = np.cos(yaw), np.sin(yaw)
        e = c - p[:2]
        return np.array([cy * e[0] + sy * e[1], -sy * e[0] + cy * e[1], 1.0], np.float32)

    def clamp_aim(self, d, aim):
        """p1c〜 の学習の場は、狙う点が攻める向きから ±1.2 rad まで。それより横・後ろを狙わせると倒れた（キーパーの蹴り出しで自分だけで倒れた 21 → 49）。
        攻める向きから ±AIM_MAX に収める（距離はそのまま）。"""
        if P1_FRAME != "team":
            return np.asarray(aim, float)
        o = self.seen_xy if self.seen_xy is not None else self.xy(d)
        e = np.asarray(aim, float) - o
        n = float(np.hypot(*e))
        if n < 1e-6:
            return np.asarray(aim, float)
        a = float(np.arctan2(e[1], e[0] * DIR[self.team]))            # 攻める向きを 0 とした角度
        a = float(np.clip(a, -AIM_MAX, AIM_MAX))
        return o + n * np.array([DIR[self.team] * np.cos(a), np.sin(a)])

    def kc_see(self, d, p, yaw, ball_true):
        """mix の p1a が見るボール：S1 と同じもの。M0_FOV_P1A があれば、体の前のその角度の中だけ（p1a は横 約 90° で学習した）。"""
        seen, bxy = self.last_see
        if seen and P1A_FOV > 0:
            a = np.arctan2(bxy[1] - p[1], bxy[0] - p[0]) - yaw
            seen = float(abs(np.arctan2(np.sin(a), np.cos(a))) < np.radians(P1A_FOV) / 2)
        return seen, bxy

    def see(self, d, p, yaw, ball_true):
        seen, bxy = self._see(d, p, yaw, ball_true)
        self.last_see = (seen, bxy)
        if seen:
            self.seen_t, self.seen_xy = float(d.time), np.array(bxy, float)
        t = float(d.time)
        cand = self.last_opp if self.k.eyes is not None else (self.opp_true(d, self) if self.opp_true else [])
        self.last_opp = []
        self.opps = [o for o in self.opps if t - o[0] < OPP_STALE] + \
            [(t, c) for c in cand if abs(c[0]) < FX + 0.5 and abs(c[1]) < scene.FIELD_Y + 0.5]
        if not seen and "share" in FIX and self.match is not None and self.cmd[0] == "ball":   # 追う役だけ（待つ役の S1 に渡すと、後ろのボールへ向き直って倒れた）
            tb = self.match.teams[self.team].ball(t, fresh=SHARE_FRESH) if hasattr(self.match, "teams") else None
            if tb is not None:                                       # share：自分の目から外れても、味方が見たボールの位置を渡す
                seen, bxy = 1.0, tb                                  # （見えないと、方策がその場で回ってボールを探す）
                self.last_see = (seen, bxy)
        if getattr(self, "vball", None) is not None:                # vgoto：行く点を「ボール」として方策に渡す（下の Team.think）
            seen, bxy = 1.0, self.vball
            self.last_see = (seen, bxy)
        elif not seen and "remember" in FIX and self.cmd[0] == "ball" and getattr(self, "stale_ball", None) is not None:
            seen, bxy = 1.0, self.stale_ball                         # remember：誰にも見えなくなったボールは、最後に見えた所にあるとして、追う役に渡す
            self.last_see = (seen, bxy)                              # （見失うと、追う役も待つ役もその場で立ったままになった）
        if not seen and "share2" in FIX and self.s1 and self.match is not None and hasattr(self.match, "teams"):
            tb = self.match.teams[self.team].ball(t, fresh=SHARE_FRESH)   # share2：味方の見たボールで学習した S1（s1y2〜）には、待つ役にも渡す
            if tb is not None:
                seen, bxy = 1.0, tb
        if self.s1:
            return seen, bxy
        if self.mode == "ts" and self.cmd[0] != "ball":             # keeper1 へ替える前：ボールを見せずに、遅くなるのを待つ
            if "kret2" in FIX and self.role == "keeper" and self.cmd[1] is not None:   # kret2：持ち場から遠い間は、持ち場を仮の「ボール」として
                P = np.asarray(self.cmd[1], float)                                    # p1a のまま歩いて戻る（見えないと渡すと、前へ歩き続けてゴールを空けた）
                u = P - p[:2]
                n = float(np.hypot(*u))
                if n > KRET2_R:
                    self.k.goal = P + u / n * 3.0
                    return 1.0, P
            return 0.0, np.zeros(2)
        return seen, bxy

    def xy(self, d):
        return d.xpos[self.k.trunk, :2].copy()

    def ball_est(self, d):
        """目で測ったボールの位置と速さ（カルマンフィルタ）。truth の時（調べるためだけ）は、見えている時の正解。なければ (None, None)。"""
        if self.k.eyes is not None:
            x = self.k.kf.x
            return (None, None) if x is None else (x[:2].copy(), x[3:5].copy())
        t = float(d.time)
        if not self.last_see[0]:                                    # 見えなくなって TRUE_HOLD 秒までは、最後に見えた位置と速さから先を読む（目の時のカルマン
            lt = getattr(self, "last_true", None)                   # フィルタと同じ。足もと 2 m より近いボールは縦の視野から外れるので、セーブの合図が
            if lt is None or t - lt[0] > TRUE_HOLD:                 # 出る前に「見えない」になり、truth ではセーブがほとんど始まっていなかった）
                return None, None
            return lt[1] + lt[2] * (t - lt[0]), lt[2].copy()
        b_, v_ = np.asarray(self.last_see[1], float), d.qvel[self.match.bv:self.match.bv + 2].copy()
        self.last_true = (t, b_.copy(), v_.copy())
        return b_, v_

    def pos_point(self, b):
        """キーパーの位置取りの点と向き：ボールと自分のゴールの真ん中を結ぶ線の上、ゴールの真ん中から DEPTH（kicker_and_keeper と同じ）。"""
        ax, G = DIR[self.team], np.array([self.gx, 0.0])
        v = np.asarray(b, float) - G
        if v[0] * ax < 0.3:
            v = np.array([ax * 0.3, v[1]])
        phi = float(np.arctan2(v[1], v[0]))
        P = G + DEPTH * np.array([np.cos(phi), np.sin(phi)])
        if (P[0] - self.gx) * ax < MIN_X:
            P[0] = self.gx + ax * MIN_X
        return P, phi

    def block_point(self, d):
        """block：自分のゴールの枠へ転がってくるボール（セーブに替えるほど速くない・まだ遠い）の通り道の、ゴールの線から DEPTH の所。
        なければ None（kicker_and_keeper の keeper_brain.block_point と同じ）。"""
        b, v = self.ball_est(d)
        if b is None:
            return None
        sp, ax = float(np.hypot(*v)), DIR[self.team]
        if sp < BLOCK_V or v[0] * ax >= -0.1:
            return None
        tt = (self.gx - b[0]) / v[0]
        if abs(b[1] + v[1] * tt) > GY + 0.2 or sp ** 2 / (2 * scene.ROLL_DECEL) < sp * tt:   # 枠の外へ・線に着く前に止まる
            return None
        x = self.gx + ax * max(DEPTH, MIN_X)
        if (b[0] - x) * ax < 0.2:                                    # もう通り過ぎた
            return None
        return np.array([x, float(np.clip(b[1] + v[1] * (x - b[0]) / v[0], -GY, GY))])

    def shot_coming(self, d):
        b, v = self.ball_est(d)
        if b is None or np.hypot(*v) < SAVE_V:
            return False
        ax = DIR[self.team]
        if v[0] * ax >= 0 or (b[0] - self.gx) * ax > SAVE_X:
            return False
        tt = (self.gx - b[0]) / v[0]
        return 0 < tt <= SAVE_T and abs(b[1] + v[1] * tt) < GY + SAVE_Y

    def s1_extra(self, d, p, yaw):
        """S1 の方策に足す観測（scripts/learn/ts_env.py の _compute_observations と同じ並び）。
        味方のキッカー（位置は伝え合う。カメラの視野の中・8 m までの時だけ「見えた」）、相手は目で見た近い 2 体。"""
        cy, sy = np.cos(yaw), np.sin(yaw)
        Ryaw = np.array([[cy, sy], [-sy, cy]])
        mt = self.match
        mate = min((b for b in mt.bots.values() if b.team == self.team and b.role == "kicker" and b is not self),
                   key=lambda b: float(np.hypot(*(b.xy(d) - p[:2]))))   # キーパーが S1 の時は、近いほうのキッカーを味方として渡す
        vis = mt.in_view(d, self, mate.xy(d), 8.0)
        rows = [(Ryaw @ (mate.xy(d) - p[:2])) * vis, [vis]]
        t = float(d.time)
        opps = sorted((c for tt, c in self.opps if t - tt < 0.1), key=lambda c: np.hypot(*(c - p[:2])))
        for i in range(2):
            if i < len(opps) and np.hypot(*(opps[i] - p[:2])) < 8.0:
                rows += [Ryaw @ (opps[i] - p[:2]), [1.0]]
            else:
                rows += [np.zeros(2), [0.0]]
        kind, pt, aim = self.cmd
        goto = 0.0 if kind == "ball" else 1.0
        kv = 0.0 if goto else (self.kick_v / 8.0)
        own = DIR[self.team] * p[:2] / np.array([FX, scene.FIELD_Y])
        return np.concatenate(rows).astype(np.float32), np.array([kv, goto, own[0], own[1]], np.float32)

    def set_mode(self, d, mode):
        if mode == self.mode:
            return
        if mode == "ts":
            self.body.release()
            self.k.release()
            d.ctrl[self.body.all_act] = self.c0
            self.k.engage()
            for k in (self.k, self.kc, self.ks, self.kp, getattr(self, "kv", None)):
                if k is not None:
                    k.actions[:] = 0.0
                    k.n, k.t_next = 0, None
        else:
            self.k.release()
            self.body.engage()
            if mode == "save" and self.mode == "ts":                 # ksave：S1 の位置取りから直にセーブへ
                self.saver.last, self.saver.phase, self.saver.gait = np.zeros(21), 0.0, 0.0
            elif mode == "save":                                     # 足踏みの位相・前の出力は keeper1 から渡す（keeper3 は keeper1 から学習した）
                self.saver.last, self.saver.phase, self.saver.gait = self.walker.last, self.walker.phase, self.walker.gait
            elif mode == "walk" and self.mode == "save":
                self.walker.last, self.walker.phase, self.walker.gait = self.saver.last, self.saver.phase, self.saver.gait
                self.walker.target = None
            elif mode == "walk":
                self.walker.reset()
                self.walker.target = None
            else:
                self.getup.start(float(d.time))
        self.prev_mode = self.mode
        self.mode, self.t_mode = mode, float(d.time)
        self.switches += 1

    def step(self, d, ball_true):
        if getattr(self, "pps_on", False):                           # ppsko：キックオフのパスとシュートの間は、pps_match.KickoffPlay が動かす
            return
        t = float(d.time)
        z = d.xpos[self.k.trunk, 2]
        down = z < FALL_Z or d.xmat[self.k.trunk][8] < 0.3
        if self.mode == "save":                                      # セーブの間は倒れてよい（1.1）。終わり方は kicker_and_keeper と同じ
            b, v = self.ball_est(d)
            dt, ax = t - self.t_mode, DIR[self.team]
            over = (dt > SAVE_MAX or b is None or np.hypot(*v) < SAVE_SLOW or v[0] * ax > 0.2 or (b[0] - self.gx) * ax < -scene.BALL_R)
            calm = np.linalg.norm(d.qvel[self.body.base_v:self.body.base_v + 2]) < SAVE_CALM and float(d.xmat[self.k.trunk][8]) > 0.9
            if dt > SAVE_MIN and over and (down or calm or dt > SAVE_MAX):
                if down:
                    self.fall_from = ("save", round(dt, 2), self.prev_mode, self.cmd[0])
                    self.set_mode(d, "getup")
                    self.t_stood = None
                else:
                    self.set_mode(d, "walk")
            else:
                if self.t_next is None or t >= self.t_next - 1e-9:
                    self.t_next = t + 0.02
                    p, yaw = self.body.pose(d)
                    self.see(d, p, yaw, ball_true)
                    if b is not None:
                        self.saver.ball = np.r_[b, v]
                    self.saver.goal = np.array([self.gx, 0.0])
                    self.saver.target = np.array([self.save_P[0][0], self.save_P[0][1], self.save_P[1]])
                    self.saver.step(d)
                return
        elif self.k1:
            if self.mode == "ts" and "k1hold" not in FIX and self.shot_coming(d):             # k1：シュートが来たら、蹴る形（蹴る強さ 4〜5・狙う所は相手のゴール）に替える。K1_HOLD 秒は続ける
                if t > self.k1_until:
                    self.match.saves.append(dict(t=round(t, 2), team=self.team))
                self.k1_until = t + K1_HOLD
        elif "k1save" in FIX and self.role == "keeper" and self.k.nobs in P1_NOBS:
            if ((self.mode == "walk" and t >= self.t_hold) or self.mode == "ts") and self.shot_coming(d):   # k1save：位置取りは今までどおり keeper1、
                if t > self.k1_until:                                                                      # セーブだけ k1 の方策（蹴る形）に替える
                    self.match.saves.append(dict(t=round(t, 2), team=self.team))
                self.k1_until = t + K1_HOLD
        elif self.saver is not None and "save" in FIX and ((self.mode == "walk" and t >= self.t_hold) or
                                                             (self.s1 and self.mode == "ts" and self.cmd[0] == "goto" and "ksave" in FIX)):
            if self.shot_coming(d):                                  # 反応の待ち SAVE_LAG の後、セーブに替える
                self.t_shot = t if self.t_shot is None else self.t_shot
                if t - self.t_shot >= SAVE_LAG - 1e-6:
                    self.t_shot = None
                    self.save_P = self.pos_point(self.ball_est(d)[0])
                    self.match.saves.append(dict(t=round(t, 2), team=self.team))
                    self.set_mode(d, "save")
                    return
            else:
                self.t_shot = None
        if self.mode != "getup" and down and not ("k1down" in FIX and self.role == "keeper" and self.mode == "ts" and t <= self.k1_until):   # k1down：セーブの間（K1_HOLD 秒）は、倒れても k2b の方策のまま
            self.fall_from = (self.mode, round(t - self.t_mode, 2), self.prev_mode, self.cmd[0])   # 記録：倒れた時の方策・替えてからの秒数・その前の方策
            self.set_mode(d, "getup")
            self.t_stood = None
        if self.mode == "getup":                                    # 替え方は kicker_and_keeper の keeper_brain.py と同じ
            if self.t_stood is None and self.getup.up(d):
                self.t_stood = t
            slow = np.linalg.norm(d.qvel[self.body.base_v:self.body.base_v + 2]) < HAND_V
            if self.t_stood is not None and t - self.t_stood >= GETUP_HOLD and (slow or t - self.t_stood >= HAND_MAX):
                self.set_mode(d, "walk")
                p, yaw = self.body.pose(d)
                self.walker.target = np.array([p[0], p[1], yaw])
                self.t_hold, self.hist = t + STAND_MAX, []
        elif self.mode == "walk" and t < self.t_hold:  # 起き上がった後：その場で落ち着くまで立つ
            p, yaw = self.body.pose(d)
            self.hist = [h for h in self.hist if h[0] >= t - STILL_T - 1e-6] + [(t, p.copy(), yaw, float(d.xmat[self.k.trunk][8]))]
            h0 = self.hist[0]
            dyaw = abs(np.arctan2(np.sin(yaw - h0[2]), np.cos(yaw - h0[2])))
            if t - self.t_mode >= max(STAND, STILL_T) and np.hypot(*(p - h0[1])) < STILL_D and dyaw < STILL_YAW and \
                    min(h[3] for h in self.hist) > STILL_UP:
                self.t_hold = t
        elif t - self.t_mode > (SETTLE if self.prev_mode is None and "settle" in FIX else MODE_MIN):
            kind, pt, aim = self.cmd
            want = "ts" if kind == "ball" or self.s1 or self.k1 else "walk"
            k1s = "k1save" in FIX and self.role == "keeper" and t <= self.k1_until
            if k1s:
                want = "ts"
            if self.s1 and self.role == "kicker" and "kwait" in FIX and kind == "goto" and pt is not None:
                dist_ = float(np.hypot(*(np.asarray(pt, float) - self.xy(d))))   # kwait：待つ所のそばに着いたら、keeper1 でその場に立って待つ
                if dist_ < (KWAIT_OUT if self.mode == "walk" else KWAIT_IN):     # （S1 の「行って待つ」は点に着いても止まらずに回り続ける）
                    want = "walk"
            if "gwalk" in FIX and self.role == "kicker" and self.why == "guard" and kind == "goto" and pt is not None:
                want = "walk"                                        # gwalk：エリアから離れる時は、遅くなったら keeper1 で点まで歩く（p2 系・S1 の行って待つは、
                                                                     # 離れる命令が 3 秒続いても線をまたぐことがあった：m0_v26_p2zb_100_ag1.1）
            if self.hold_walk and self.mode == "walk":               # kostand：相手のキックオフを待つ間は、keeper1 で立ったまま
                want = "walk"
            self.stop_walk = False
            if want == "ts" and self.mode == "walk" and self.role == "keeper" and "prestand" in FIX and not k1s:   # prestand：キーパーは、keeper1 で歩いている途中の体を渡さない。その場に止まってから渡す（キッカーにも入れると、起き上がった後の倒れが 7 → 23 に増えた）
                self.t_stop = t if self.t_stop is None else self.t_stop
                if (self.walker.gait > 0 or np.linalg.norm(d.qvel[self.body.base_v:self.body.base_v + 2]) > STOP_V) and t - self.t_stop < STOP_MAX:
                    want, self.stop_walk = "walk", True
            else:
                self.t_stop = None
            if want == "walk" and self.mode == "ts":
                self.t_slow = t if self.t_slow is None else self.t_slow
                cap = "slowcap" in FIX or (self.role == "keeper" and "kcap" in FIX)   # kcap：キーパーは長くても SLOW_MAX 秒で keeper1 に戻す（キーパーが自分だけで倒れた 93 → 549 に増えたので使わない）
                far = ("kret2" in FIX and self.role == "keeper" and pt is not None and
                       np.hypot(*(np.asarray(pt, float) - self.xy(d))) > KRET2_R and t - self.t_slow < KRET_MAX)
                if self.ks is not None and "kret" in FIX and pt is not None:   # kret：持ち場の近くへ戻るまでは S1 で歩く（長くて KRET_MAX 秒）
                    far = np.hypot(*(np.asarray(pt, float) - self.xy(d))) > KRET_R and t - self.t_slow < KRET_MAX
                    if "kbrake" in FIX:                             # 止まるまで（向きの変わる速さも見る。長くて KBRAKE_MAX 秒）
                        far = (t - self.t_slow < KBRAKE_MIN or abs(d.qvel[self.body.base_v + 5]) > KBRAKE_W) and t - self.t_slow < KBRAKE_MAX
                calm_v = KRET_V if self.ks is not None and "kret" in FIX else (KCALM_V if self.role == "keeper" else CALM_V)
                catch = self.role == "keeper" and "kcatch" in FIX and t - self.t_slow >= KCATCH_T
                if not catch and (far or np.linalg.norm(d.qvel[self.body.base_v:self.body.base_v + 2]) > calm_v and
                                  (not cap or t - self.t_slow < SLOW_MAX)):
                    want = "ts"                                     # 走っている清華大学の方策から keeper1 へは、遅くなるまで（長くて SLOW_MAX 秒）替えない
            else:
                self.t_slow = None
            vel_ = d.qvel[self.body.base_v:self.body.base_v + 2].copy()
            was_ts = self.mode == "ts"
            self.set_mode(d, want)
            if was_ts and self.mode == "walk" and self.role == "keeper" and "kcatch" in FIX:   # kcatch：p1a は見えないと 1 m/s で歩き続けるので、遅くなるのを
                sp_ = float(np.hypot(*vel_))                                               # 待たずに keeper1 に替え、進んでいる向きの少し先を目標にして受け止める
                p_, yaw_ = self.body.pose(d)
                if sp_ > 0.2:
                    self.walker.target = np.array([*(p_ + vel_ / sp_ * KCATCH_D * min(sp_, 1.0)), yaw_])
        if self.mode == "ts":
            if (self.k1 or "k1save" in FIX) and self.role == "keeper" and self.cmd[0] != "ball" and (self.k1 or t <= self.k1_until):
                if t <= self.k1_until:                                # シュートを止める・はじく（学習の場と同じく、蹴る形に替える）
                    self.k.goal, self.k.kick_v = np.array([DIR[self.team] * FX, 0.0]), SHOT_V
                else:                                                 # 位置取り：狙う所の欄に位置取りの点、蹴る強さ 0（行って待つと同じ形）
                    self.k.goal = np.array(self.cmd[1] if self.cmd[1] is not None else self.xy(d), float)
                    self.k.kick_v = 0.0
            elif self.cmd[0] == "ball":
                self.k.goal = self.clamp_aim(d, self.cmd[2]) if self.k.nobs in P1_NOBS else np.array(self.cmd[2], float)
                if not self.s1 and self.k.nobs in P1_NOBS:
                    self.k.kick_v = self.kick_v
            elif self.s1:                                            # 行って待つ：行く点を「狙う所」として渡す（S1 の学習の場と同じ）
                self.k.goal = np.array(self.cmd[1] if self.cmd[1] is not None else self.xy(d), float)
                if "gofar" in FIX and self.cmd[1] is not None:           # gofar：S1 の「行って待つ」は、点の 1〜2.5 m 手前で立ち止まる（点まで 1〜1.5 m の時の
                    e_ = self.k.goal - self.xy(d)                         # 71 %、2.5〜4 m の時の 47 % が立ち止まり）。点の GOFAR_D 先を渡して、点まで歩かせる
                    n_ = float(np.hypot(*e_))
                    if n_ > GOFAR_MIN:
                        self.k.goal = self.xy(d) + e_ / n_ * (n_ + GOFAR_D)
            self.k.step(d, ball_true=ball_true)
            if self.kv is not None:                                  # セーブの間は kv の出力を使う。ほかの間は、前回の出力を実際に使った方にそろえておく
                self.kv.goal, self.kv.kick_v = np.array([DIR[self.team] * FX, 0.0]), SHOT_V
                self.kv.step(d, ball_true=ball_true)
                if t <= self.k1_until:
                    d.ctrl[self.kv.act] = self.kv.targets
                    self.k.actions[:] = self.kv.actions
                else:
                    self.kv.actions[:] = self.k.actions
            if self.kx is not None:                                  # 蹴り出しの間は kx の出力を使う。ほかの間は、前回の出力を実際に使った方にそろえておく
                self.kx.goal, self.kx.kick_v = self.k.goal.copy(), self.k.kick_v
                self.kx.step(d, ball_true=ball_true)
                if self.cmd[0] == "ball" and not (self.kv is not None and t <= self.k1_until):
                    d.ctrl[self.kx.act] = self.kx.targets
                    self.k.actions[:] = self.kx.actions
                else:
                    self.kx.actions[:] = self.k.actions
            if self.kc is not None:
                self.kc.goal = np.array(self.cmd[2] if self.cmd[0] == "ball" else (DIR[self.team] * FX, 0.0), float)
                if self.cmd[0] == "ball" and self.kc.nobs in P1_NOBS:
                    self.kc.goal = self.clamp_aim(d, self.kc.goal)
                p1c = self.kc.nobs in P1_NOBS                # p1c：蹴る強さを選べる p1a の続き。パスも p1c の出力で、言われた強さで蹴る
                pg = ("pgoto" in FIX and p1c and self.cmd[0] == "goto" and self.cmd[1] is not None and getattr(self, "pg_ok", True))
                if pg:                                                # pgoto：行って待つも p1 系（p1g：蹴る強さ 0 が「蹴らないで点へ行って待つ」の合図）でする。
                    self.kc.goal = np.array(self.cmd[1], float)       # 狙う所の欄に行く点、ボールの欄は本物のボール。そばにロボットがいる間は S1 に任せる（pg_ok）
                    if "backarc" in FIX:                              # backarc：点が後ろ（胴の向きから BACKARC_A より外）で遠い時は、点の側の斜め前 BACKARC_R m を
                        p_, yaw_ = self.body.pose(d)                  # 先に目指して、回りながら向かう（p2 系は真後ろの点へ歩けず、立ったままになる：
                        e_ = self.kc.goal - p_                        # 種 5 の 27〜35 秒、学習の場の試験でも 5 秒で着くのは 0.04〜0.2）
                        da_ = float(np.arctan2(e_[1], e_[0])) - yaw_
                        da_ = float(np.arctan2(np.sin(da_), np.cos(da_)))
                        if np.hypot(*e_) > 1.0 and abs(da_) > BACKARC_A:
                            a_ = yaw_ + np.sign(da_ if abs(da_) < 3.0 else 1.0) * BACKARC_S
                            self.kc.goal = p_ + BACKARC_R * np.array([np.cos(a_), np.sin(a_)])
                self.kc.kick_v = 0.0 if pg else (self.kick_v if p1c else 8.0)
                self.kc.step(d, ball_true=ball_true)
                soft = "spass" in FIX and self.kick_v < 8.0 and not p1c            # spass：味方へのパスは、弱く蹴れる S1 の出力で蹴る（p1a は強くしか蹴れない）
                use_kc = (self.cmd[0] == "ball" and not soft) or pg
                if getattr(self.kc, "saw", True):
                    self.kc_seen_t = t
                if use_kc and not pg and "mixsee" in FIX and t - getattr(self, "kc_seen_t", -1e9) > MIXSEE_T:   # mixsee：p1a（横 約 90° で学習）にボールが見えていない間は、
                    use_kc = False                                                    # 広い視野で学習した S1 の出力で向き直る
                act, other = (self.kc, self.k) if use_kc else (self.k, self.kc)
                if self.kq is not None:
                    self.kq.goal, self.kq.kick_v = self.kc.goal.copy(), self.kc.kick_v
                    self.kq.step(d, ball_true=ball_true)
                    if use_kc and not pg and self.is_pass and self.cmd[0] == "ball":
                        self.kc.actions[:] = self.kq.actions
                        act = self.kq
                    else:
                        self.kq.actions[:] = act.actions
                self.act_name = ("kc" if use_kc else "k") + ("" if getattr(self.kc, "saw", True) else "-nosee") + ("-pg" if pg else "")   # 記録だけ
                if self.kp is not None:
                    self.kp.goal = self.k.goal.copy()
                    self.kp.step(d, ball_true=ball_true)
                    if self.cmd[0] == "ball" and soft:
                        self.k.actions[:] = self.kp.actions
                        act = self.kp
                    else:
                        self.kp.actions[:] = act.actions
                d.ctrl[act.act] = act.targets
                other.actions[:] = act.actions                        # 次の観測の「前回の出力」は、実際に使った方の出力にそろえる
            if self.ks is not None:
                ret = self.cmd[0] == "goto" and "kret" in FIX and t > self.k1_until
                self.ks.goal = np.array(self.cmd[1], float) if ret and self.cmd[1] is not None else self.k.goal.copy()
                if ret and "kbrake" in FIX:                           # kbrake：S1 は「止める」のにだけ使う。命令が替わった時の少し先（進んでいた向き）を
                    if self.brake_pt is None:                         # 行く点にして、遅くなったら keeper1 に渡す。持ち場へは keeper1（kturn）で戻る
                        p_, yaw_ = self.body.pose(d)
                        self.brake_pt = p_ + np.array([np.cos(yaw_), np.sin(yaw_)]) * KBRAKE_D
                    self.ks.goal = self.brake_pt.copy()
                else:
                    self.brake_pt = None
                self.ks.step(d, ball_true=ball_true)
                if (self.cmd[0] == "ball" and "ksoft" in FIX) or ret:
                    d.ctrl[self.ks.act] = self.ks.targets
                    self.k.actions[:] = self.ks.actions
                else:
                    d.ctrl[self.k.act] = self.k.targets
                    self.ks.actions[:] = self.k.actions
            return
        if self.t_next is not None and t < self.t_next - 1e-9:
            return
        self.t_next = t + 0.02
        p, yaw = self.body.pose(d)
        self.see(d, p, yaw, ball_true)                           # 目は動かし続ける
        if self.mode == "getup":
            if "gstagger" in FIX and self.match is not None and t - self.t_mode < GST_MAX:   # gstagger：そばで先に倒れたロボットが起き上がっている間は、
                me = self.xy(d)                                                              # 動かずに待つ（2 体が重なって同時に起き上がろうとして、
                if any(o is not self and o.mode == "getup" and np.hypot(*(o.xy(d) - me)) < GST_R                # 20〜45 秒かかることがあった：m0_v28_dur）
                       and (o.t_mode, o.pre) < (self.t_mode, self.pre) for o in self.match.bots.values()):
                    d.ctrl[self.body.act] = d.qpos[self.body.qadr]
                    self.getup.start(t)
                    return
            self.getup.step(d)
            return
        kind, pt, aim = self.cmd
        if t >= self.t_hold and kind == "goto":
            if ((self.s1 and not self.hold_walk) or self.stop_walk) and not ("gwalk" in FIX and self.role == "kicker" and self.why == "guard"):                       # S1 のキッカーは、S1 に渡すまでその場に立つ（keeper1 で歩き出した
                pt = None                                            # 途中で S1 に渡すと倒れた：キックオフの直後に 48 試合で 479 回）
            tgt = p if pt is None else np.asarray(pt, float)
            look = np.asarray(aim, float) if aim is not None else tgt + np.array([DIR[self.team], 0.0])
            v = look - tgt
            face = float(np.arctan2(v[1], v[0])) if np.hypot(*v) > 0.3 else yaw
            w = self.walker.target
            hop = HOP
            if self.role == "keeper" and "kcalm" in FIX:             # kcalm：キーパーは歩くほど倒れる（位置取りの間・起き上がった後）。
                hop = KHOP                                           # 目標が KDEAD より近ければ動かず、動く時も KHOP ずつ
                if w is not None and np.hypot(*(tgt - p)) < KDEAD:
                    tgt = w[:2].copy()
                    if abs(np.arctan2(np.sin(face - w[2]), np.cos(face - w[2]))) < KDEAD_YAW:
                        face = float(w[2])
            if self.role == "keeper" and "kturn" in FIX and np.hypot(*(tgt - p)) > KTURN_R:   # kturn：持ち場から遠い時は、体を持ち場の方へ向けて
                e_ = tgt - p                                                                # 前向きに大きな歩幅で戻り、着いてからボールの方へ向き直る
                face, hop = float(np.arctan2(e_[1], e_[0])), KTURN_HOP                      # （2026-12-16 に言われた。今までは後ろ向きに 0.3 m ずつ）
            near = np.hypot(*(tgt - p)) < hop
            if self.role == "keeper" and "kstep" in FIX and w is None:       # p1a・セーブから戻った直後：まずその場に立つ（すぐ向きを変えて
                self.walker.target = np.array([p[0], p[1], yaw])            # 歩くと倒れた：v8 で 48 試合 43 回）
            elif self.role == "keeper" and "kquick" in FIX and self.block_point(d) is not None:   # kquick：ボールがゴールへ転がって来ている間は、
                if np.hypot(*(tgt - p)) >= 0.1:                              # 1 歩ずつ止まらず、通り道の点へ続けて寄る（0.4 m ずれるまで動かず、
                    self.walker.target = np.array([tgt[0], tgt[1], yaw])     # 0.3 m ずつ止まりながら動くので、撃たれてもしばらく立ったままだった）
            elif self.role == "keeper" and "kstep" in FIX:                   # kstep：キーパーは 1 歩ずつ。止まってから（足踏みが止まってから）
                err = float(np.arctan2(np.sin(face - yaw), np.cos(face - yaw)))   # 次の目標を置き、向きも 1 回に KYAW まで（起き上がった後、
                dist_ = float(np.hypot(*(tgt - p)))                              # 大きく向きを変えながら歩いて倒れ直していた）
                if self.walker.gait == 0 and (dist_ >= KDEAD or abs(err) >= KDEAD_YAW):
                    e = tgt - p
                    c = p + e / max(dist_, 1e-6) * min(hop, dist_) if dist_ >= KDEAD else p
                    self.walker.target = np.array([c[0], c[1], yaw + float(np.clip(err, -KYAW, KYAW))])
            elif w is None or np.hypot(*(w[:2] - p)) < HOP_REACH or (near and np.hypot(*(tgt - w[:2])) > POS_STEP):
                e = tgt - p                                           # keeper1 は 1 m より遠くへ続けて歩くと倒れた。HOP ずつ区切って止まりながら行く
                n = float(np.hypot(*e))
                c = p + e / max(n, 1e-6) * min(hop, n)
                self.walker.target = np.array([c[0], c[1], face])
            elif abs(np.arctan2(np.sin(face - w[2]), np.cos(face - w[2]))) > POS_YAW:
                self.walker.target[2] = face
        if self.walker.target is None:                                # 歩く命令がまだない：その場に立つ
            self.walker.target = np.array([p[0], p[1], yaw])
        self.walker.step(d)


class Team:
    """1 チームの頭脳。ボールの位置は、味方が目で測ったうちで一番新しいもの。"""

    def __init__(self, team, bots, rng):
        self.team, self.rng = team, rng
        self.kickers = [b for b in bots if b.role == "kicker"]
        self.keeper = next(b for b in bots if b.role == "keeper")
        self.dir = DIR[team]
        self.chaser = None
        self.aim_y = 0.0
        self.passing = None
        self.pp = None                                               # ppsko：キックオフのパスとシュート（pps_match.KickoffPlay）

    def opps(self, t):
        """味方が目で見た相手の位置（近いものはまとめる）。"""
        out = []
        for b in self.kickers + [self.keeper]:
            for tt, c in b.opps:
                if t - tt < OPP_STALE and all(np.hypot(*(c - o)) > 0.7 for o in out):
                    out.append(c)
        return out

    def spread(self, P, k, d, opps):
        """待つ所 P を、味方（の今の位置）と見えた相手から SPREAD 離す。"""
        P = np.array(P, float)
        if "spread" not in FIX:
            return P
        others = [b.xy(d) for b in self.kickers + [self.keeper] if b is not k] + list(opps)
        for _ in range(3):
            for o in others:
                v = P - o
                n = float(np.hypot(*v))
                if n < SPREAD:
                    P = o + (v / n if n > 1e-6 else np.array([0.0, 1.0])) * SPREAD
        P[0] = float(np.clip(P[0], -LIM_X, LIM_X))
        P[1] = float(np.clip(P[1], -scene.FIELD_Y + 0.6, scene.FIELD_Y - 0.6))
        return P

    def ball(self, t, fresh=BALL_STALE):
        b = max(self.kickers + [self.keeper], key=lambda b: b.seen_t)
        return b.seen_xy if b.seen_xy is not None and t - b.seen_t < fresh else None

    def think(self, d, ref):
        t = float(d.time)
        B = self.ball(t)
        mem = None
        if B is None and "remember" in FIX:                         # remember：REMEMBER_T 秒までは、最後に見えた所を覚えておく。味方がそこへ着いても
            last = max(self.kickers + [self.keeper], key=lambda b: b.seen_t)   # 見えなければ、もうないとして忘れる
            if last.seen_xy is not None and t - last.seen_t < REMEMBER_T and last.seen_t > getattr(self, "forgot_t", -1e9):
                if any(not k.fallen and np.hypot(*(k.xy(d) - last.seen_xy)) < 1.0 for k in self.kickers + [self.keeper]):
                    self.forgot_t = last.seen_t
                else:
                    B = mem = last.seen_xy.copy()
        for b_ in self.kickers + [self.keeper]:
            b_.stale_ball = mem
        opp_goal = np.array([self.dir * FX, 0.0])
        own_gx = own_goal_x(self.team)
        home = np.array([own_gx + self.dir * 0.8, 0.0])
        if B is None:
            for k in self.kickers:
                k.cmd = ("goto", None, None)
            self.keeper.cmd = ("goto", home, opp_goal)
            if "stale" in FIX:                                        # stale：見失ったら、追う役は最後に見えた所へ歩いて行く（その場で立っていた）
                Bl = self.ball(t, fresh=STALE_T)
                ch = self.chaser if self.chaser is not None and not self.chaser.fallen else None
                if Bl is not None and ch is not None and not any_area(Bl, 0.3) and np.hypot(*(Bl - ch.xy(d))) > 1.2:
                    ch.cmd, ch.why = ("goto", np.asarray(Bl, float), None), "lost"
            if "klost" in FIX:                                        # klost：誰もボールを見ていない時、キーパーは持ち場で左・右のゴールの線の端を順に見る
                self.t_lost = t if getattr(self, "t_lost", None) is None else self.t_lost   # （前を向いたままだと、自分の真横より後ろ＝ゴールの線のそばのボールが見えない）
                if t - self.t_lost > 1.0:
                    i = int((t - self.t_lost - 1.0) / LOST_T) % 2
                    self.keeper.cmd = ("goto", home, np.array([own_gx, 4.5 if i == 0 else -4.5]))
            if "lost" in FIX:                                         # lost：誰もボールを見ていない時は、探す。キーパーは持ち場で左の隅・前・右の隅を順に見る
                self.t_lost = t if getattr(self, "t_lost", None) is None else self.t_lost   # （前を向いたままだと、自分のエリアの横・隅のボールが見えず、
                i = int((t - self.t_lost) / LOST_T) % 4                                   # 止まったボールに誰も行かない時間の 14 % がこの形だった）
                look = [np.array([own_gx + self.dir * 1.0, 4.5]), opp_goal, np.array([own_gx + self.dir * 1.0, -4.5]), opp_goal][i]
                self.keeper.cmd = ("goto", home, look)
                for k in self.kickers:                                # キッカーは 1 体が自分の陣地、もう 1 体が相手の陣地へ歩く（歩く向きを見ることになる）
                    if not k.fallen:
                        sx = -self.dir if k.num == 1 else self.dir
                        k.cmd, k.why = ("goto", np.array([sx * LOST_X, LANE_Y[(self.team, k.num)]]), None), "lost"
            return
        self.t_lost = None
        # 待つ：相手のキックオフ・相手のキーパーのキープ・相手の再開（A8）
        hold_off = ref.must_wait(self.team)
        # キーパー
        kzone = False
        if "kzone" in FIX and not hold_off and big_area(B, own_gx):   # kzone：キーパーエリア（3 m × 6 m）の中のボールは、味方のキッカーより近ければ
            kd = float(np.hypot(*(self.keeper.xy(d) - B)))          # キーパーが取りに行く（2026-12-18 に言われた：近くのボールを見ているだけだった）
            md = min((float(np.hypot(*(k.xy(d) - B))) for k in self.kickers if not k.fallen), default=99.0)
            kzone = (kd < md + (KZONE_HYS if self.keeper.cmd[0] == "ball" else -KZONE_HYS)) and not self.keeper.fallen
        kfast = False
        if "kslow" in FIX:                                          # kslow：ボールが自分のゴールへ KSLOW_V より速く向かっている間は、取りに行かず、
            be_, ve_ = self.keeper.ball_est(d)                      # 位置取り・セーブのままでいる（シュートがエリアに入った所で「蹴り出し」に替わり、
            kfast = be_ is not None and ve_[0] * self.dir < -KSLOW_V and np.hypot(*(be_ - self.keeper.xy(d))) > KSLOW_D   # KSLOW_D より近くまで来たら、ボールへ足を出す（取りに行く）
        pocket = lambda gx_: "kcorner" in FIX and np.sign(B[0]) == np.sign(gx_) and abs(B[0]) > FX - KCORNER_X and abs(B[1]) >= AREA_Y + AREA_KEEP_OUT   # kcorner：エリアの横の隅（奥の板から KCORNER_X m）の
        self.pocket_any = pocket(FX) or pocket(-FX)                 # ボールは、守る側のキーパーが蹴り出す。キッカーは両チームとも寄らない（エリアをよける幅を取ると、隅のボールに
        if (in_area(B, own_gx, AREA_KEEP_OUT if "band" in FIX else 0.0) or kzone or pocket(own_gx)) and not hold_off and not kfast:   # 寄る道がなくなり、1 試合 18 秒誰も触れなかった：m0_v27c_p2zb_100）        # エリアの中と、キッカーが行かないエリアのすぐ外（⑫）はキーパーが蹴り出す
            aim = opp_goal
            if self.keeper.k.nobs in P1_NOBS:
                self.keeper.kick_v = SHOT_V
            if "kclear" in FIX and (B[0] - own_gx) * self.dir < WALL_NEAR:   # kclear：後ろの板・ゴールの線のそばのボールは、前へは蹴れない（ボールと板の間に
                side = np.sign(B[1]) if abs(B[1]) > 0.3 else 1.0             # 入ろうとして板に当たって倒れた）。板に沿って、少し前の外側へ蹴る
                aim = np.array([B[0] + self.dir * 1.5, side * scene.FIELD_Y])
            elif "kpass" in FIX:                                      # kpass：キーパーは相手のゴールへ直接蹴らず、前にいる味方のキッカーへパスする（⑨）
                ms = [k for k in self.kickers if not k.fallen and (k.xy(d)[0] - B[0]) * self.dir > 1.5]
                if ms:
                    aim = max(ms, key=lambda k: (k.xy(d)[0] - B[0]) * self.dir).xy(d)
                    if "kwide" in FIX and "ksoft" not in FIX:                                # kwide：p1a は強くしか蹴れず、味方を狙ったボールがそのまま相手のゴールに入っていた
                        aim = np.array([self.dir * FX, (np.sign(aim[1]) or 1.0) * KWIDE_Y])   # （v8 の体・足の点 45 のうち 32）。味方の側の、ゴールの外側を狙う
                    if "kside" in FIX:                                # kside：奥の板を狙うと、10 m/s のボールが跳ね返って自分のゴールまで戻ることがあった
                        aim = np.array([self.dir * KSIDE_X, (np.sign(aim[1]) or 1.0) * scene.FIELD_Y])   # （v10 の自分のゴールへの点のうち 20）。横の板の、相手の陣地の所を狙う
                else:                                                 # 味方が前にいない：外側の前へ
                    aim = np.array([B[0] + self.dir * 5.0, (np.sign(B[1]) or 1.0) * 3.0])
            if "kmate" in FIX and not ("kclear" in FIX and (B[0] - own_gx) * self.dir < WALL_NEAR):   # kmate：キーパーは味方のキッカーのいる所へ蹴る
                ms = [k for k in self.kickers if not k.fallen]                                       # （2026-12-17 に言われた：横の壁へ蹴らず、味方へ渡す向きに蹴る）
                fw = [k for k in ms if (k.xy(d)[0] - B[0]) * self.dir > 1.0]
                if fw or ms:                                          # 前にいる味方のうち、ボールに近いほう。前にいなければ、近いほうの味方
                    m_ = min(fw or ms, key=lambda k: float(np.hypot(*(k.xy(d) - B))))
                    aim = m_.xy(d).copy()
                    self.kpass_to = m_.pre
                    if self.keeper.k.nobs in P1_NOBS:
                        self.keeper.kick_v = pass_v(float(np.hypot(*(aim - B))))
                else:
                    aim = np.array([B[0] + self.dir * 5.0, 0.0])
            self.keeper.cmd = ("ball", None, aim)
        else:
            if self.keeper.k1:                                        # k1 の学習の場と同じ位置取り：ゴールの真ん中からボールの方へ 0.8 m。
                G = np.array([own_gx, 0.0])                           # 線から 0.3 m より前・ポストの 0.2 m 内側まで
                e = B - G
                P = G + e / max(float(np.hypot(*e)), 1e-6) * 0.8
                P[0] = own_gx + self.dir * max((P[0] - own_gx) * self.dir, 0.3)
                P[1] = float(np.clip(P[1], -(GY - 0.2), GY - 0.2))
                if "k1block" in FIX:                                  # k1block：ボールが自分のゴールへ 1.0 m/s より速く向かい、線で ±(GY＋0.2) に来る時は、
                    be, ve = self.keeper.ball_est(d)                  # ボールの通り道と「線の 0.5 m 前」の交わる所を点にする（k1d の学習の場と同じ）
                    if be is not None and ve[0] * self.dir < -1.0:
                        tt = (own_gx - be[0]) / ve[0]
                        if tt > 0 and abs(be[1] + ve[1] * tt) < GY + 0.2:
                            xb = own_gx + self.dir * 0.5
                            tb = (xb - be[0]) / ve[0]
                            if tb > 0:
                                P = np.array([xb, float(np.clip(be[1] + ve[1] * tb, -(GY - 0.2), GY - 0.2))])
                self.keeper.cmd = ("goto", P, B)
            elif "save" in FIX:                                       # セーブの方策を学習した時と同じ位置取り
                bp_ = self.keeper.block_point(d) if "block" in FIX else None
                self.keeper.cmd = ("goto", self.keeper.pos_point(B)[0] if bp_ is None else bp_, B)
            else:
                ky = float(np.clip(B[1] * 0.4, -1.0, 1.0))
                self.keeper.cmd = ("goto", np.array([own_gx + self.dir * 0.8, ky]), B)
        if "kunstick" in FIX and not self.keeper.fallen:            # kunstick：キーパーがボールへ寄る命令のまま KUS_T 秒ほとんど動かず、ボールにも届いていない時は、
            kp_ = self.keeper.xy(d)                                 # KUS_GO 秒だけゴールの前へ戻ってから寄り直す（奥の板に体を押しつけたまま止まり、ゴールエリアの中の
            hs = [x for x in getattr(self, "kus_hist", []) if t - x[0] <= KUS_T] + [(t, kp_.copy(), self.keeper.cmd[0])]   # ボールに 60 秒誰も触れなかった：
            self.kus_hist = hs                                      # 目の試合 m0_v28_eyes の種 4）
            if t < getattr(self, "kus_until", -1.0):
                self.keeper.cmd = ("goto", np.array([own_gx + self.dir * 1.2, float(np.clip(kp_[1] * 0.3, -0.8, 0.8))]), B)
            elif (t - hs[0][0] > KUS_T - 0.2 and all(x[2] == "ball" for x in hs) and max(np.hypot(*(x[1] - kp_)) for x in hs) < 0.25
                  and np.hypot(*(B - kp_)) > 0.7):
                self.kus_until, self.kus_hist = t + KUS_GO, []
        # キッカー
        for k in self.kickers:
            k.is_pass = False
        up = [k for k in self.kickers if not k.fallen]
        if not up:
            return
        dist = {k.pre: float(np.hypot(*(k.xy(d) - B))) for k in up}
        best = min(up, key=lambda k: dist[k.pre])
        swap, dsel = CHASE_SWAP, dist
        if "predchase" in FIX:                                      # predchase：転がっているボールは、PRED_T 秒先の位置に近いほうを追う役にする
            h = [x for x in getattr(self, "p_hist", []) if t - x[0] < 0.4] + [(t, B.copy())]   # （今の位置で 1.5 m 近くなるまで替えなかったので、
            self.p_hist = h                                         # ボールやパスが来ても、近くに来るまで立ったままだった）
            if t - h[0][0] > 0.15:
                vb = (B - h[0][1]) / (t - h[0][0])
                sp_ = float(np.hypot(*vb))
                if sp_ > PRED_V:
                    tt_ = min(PRED_T, sp_ / 0.643)                  # 止まるまでの時間より先は見ない
                    Bp = B + vb * tt_ - 0.5 * 0.643 * tt_ ** 2 * vb / sp_
                    Bp[0], Bp[1] = float(np.clip(Bp[0], -FX + 0.3, FX - 0.3)), float(np.clip(Bp[1], -scene.FIELD_Y + 0.3, scene.FIELD_Y - 0.3))
                    dsel = {k.pre: float(np.hypot(*(k.xy(d) - Bp))) for k in up}
                    best = min(up, key=lambda k: dsel[k.pre])
                    swap = PRED_SWAP
        if "kfollow" in FIX or "kfollow2" in FIX:                   # kfollow：自分で蹴った（そばのボールが急に離れていった）追う役は、KFOLLOW_T 秒は追う役のまま、
            h = [x for x in getattr(self, "f_hist", []) if t - x[0] < 0.4] + [(t, B.copy())]   # ボールの後ろから追い続ける（蹴るたびに追う役が替わり、蹴った選手は
            self.f_hist = h                                         # 後ろの「受ける所」へ向きを変えて一回りしていた。2026-12-19 に言われた）
            c = self.chaser
            if c is not None and c in up and t - h[0][0] > 0.15 and not (getattr(self, "pass_mem", None) is not None and t - self.pass_mem[0] < 1.5):
                v = (B - h[0][1]) / (t - h[0][0])
                e = B - c.xy(d)
                if np.hypot(*v) > 1.5 and np.hypot(*(h[0][1] - c.xy(d))) < 0.9 and float(v @ e) > 0:
                    self.follow_st = (t + KFOLLOW_T, c.pre)
            fs = getattr(self, "follow_st", None)
            if fs is not None and t < fs[0] and self.chaser is not None and self.chaser.pre == fs[1] and self.chaser in up:
                best, swap = self.chaser, 99.0
        if "recv" in FIX:                                           # recv：味方がパスを蹴ったら（ボールが受け手の方へ 1.5 m/s より速く動き出したら）、
            h = [x for x in getattr(self, "b_hist", []) if t - x[0] < 0.4] + [(t, B.copy())]   # 受け手をすぐ追う役にする（パスが来ても、いちばん近くなるまで待つ役のまま立っていた）
            self.b_hist = h
            rc = getattr(self, "recv_st", None)
            if getattr(self, "pass_mem", None) is not None and t - self.pass_mem[0] < 1.5 and t - h[0][0] > 0.15:
                v = (B - h[0][1]) / (t - h[0][0])
                m_ = next((k for k in up if k.pre == self.pass_mem[1]), None)
                if m_ is not None and np.hypot(*v) > 1.5:
                    e = m_.xy(d) - B
                    if float(v @ e) / max(float(np.hypot(*v) * np.hypot(*e)), 1e-6) > 0.6:
                        rc = self.recv_st = (t + RECV_T, m_.pre)
            if rc is not None and t < rc[0]:
                m_ = next((k for k in up if k.pre == rc[1]), None)
                if m_ is not None:
                    best = m_
                    if self.chaser is not m_:
                        self.chaser = m_
                        self.aim_y = float(self.rng.uniform(-AIM_Y, AIM_Y))
        if self.chaser is None or self.chaser.fallen or self.chaser not in up or dsel[best.pre] < dsel[self.chaser.pre] - swap:
            if best is not self.chaser:
                self.aim_y = float(self.rng.uniform(-AIM_Y, AIM_Y))
            self.chaser = best
        mate = next((k for k in up if k is not self.chaser), None)
        near_area = any_area(B, AREA_KEEP_OUT) or (kzone and not kfast) or getattr(self, "pocket_any", False)             # kzone：キーパーが取りに行く間、味方のキッカーは受ける所で待つ
        if "noarea" in FIX:                                         # noarea：キッカーが入れない所をなくす（本物の決まりにはない。2026-12-18 に言われた）。
            near_area = False                                       # キーパーは、ゴール前（AREA_D・AREA_Y・M0_BAND）のボールを自分でも取りに行く
        if ATT_BAND < AREA_KEEP_OUT:                                # 相手のエリアのそばのボールは、線から ATT_BAND より外なら追ってよい（シュートのこぼれ球を追う。
            near_area = in_area(B, own_gx, AREA_KEEP_OUT) or in_area(B, -own_gx, ATT_BAND)   # 自分のエリアのそばは、今までどおりキーパーに任せる）
        opps = self.opps(t)
        opp_d = min((float(np.hypot(*(o - B))) for o in opps), default=99.0)
        dm = DEFEND_MARGIN - (DEFEND_HYS if getattr(self, "was_defend", False) else 0.0)   # ゆずり始めたら、DEFEND_HYS だけ自分が近くなるまでゆずり続ける
        defend = "defend" in FIX and dist[self.chaser.pre] > DEFEND_NEAR and opp_d < dist[self.chaser.pre] - dm and opp_d < DEFEND_OPP
        if "kfollow2" in FIX:                                       # kfollow2：自分で蹴った後 KFOLLOW_T 秒は、ゆずらずに追い続ける（蹴った後の 3 秒に半回りより多く
            fs = getattr(self, "follow_st", None)                   # 回った蹴りは 25 %、その中でいちばん多いのが「追う → ゆずる」：m0_v25_p2w_100_t3）
            if fs is not None and t < fs[0] and self.chaser.pre == fs[1]:
                defend = False
        self.was_defend = defend
        if "defko" in FIX and ((ref.kickoff == self.team and not ref.kick_touched) or ref.restart == self.team):
            defend = False                                          # defko：自分のキックオフ・再開の時は、ゆずらない（相手は決まりで寄れない）
        if "defmax" in FIX:                                         # defmax：ゆずって（defend）いる間にボールが DEFMAX_T 秒動かなければ、DEFMAX_GO 秒は取りに行く
            st = getattr(self, "def_st", None)                      # （両方のチームがゆずり合って、止まったボールに誰も行かないことがあった）
            if st is None or np.hypot(*(B - st[1])) > 0.3 or not defend:
                st = (t, B.copy())
            self.def_st = st
            if t - st[0] > DEFMAX_T:
                self.def_go = t + DEFMAX_GO
            if t < getattr(self, "def_go", -1.0):
                defend = False
                self.def_st = (t, B.copy())
        force = False
        if "force" in FIX:                                          # force：ボールが FORCE_T 秒止まったままで、追う役が 1 m 以内にいない時は、追う役は
            fs = getattr(self, "force_st", None)                    # 「エリアから離れる」「ゆずる」「キーパーに任せる（エリアの線の外）」をやめて、まっすぐ取りに行く
            if fs is None or np.hypot(*(B - fs[1])) > 0.3:          # （板のそば・エリアの横で、行っては戻るのをくり返して、ボールが止まったままになった）
                fs = (t, B.copy())
            self.force_st = fs
            in_true = any_area(B, 0.0)
            force = (t - fs[0] > (FORCE_T if not near_area else FORCE_T_BAND) and not in_true and not hold_off)
            if force:
                defend = False
        for k in up:
            kp = k.xy(d)
            k.hold_walk = False
            if "apart" in FIX:                                        # apart：ほかのロボットと APART_D より近いまま APART_T 秒たったら、
                others = [b.xy(d) for b in self.kickers + [self.keeper] if b is not k] + list(opps)   # ボールから遠いほうが APART_R 離れる（APART_HOLD 秒）
                o = min(others, key=lambda q: float(np.hypot(*(q - kp)))) if others else None
                close = o is not None and np.hypot(*(o - kp)) < APART_D
                k.t_close = (t if k.t_close is None else k.t_close) if close else None
                if close and t - k.t_close > APART_T and np.hypot(*(kp - B)) > np.hypot(*(o - B)):
                    e = kp - o
                    k.apart = (t + APART_HOLD, kp + e / max(float(np.hypot(*e)), 1e-6) * APART_R)
                    k.t_close = None
                if k.apart is not None and t < k.apart[0]:
                    P = k.apart[1].copy()
                    P[0], P[1] = float(np.clip(P[0], -LIM_X, LIM_X)), float(np.clip(P[1], -scene.FIELD_Y + 0.6, scene.FIELD_Y - 0.6))
                    k.cmd, k.why = ("goto", P, B), "apart"
                    continue
                k.apart = None
            if "matedown" in FIX and k is self.chaser:                # matedown：倒れている味方がボールのそばにいる間は、突っ込まずに手前で待つ
                dn = [b for b in self.kickers + [self.keeper] if b is not k and b.fallen and np.hypot(*(b.xy(d) - B)) < 0.8]
                if dn and dist[k.pre] > 1.0:
                    g = np.array([own_gx, 0.0]) - B
                    k.cmd, k.why = ("goto", B + g / max(float(np.hypot(*g)), 1e-6) * DEFEND_R, B), "matedown"
                    continue
            fk = force and k is self.chaser
            if "chasego" in FIX and k is self.chaser and not near_area and not hold_off and not any_area(B, AREA_GUARD):
                fk = True                                           # chasego：ボールがエリアから離れていれば、追う役は「エリアから離れる」をせずに、そのまま追う
            if "noarea" not in FIX and not (fk and "chasego" in FIX) and any_area(kp, 0.0 if fk else 0.1 if "guard2" in FIX and k is self.chaser and not near_area and not hold_off else AREA_GUARD + self.guard_extra(d, k, kp)):   # エリアのそば：エリアから離れる（A5）。guard2：エリアの外のボールを追う役は、線の 0.1 m 手前まで寄ってよい（0.5 m で追い返すと、線のそばのボールへ行っては戻るのをくり返して、ボールが止まったままになった）
                gx = FX if kp[0] > 0 else -FX
                out = np.array([np.sign(gx) * LIM_X, float(np.clip(kp[1], -scene.FIELD_Y + 0.8, scene.FIELD_Y - 0.8))])
                if abs(kp[1]) > AREA_Y - 0.2:                           # エリアの横にいる：横へ出る
                    out = np.array([kp[0], np.sign(kp[1]) * (AREA_Y + (1.6 if "pgoto" in FIX else 1.0))])
                if "gfar" in FIX:                                       # gfar：離れる先を遠くにする（S1 の行って待つは近い点へ歩かず、離れる命令が 3 秒続いても
                    out = np.array([np.sign(gx) * (LIM_X - GFAR_D), out[1]]) if abs(kp[1]) <= AREA_Y - 0.2 else np.array([kp[0] - np.sign(gx) * 1.0, np.sign(kp[1]) * (AREA_Y + 1.6 + GFAR_D)])   # 線をまたいでいた）
                    out[1] = float(np.clip(out[1], -scene.FIELD_Y + 0.8, scene.FIELD_Y - 0.8))
                k.cmd, k.why = ("goto", out, B), "guard"
            elif (hold_off or near_area) and not fk:
                k.cmd = ("goto", self.spread(self.standoff(B, k, near_area), k, d, opps), B)
                k.why = "wait" if hold_off else "area"
                k.hold_walk = ("kostand" in FIX and hold_off and ref.kickoff is not None and not ref.kick_touched
                               and k.mode == "walk" and dist[k.pre] >= 2.0)
                if k.hold_walk:                                       # もう 2 m 離れている：その場に立って待つ
                    k.cmd = ("goto", None, B)
                continue
            elif k is self.chaser and defend:                         # 相手のほうが近い：ボールと自分のゴールの間に立つ（⑪）
                g = np.array([own_gx, 0.0]) - B
                P = B + g / max(float(np.hypot(*g)), 1e-6) * DEFEND_R
                k.cmd, k.why = ("goto", self.spread(P, k, d, []), B), "defend"
            elif (k is self.chaser and "kopass" in FIX and ref.kickoff == self.team and not ref.kick_touched and mate is not None
                  and t - ref.kick_t < KOPASS_T and (mate.xy(d)[0] - B[0]) * self.dir < KOPASS_AHEAD):
                k.cmd, k.why = ("goto", B + np.array([-self.dir * 0.8, 0.0]), B), "kohold"   # kopass：自分のキックオフは、味方が KOPASS_AHEAD m 前へ出るまで（長くて KOPASS_T 秒）
            elif k is self.chaser:                                                    # ボールの後ろで待ってから、パスで始める（相手は 2 m 離れて待つ決まりなので、じゃまされない）
                aim = np.array([self.dir * FX, self.aim_y])
                self.passing = None
                if mate is not None:
                    mp = mate.xy(d)
                    ahead = (mp[0] - B[0]) * self.dir
                    if ahead > 2.0 and np.hypot(*(opp_goal - B)) > 6.0 and np.hypot(*(opp_goal - mp)) < np.hypot(*(opp_goal - B)) - 2.0:
                        aim_p = mp + np.array([self.dir * (PSTOP_LEAD if "pstop" in FIX else PASS_LEAD), 0.0])     # 味方の少し前へパス
                        if not ("plane" in FIX and self.lane_blocked(B, aim_p, opps)):   # plane：パスの道に相手がいれば、パスせずにゴールを狙う
                            aim = aim_p
                            self.passing = mate.pre
                            self.pass_mem = (t, mate.pre)
                k.is_pass = self.passing is not None
                ps_ = self.passing is not None if "pfix" in FIX else bool(self.passing)   # pfix：青の 1 体目の名前の頭は ""（空）で、bool では「パスしない」になり、
                k.kick_v = 3.5 if ps_ else 8.0                   # S1 の方策の蹴る強さ（パスは 3〜4 m/s で学習）
                if k.kc is not None and k.kc.nobs in P1_NOBS:    # p1c：パスは味方までの距離で強さを決める。シュートは SHOT_V
                    k.kick_v = pass_v(float(np.hypot(*(aim - B)))) if ps_ else SHOT_V
                    if "pstop" in FIX and ps_:                   # pstop：受け手の所でほぼ止まる強さ（今のパスは 3.8 m/s ほどで、受け手の所を 3 m/s 近くで通りすぎる）
                        k.kick_v = float(np.clip(PSTOP_K * np.sqrt(PSTOP_END ** 2 + 2 * 0.643 * float(np.hypot(*(aim - B)))), PSTOP_MIN, PASS_MAX))
                if "hpass" in FIX and ps_:                       # hpass：パスも p1a で強く蹴り、ゴール前で待つ味方の所を狙う
                    k.kick_v = 8.0                                        # （S1 の弱いパスは、追う力が弱くて相手に先に取られ、届くのが 1 試合 0.1 回だった）
                    aim = mate.xy(d)
                if "wallin" in FIX:                                       # wallin（p2w 用）：板のそば・隅のボールは、中の点へパスの強さで出す
                    wx, wy = FX - abs(B[0]), scene.FIELD_Y - abs(B[1])    # （2026-12-19 に言われた：隅のボールをうまく扱えない。学習の場と同じ狙い方）
                    sx, sy = (np.sign(B[0]) or 1.0), (np.sign(B[1]) or 1.0)
                    e_ = None
                    if wx < WALL_K and wy < WALL_K:                       # 隅：競技場の真ん中の方へ
                        e_ = -B / max(float(np.hypot(*B)), 1e-6)
                    elif wy < WALL_K:                                     # 横の板：攻める向きと中への向きの間（斜め 45°）
                        e_ = np.array([self.dir, -sy]) / np.sqrt(2.0)
                    elif wx < WALL_K and abs(B[1]) > GY + 0.3:            # 奥の板（ゴールの口の外）：中への向きと、真ん中へ寄る向きの間
                        e_ = np.array([-sx, -sy]) / np.sqrt(2.0)
                    if e_ is not None:
                        aim = B + e_ * 4.5
                        k.kick_v, self.passing = 3.0, None
                if "wallaim" in FIX:                                      # wallaim：板のそばのボールは、ボールと板の間に立てないので、狙う向きを変える
                    wx, wy = FX - abs(B[0]), scene.FIELD_Y - abs(B[1])    # （隅のボールに、どちらのチームも蹴れる向きから寄れず、試合の終わりまで止まっていた）
                    sx, sy = (np.sign(B[0]) or 1.0), (np.sign(B[1]) or 1.0)
                    if wx < WALL_K and wy < WALL_K:                       # 隅：中から隅へ蹴って、跳ね返らせる
                        aim = B + np.array([sx, sy]) * 2.0
                        k.kick_v, self.passing = max(k.kick_v, 5.0), None
                    elif wy < WALL_K:                                     # 横の板：蹴る向きの反対側（立つ所）が板に近すぎる時は、板に沿って前へ
                        u = (aim - B) / max(float(np.hypot(*(aim - B))), 1e-6)
                        if abs(B[1] - u[1] * 0.45) > scene.FIELD_Y - 0.3:
                            aim = np.array([B[0] + self.dir * 3.0, B[1] - sy * 0.3])
                            self.passing = None
                    elif wx < WALL_K:                                     # 奥の板（エリアの外）：板に沿って、真ん中の側へ
                        u = (aim - B) / max(float(np.hypot(*(aim - B))), 1e-6)
                        if abs(B[0] - u[0] * 0.45) > FX - 0.3:
                            aim = np.array([B[0] - sx * 0.3, B[1] - sy * 3.0])
                            self.passing = None
                if "corner" in FIX and abs(B[0]) > FX - CORNER_X and abs(B[1]) > AREA_Y + CORNER_Y:   # corner：エリアの横・奥の板のそば（隅）のボールは、立つ所がエリアから遠い側に
                    sy = np.sign(B[1]) or 1.0                             # なる向きへ蹴る（ゴールを狙うと、立つ所が板の外かエリアの側になり、エリアをよける命令と
                    if np.sign(B[0]) == self.dir:                         # 行き来して、隅のボールに 1 試合 24 秒誰も触れなかった：m0_v26_p2zb_100_b15g12_route_gfar）
                        aim = B + np.array([self.dir * 0.45, -sy * 0.89]) * 4.0      # 相手の側：奥の板へ斜めに当てて、ゴールの前へ出す（立つ所は外側）
                        k.kick_v = 3.5
                    else:
                        aim = B + np.array([self.dir * 0.5, sy * 0.87]) * 4.0        # 自分の側：横の板へ斜めに当てて、前へ出す
                        k.kick_v = SHOT_V
                    self.passing = None
                k.cmd, k.why = ("ball", None, aim), "chase"
            else:
                P_ = self.support(B, k)
                if "kopass" in FIX and ref.kickoff == self.team and not ref.kick_touched and (k.xy(d)[0] - B[0]) * self.dir < 0.8:
                    P_ = B + np.array([self.dir * 1.2, np.sign(LANE_Y[(self.team, k.num)]) * 1.8])   # kopass：受け手は、ボールの横 1.8 m を通って前へ出る（まっすぐ行くとボールに当たり、キックオフが終わっていた）
                if "smove" in FIX:                                    # smove：受ける所で立って待たず、所のまわり（前後 SMOVE_R・横 SMOVE_R × 1.3）を SMOVE_T 秒で 1 周、動き続ける
                    ph_ = 2 * np.pi * t / SMOVE_T + (0.0 if k.num == 1 else np.pi) + (0.0 if self.team == BLUE else np.pi / 2)   # （「ボールから離れてただ立っている」2026-12-19 に言われた）
                    P_ = P_ + SMOVE_R * np.array([np.cos(ph_), 1.3 * np.sin(ph_)])
                k.cmd, k.why = ("goto", self.spread(P_, k, d, opps), B), "support"

        if "aroute" in FIX:                                         # aroute：追う役からボールへのまっすぐの道がゴールエリア（＋ROUTE_M）を横切る時は、
            for k in up:                                            # エリアの角の外（ボールの側）を先に目指して回る（隅のボールへ行く時に、エリアの角を横切っていた）
                if k.cmd[0] != "ball" or any_area(B, 0.0):
                    continue
                kp = k.xy(d)
                if "corner" in FIX and abs(B[0]) > FX - CORNER_X and abs(B[1]) > AREA_Y + CORNER_Y and abs(kp[1]) > AREA_Y + AREA_GUARD + 0.1:
                    continue                                        # corner：隅のボールで、もうエリアの横の外にいる時は、回らずにそのまま寄る
                if any(any_area(kp + (B - kp) * f_, ROUTE_M) for f_ in np.linspace(0.0, 1.0, 9)[1:-1]) and not any_area(kp, AREA_GUARD):
                    gx_ = np.sign(B[0] if abs(B[0]) > abs(kp[0]) else kp[0]) or 1.0
                    sy_ = np.sign(B[1]) if abs(B[1]) > AREA_Y else (np.sign(kp[1]) or 1.0)
                    wp = np.array([gx_ * (FX - AREA_D - ROUTE_M - ROUTE_W), sy_ * (AREA_Y + ROUTE_M + ROUTE_W)])
                    if abs(B[1]) > AREA_Y + ROUTE_M and abs(kp[1]) < abs(wp[1]):       # ボールがエリアの横：まず横へ出る
                        wp = np.array([kp[0] if abs(kp[0]) < FX - AREA_D - ROUTE_M else gx_ * (FX - AREA_D - ROUTE_M - ROUTE_W), sy_ * (AREA_Y + ROUTE_M + ROUTE_W)])
                    if np.hypot(*(wp - kp)) > 0.4:
                        k.cmd, k.why = ("goto", wp, B), "route"
        if "avoid" in FIX:                                          # avoid：行く先（ボール・点）へのまっすぐの道のそば AVOID_W m に、倒れている味方か、1 秒動いていない相手が
            sn = getattr(self, "opp_snap", None)                    # いれば、その横 AVOID_SIDE m を先に目指してよける（ぶつかって倒れたキッカーの 4 回に 1 回は、
            if sn is None or t - sn[0] > 1.0:                       # 倒れているロボットにつまずいていた：m0_v25_p2y_100_gw45 で 87/332）
                self.opp_static = [o for o in opps if sn is not None and any(np.hypot(*(o - q)) < 0.15 for q in sn[1])]
                self.opp_snap = (t, [np.array(o, float) for o in opps])
            obst = [b.xy(d) for b in self.kickers + [self.keeper] if b.fallen] + list(getattr(self, "opp_static", []))
            for k in up:
                tgt = B if k.cmd[0] == "ball" else k.cmd[1]
                if tgt is None or not obst:
                    continue
                kp = k.xy(d)
                e = np.asarray(tgt, float) - kp
                n = float(np.hypot(*e))
                if n < 0.8:
                    continue
                u = e / n
                for o in obst:
                    r = o - kp
                    al = float(r @ u)
                    cr = float(u[0] * r[1] - u[1] * r[0])
                    if 0.2 < al < min(n - 0.4, AVOID_D) and abs(cr) < AVOID_W and np.hypot(*r) > 0.25:
                        side = -1.0 if cr > 0 else 1.0
                        wp = o + side * AVOID_SIDE * np.array([-u[1], u[0]])
                        wp[0], wp[1] = float(np.clip(wp[0], -FX + 0.5, FX - 0.5)), float(np.clip(wp[1], -scene.FIELD_Y + 0.5, scene.FIELD_Y - 0.5))
                        if not any_area(wp, AREA_GUARD):
                            k.cmd, k.why = ("goto", wp, B), "avoid"
                        break
        for k in self.kickers:
            k.vball = None
        if "pgoto" in FIX:                                          # pgoto：そば PG_CLEAR にロボットがいる間は、p1g でなく S1 の行って待つに任せる（p1 系はよけない）
            for k in up:
                kp = k.xy(d)
                oth = [b.xy(d) for b in self.kickers + [self.keeper] if b is not k] + list(opps)
                k.pg_ok = not any(np.hypot(*(o - kp)) < PG_CLEAR for o in oth)
                if "gp2" in FIX and k.why in ("guard", "route"):       # gp2：エリアから離れる・エリアをよけて回る時は、そばにロボットがいても p2 系の行って待つで歩く
                    k.pg_ok = True                                      # （S1 は線の上で立ったままになり、線を何度もまたいでいた：m0_v26_p2zb_100_ag0.8 の種の記録）
                if "gs1" in FIX and k.why == "guard":                   # gs1：エリアから離れる時は S1 で歩く（エリアに入ったのは、ほとんどが「離れる」の途中：m0_v25 で 45/46。
                    k.pg_ok = False                                     # p2g は後ろの点へ弧を描いて向かい、線を越える）
        if "vgoto" in FIX:                                          # vgoto：S1 の「行って待つ」は近い点（特に横・後ろ）へ歩かない（5 秒後に点の 0.5 m 以内にいるのは
            for k in up:                                            # 3〜5 %）。点が VG_ON より遠い間は、追う方策（p1e、見えていなければ S1 が向き直る）に
                if k.cmd[0] != "goto" or k.cmd[1] is None:          # 点を「ボール」として渡して歩かせ、VG_OFF より近づいたら、行って待つに戻して立たせる
                    k.vg = False
                    continue
                P = np.asarray(k.cmd[1], float)
                kp = k.xy(d)
                n = float(np.hypot(*(P - kp)))
                k.vg = n > (VG_OFF if getattr(k, "vg", False) else VG_ON)
                if k.vg and VG_CLEAR > 0:                             # そばにロボットがいる間・エリアのそばを通る間は、今までどおり S1 に任せる
                    oth = [b.xy(d) for b in self.kickers + [self.keeper] if b is not k] + list(opps)   # （追う方策はほかのロボットもエリアもよけない：ぶつかって倒れた 202 → 387・エリアに入った 15 → 75）
                    if any(np.hypot(*(o - kp)) < VG_CLEAR for o in oth) or ("noarea" not in FIX and any(any_area(kp + (P - kp) * f, VG_AREA) for f in (0.0, 0.25, 0.5, 0.75, 1.0))):
                        k.vg = False
                if k.vg:
                    k.vball = P.copy()
                    k.kick_v = 3.0
                    k.cmd = ("ball", None, P + (P - kp) / max(n, 1e-6) * 3.0)
        if "icept" in FIX:                                          # icept：速いボール（ICEPT_V より速い）が追う役の方へ来る時は、ボールの今の位置でなく、ボールの道の上の
            h = [x for x in getattr(self, "i_hist", []) if t - x[0] < 0.3] + [(t, B.copy())]   # いちばん近い点を「ボール」として方策に渡し、道に入って体で止める（相手が蹴ったボールが
            self.i_hist = h                                         # 1 m 以内を通ったのに触れなかったのは 1 試合に約 5 回、その 8 割が 2 m/s より速い：m0_v26b_pb）
            c = self.chaser
            if c is not None and c in up and c.cmd[0] == "ball" and t - h[0][0] > 0.1:
                vb = (B - h[0][1]) / (t - h[0][0])
                sp_ = float(np.hypot(*vb))
                r = c.xy(d) - B
                n = float(np.hypot(*r))
                if sp_ > ICEPT_V and 0.6 < n < ICEPT_D and float(vb @ r) / (sp_ * n) > 0.5:
                    u = vb / sp_
                    C = B + u * float(r @ u)
                    if np.hypot(*(C - c.xy(d))) > 0.15 and abs(C[0]) < FX - 0.3 and abs(C[1]) < scene.FIELD_Y - 0.3:
                        c.vball = C
                        c.why = "icept"
        if "rstop" in FIX and "recv" in FIX:                        # rstop：味方のパスを受ける間（recv）、受け手にはボールの今の位置でなく、ボールの道の上で
            rc, c, h = getattr(self, "recv_st", None), self.chaser, getattr(self, "b_hist", [])   # 「ボールより先に着ける、いちばん手前の点」（なければボールが止まる点）を「ボール」として渡す。
            if rc is not None and t < rc[0] and c is not None and c in up and c.pre == rc[1] and c.cmd[0] == "ball" and len(h) > 1 and t - h[0][0] > 0.15:   # ボールは 0.643 m/s² で遅くなる
                vb = (B - h[0][1]) / (t - h[0][0])
                sp_ = float(np.hypot(*vb))
                cp = c.xy(d)
                r = cp - B
                if sp_ > RSTOP_V and np.hypot(*r) > RSTOP_NEAR:
                    u = vb / sp_
                    s_stop = sp_ ** 2 / (2 * 0.643)
                    C = B + u * s_stop
                    for s_ in np.linspace(min(max(float(r @ u), 0.0), s_stop), s_stop, 9):
                        P = B + u * s_
                        tb = (sp_ - np.sqrt(max(sp_ ** 2 - 2 * 0.643 * s_, 0.0))) / 0.643
                        if np.hypot(*(P - cp)) / RSTOP_WALK <= tb - RSTOP_LEAD:
                            C = P
                            break
                    C = np.array([float(np.clip(C[0], -FX + 0.3, FX - 0.3)), float(np.clip(C[1], -scene.FIELD_Y + 0.3, scene.FIELD_Y - 0.3))])
                    if np.hypot(*(C - cp)) > 0.15 and ("noarea" in FIX or not any_area(C, 0.0)):
                        c.vball = C
                        c.why = "rstop"
        if "unstick" in FIX:                                        # unstick：行く点が UNSTICK_D より遠いのに UNSTICK_T 秒ほとんど動いていないキッカーは、
            for k in up:                                            # いちばん近いロボットと反対へ UNSTICK_GO 秒歩く（2 体がくっついたまま、どちらも動けずに止まっていた）
                kp = k.xy(d)
                st = getattr(k, "stuck", None)
                if st is not None and len(st) == 3 and t < st[0]:
                    k.cmd, k.why = ("goto", st[1], B), "unstick"
                    continue
                far = k.cmd[0] == "goto" and k.cmd[1] is not None and np.hypot(*(np.asarray(k.cmd[1]) - kp)) > UNSTICK_D
                if st is None or len(st) == 3 or not far or np.hypot(*(kp - st[1])) > 0.25:
                    k.stuck = (t, kp.copy())
                elif t - st[0] > UNSTICK_T:
                    others = [b.xy(d) for b in self.kickers + [self.keeper] if b is not k] + list(opps)
                    o = min(others, key=lambda q: float(np.hypot(*(q - kp)))) if others else None
                    e = (kp - o) if o is not None and np.hypot(*(o - kp)) < 1.2 else (np.asarray(k.cmd[1]) - kp)
                    P = kp + e / max(float(np.hypot(*e)), 1e-6) * 1.5
                    P[0], P[1] = float(np.clip(P[0], -LIM_X, LIM_X)), float(np.clip(P[1], -scene.FIELD_Y + 0.6, scene.FIELD_Y - 0.6))
                    k.stuck = (t + UNSTICK_GO, P, True)
                    k.cmd, k.why = ("goto", P, B), "unstick"
        if "sidestep" in FIX:                                       # sidestep：待つ所へ行く道の上（0.9 m より近く・左右 60° の中）にほかのロボットがいたら、
            for k in up:                                            # 自分の右へよけて回る（どちらも右へよけるので離れる。向かい合って止まっていた）
                if k.cmd[0] != "goto" or k.cmd[1] is None or k.why == "guard":
                    continue
                kp = k.xy(d)
                if getattr(k, "side", None) is not None and t < k.side[0]:
                    k.cmd = ("goto", k.side[1], k.cmd[2])
                    continue
                v = np.asarray(k.cmd[1]) - kp
                n = float(np.hypot(*v))
                if n < 0.5:
                    continue
                v = v / n
                for o in [b.xy(d) for b in self.kickers + [self.keeper] if b is not k] + list(opps):
                    w = o - kp
                    m = float(np.hypot(*w))
                    if 1e-6 < m < 0.9 and float(v @ w) / m > 0.5:
                        r = np.array([v[1], -v[0]]) * 0.94 + v * 0.34       # 進む向きから右へ 70°
                        P = kp + r * 1.5
                        P[0], P[1] = float(np.clip(P[0], -LIM_X, LIM_X)), float(np.clip(P[1], -scene.FIELD_Y + 0.6, scene.FIELD_Y - 0.6))
                        k.side = (t + 1.0, P)
                        k.cmd = ("goto", P, k.cmd[2])
                        break

    def guard_extra(self, d, k, kp):
        """gvel：エリアへ向かって動いている時は、その速さ × GVEL_T だけ手前から離れ始める（止まるまでの距離。離れ始める距離を一律に 2.0 m にすると
        入った回数は 38 → 0 だが、点 2.35 → 1.31・誰も行かない 37 → 54 秒：m0_v26_p2zb_100_ag2.0）。"""
        if "gvel" not in FIX:
            return 0.0
        g = np.sign(kp[0]) or 1.0
        q = np.array([float(np.clip(kp[0], min(g * (FX - AREA_D), g * FX), max(g * (FX - AREA_D), g * FX))), float(np.clip(kp[1], -AREA_Y, AREA_Y))])
        e = q - kp
        n = float(np.hypot(*e))
        if n < 1e-6:
            return 0.0
        v = d.qvel[k.body.base_v:k.body.base_v + 2]
        return GVEL_T * max(0.0, float(v @ e) / n)

    def lane_blocked(self, B, aim, opps):
        """plane：ボール B から狙う所 aim への道のそば（PLANE_W。前の回にふさがっていれば ＋PLANE_HYS）に、見えた相手がいるか。"""
        a = np.asarray(aim, float) - B
        n = float(np.hypot(*a))
        w = PLANE_W + (PLANE_HYS if getattr(self, "lane_was", False) else 0.0)
        self.lane_was = False
        if n < 1e-6:
            return False
        u = a / n
        for o in opps:
            r = np.asarray(o, float) - B
            al = float(r @ u)
            if 0.3 < al < n + 0.5 and abs(float(u[0] * r[1] - u[1] * r[0])) < w:
                self.lane_was = True
                break
        return self.lane_was

    def support(self, B, k):
        """パスの受け手が待つ所：ボールより 3 m 前、ボールと反対の横。どちらのエリアにも入らない。"""
        if "goalwait" in FIX:                                      # goalwait：追わない 1 体は、相手のゴール前（エリアの線の 1 m 手前）でパスを待つ
            side_ = -np.sign(B[1]) if abs(B[1]) > 0.3 else (1.0 if k.num == 1 else -1.0)     # （2026-12-15 に言われた）
            if "sline" in FIX:                                      # sline：受ける所を、ボールと相手のゴールの真ん中を結ぶ線の上（DSUP_X 先、横へ SLINE_OFF）にする。
                g_ = np.array([self.dir * FX, 0.0]) - B                # パスがずれても強すぎても、ボールはゴールの方へ行く（届かなかったパスの行き先は、
                n_ = max(float(np.hypot(*g_)), 1e-6)                   # 相手のキッカー 57・相手のキーパー 25／127 本：m0_v26_p3d_100）
                u_ = g_ / n_
                P_ = B + u_ * min(DSUP_X, max(n_ - 2.2, 0.5)) + SLINE_OFF * (1.0 if k.num == 1 else -1.0) * np.array([-u_[1], u_[0]])
                return np.array([float(np.clip(P_[0], -GOALWAIT_X, GOALWAIT_X)), float(np.clip(P_[1], -scene.FIELD_Y + 0.8, scene.FIELD_Y - 0.8))])
            if "dsupport" in FIX:                                   # dsupport：ボールより DSUP_X 前（相手のゴールの側）の、自分の筋の上へ動く。
                x = float(np.clip(B[0] + self.dir * DSUP_X, -GOALWAIT_X, GOALWAIT_X))   # ボールが動けば一緒に動く（決まった 1 点で立って待っていた）
                return np.array([x, LANE_Y[(self.team, k.num)]])
            if "lanes2" in FIX:
                return np.array([self.dir * GOALWAIT_X, LANE_Y[(self.team, k.num)]])
            return np.array([self.dir * GOALWAIT_X, side_ * GOALWAIT_Y])
        lim = LIM_X
        x = float(np.clip(B[0] + self.dir * 3.0, -lim, lim))
        w = 2.5 if "lanes" in FIX else 1.5                        # lanes：受け手は外側の筋（守る側は内側の筋に立つので、ぶつからない）
        y = -np.sign(B[1]) * w if abs(B[1]) > 0.3 else (w if k.num == 1 else -w)
        return np.array([x, y])

    def standoff(self, B, k, near_area):
        """ボールに寄れない時に待つ所：自分のゴールの側へ WAIT_R 離れた所（エリアのそばなら、エリアの外）。"""
        side = 1.0 if k.num == 1 else -1.0
        if near_area and "areawait" in FIX:                        # エリアのそばのボール：守る側は内側、攻める側は外側の筋で待つ（同じ所で押し合わない）
            own = np.sign(B[0]) == -self.dir                        # 自分のゴールのエリアか
            if "press" in FIX:                                      # press：エリアのそばのボールを待つ間も、次の動きに備えて動く（真ん中へ下がって立っていた）
                g = np.sign(B[0]) or 1.0                            # 攻める側：ボールに近い 1 体は、エリアの線の PRESS_D 手前でボールの横の位置に合わせて動く（こぼれ球をシュート）。
                if not own:                                         # もう 1 体は、ボールと反対の横で、相手のキーパーの蹴り出しを受ける
                    near = k is self.chaser
                    if near:
                        return np.array([g * (FX - AREA_D - AREA_KEEP_OUT - PRESS_D), float(np.clip(B[1], -AREA_Y, AREA_Y))])
                    return np.array([g * 0.5, -(np.sign(B[1]) or side) * 2.2])
                near = k is self.chaser                             # 守る側：1 体はキーパーの前の横（蹴り出しを受ける）、もう 1 体は真ん中の先（その次のパスを受ける）
                if near:
                    return np.array([g * (FX - AREA_D - AREA_KEEP_OUT - 0.8), -(np.sign(B[1]) or side) * 3.6])
                return np.array([-g * 0.5, (np.sign(B[1]) or side) * 2.2])
            if "areawide" in FIX:                                   # areawide：4 体を大きく離す（S1 は点に着いても止まらずに動くので、近いとぶつかる。
                g = np.sign(B[0]) or 1.0                            # ぶつかって倒れた 1 試合 14.9 回のうち、約 6 回がこの待ちの間だった）
                if "lanes2" in FIX:                                 # lanes2：4 体に別々の横の筋（LANE_Y）を持たせ、待つ所へは筋の上を前後に動くだけにする
                    return np.array([g * AREAW_X if own else -g * AREAW_ATT, LANE_Y[(self.team, k.num)]])   # （待つ所がボールの側で入れ替わるたびに、道が交わってぶつかっていた）
                return np.array([g * 2.0, side * 1.8]) if own else np.array([0.0, side * 3.0])
            x = -self.dir * LIM_X if own else self.dir * (LIM_X - (2.0 if "areafar" in FIX else 0.0))   # areafar：攻める側は 2 m 手前で待つ
            y = float(np.clip(B[1] * 0.4, -1.0, 1.0)) + (0.0 if k.num == 1 else -1.2 * np.sign(B[1] or 1.0)) if own else side * 3.4
            return np.array([x, y])
        if "lanes" in FIX:                                         # ボールと自分のゴールを結ぶ線の上（内側の筋）。2 体目はその少し横
            g = np.array([-self.dir * FX, 0.0]) - B
            p = B + g / max(float(np.hypot(*g)), 1e-6) * WAIT_R + np.array([0.0, 0.0 if k.num == 1 else 1.2 * (1 if B[1] < 0 else -1)])
        else:
            p = B + np.array([-self.dir * WAIT_R * 0.8, side * WAIT_R * 0.6])
        lim = LIM_X
        p[0] = float(np.clip(p[0], -lim, lim))
        p[1] = float(np.clip(p[1], -scene.FIELD_Y + 0.6, scene.FIELD_Y - 0.6))
        return p


class Referee:
    """審判：キックオフ（A6）とキープの 8 秒（A8）。シミュレーターの正解で決める。"""

    def __init__(self):
        self.kickoff, self.kick_t, self.kick_touched = None, 0.0, True
        self.keep = {BLUE: None, RED: None}             # キープを数え始めた時刻（そのチームのキーパー）
        self.restart, self.restart_t = None, 0.0        # 8 秒を超えた後の再開：ボールを蹴るチーム

    def must_wait(self, team):
        """team のキッカーが、ボールから離れて待つ時か。"""
        if self.kickoff is not None and not self.kick_touched and self.kickoff != team:
            return True
        if self.restart is not None and self.restart != team:
            return True
        return self.keep[other(team)] is not None


class Match:
    def __init__(self, seed, model, ball_mode="eyes", kicker_model=None, keeper_model=None, ret_model=None):
        self.seed, self.rng = seed, np.random.default_rng(seed)
        _, m = scene.build(ball_pos=(0.0, 0.0), field=True, n_robots=6, wall_h=solo.WALL_H, goal_h=solo.GOAL_H)
        for pre, (team, _, _) in ROSTER.items():
            paint(m, pre, RGBA[team])
        self.m, self.d = m, mujoco.MjData(m)
        self.q0, self.c0 = scene.stand_state(m, tuple(ROSTER))
        ren = mujoco.Renderer(m, scene.EYE_H, scene.EYE_W) if ball_mode == "eyes" else None
        walk_pol, getup_pol = own_policies.MLP("keeper1"), own_policies.MLP("getup_k3")
        save_pol = own_policies.MLP("keeper3") if "save" in FIX else None
        self.saves = []                                 # 記録：セーブに替えた時刻とチーム
        kmodel = kicker_model or model
        gmodel = keeper_model or model                  # キーパーの位置取りを S1 の方策（行って待つ）でする時の重み（--keeper_weights）
        self.bots = {pre: Bot(m, kmodel if ROSTER[pre][1] == "kicker" else gmodel, pre, ball_mode, ren, walk_pol, getup_pol, self.c0,
                              chase_model=model if "mix" in FIX else None, save_pol=save_pol,
                              soft_model=kicker_model if "ksoft" in FIX else None, ret_model=(ret_model or kicker_model) if "kret" in FIX else None)   # 戻る時の重みがなければ、キッカーの S1 の重みを使う
                     for pre in ROSTER}
        for b in self.bots.values():
            b.match = self
        if ball_mode == "truth":                                      # 調べるためだけ：相手の正しい位置を、カメラの視野に入っている時だけ渡す
            for b in self.bots.values():
                b.opp_true = self.opp_truth
        self.teams = {t: Team(t, [b for b in self.bots.values() if b.team == t], self.rng) for t in (BLUE, RED)}
        self.ball = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "ball")
        self.bq = m.jnt_qposadr[m.body_jntadr[self.ball]]
        self.bv = m.jnt_dofadr[m.body_jntadr[self.ball]]
        self.root = {pre: m.body_rootid[b.k.trunk] for pre, b in self.bots.items()}
        self.root_pre = {r: pre for pre, r in self.root.items()}
        self.wall_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] == 0 and (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith(("wall_", "goal_"))}
        self.ball_wall = False                           # 記録：このステップで、ボールが板かゴールの枠に触れたか
        self.feet = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, pre + f): pre for pre in ROSTER for f in scene.FEET}
        self.ref = Referee()
        self.score = {BLUE: 0, RED: 0}
        self.goals, self.falls, self.area_in, self.clears, self.keeps = [], [], [], [], []
        self.pps_log = []                               # 記録：ppsko のパスとシュート 1 回ごと
        self.FX, self.FALL_Z = FX, FALL_Z
        self.touches = []                              # (時刻, 名前の頭, 足か)
        self.was_touch, self.was_in = set(), {pre: False for pre in ROSTER}
        self.t_contact = {pre: -1e9 for pre in ROSTER}
        self.c_with = {pre: None for pre in ROSTER}     # 記録：最後に触れたロボット
        self.passes = 0
        self.kicks, self.kick_pend = [], []             # 記録：ボールに触れるごとの、0.25 秒後の速さと狙いとのずれ
        self.turn, self.yaw_last = {}, {}
        self.use, self.use_still, self.pos_last = {}, {}, {}
        self.idle_who = []
        self.near_st, self.passby = {}, []
        self.ptrk, self.passlog = None, []              # 記録：キッカーのパス 1 本ごとの行き先（passlog）
        self.why_hist = {}
        self.lt_xy = None
        self.bd_last, self.close = {}, {}
        self.idle_xy = []
        self.kaway_t = 0.0
        self.clump_why = {}                             # 記録：くっついていた 2 体の、頭脳の命令の理由（down は起き上がる途中）ごとの秒数
        self.idle_t = self.clump_t = 0.0                # 誰も 1.5 m 以内にいないのにボールが止まっている時間・相手どうしが 0.8 m より近い時間
        first = BLUE if self.rng.integers(2) == 0 else RED
        self.place(first)

    def in_view(self, d, me, xy, rng):
        """xy が me のカメラの視野（横 87°）の中で、rng m より近いか（1.0・0.0）。"""
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, d.xquat[me.k.head])
        v = R.reshape(3, 3).T @ (np.array([xy[0], xy[1], 0.6]) - d.xpos[me.k.head])
        return float(v[0] > 0 and np.hypot(*v[:2]) < rng and abs(np.arctan2(v[1], v[0])) < np.radians(tsinghua.FOV_H) / 2)

    def opp_truth(self, d, me):
        hq = d.xquat[me.k.head]
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, hq)
        R = R.reshape(3, 3)
        cam = d.xpos[me.k.head]
        out = []
        for b in self.bots.values():
            if b.team == me.team:
                continue
            v = R.T @ (d.xpos[b.k.trunk] - cam)
            if v[0] > 0 and np.hypot(*v[:2]) < 11 and abs(np.arctan2(v[1], v[0])) < np.radians(tsinghua.FOV_H) / 2:
                out.append(b.xy(d))
        return out

    # ---- 置き方（README 1.1 の案）
    def place(self, kick_team):
        m, d, rng = self.m, self.d, self.rng
        d.qpos[:], d.qvel[:], d.ctrl[:] = self.q0, 0.0, self.c0
        bxy = np.array([rng.uniform(-0.8, 0.8), rng.uniform(-1.0, 1.0)])
        if "kocenter" in FIX:                                       # キックオフのボールは真ん中に置く（2026-12-18 に言われた。それまでは真ん中の近く）
            bxy = np.zeros(2)
        for pre, b in self.bots.items():
            k, s = b.k, DIR[b.team]
            if b.role == "kicker":
                r = rng.uniform(1.5, 3.5)
                y = rng.uniform(0.5, 3.0) * (1 if b.num == 1 else -1)
                xy = np.array([-s * np.sqrt(max(r ** 2 - y ** 2, 0.25)), y])
            else:
                xy = np.array([own_goal_x(b.team) + s * 1.0, rng.uniform(-0.5, 0.5)])
            yaw = float(np.arctan2(*(bxy - xy)[::-1]))
            d.qpos[b.body.qadr] = b.body.ctrl0                     # 始めは keeper1 で立つので、keeper1 の立つ姿勢にする
            d.qpos[k.qadr[:2]] = 0.0                               # （清華大学の方策の姿勢から keeper1 で歩き出すと、0.8 秒ほどで倒れた）
            d.qpos[k.tq:k.tq + 3] = [xy[0], xy[1], self.q0[k.tq + 2]]
            d.qpos[k.tq + 3:k.tq + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
            b.reset()
            b.set_mode(d, "walk")
        d.qpos[self.bq:self.bq + 3] = [bxy[0], bxy[1], scene.BALL_R]
        mujoco.mj_forward(m, d)
        if "ppsko" in FIX:                                           # ppsko：蹴る側のキッカー 2 体を、決まりの範囲の中でパスの形に置き、前の作品の
            import pps_match                                         # 出し手と受け手（pps.py）で、パス → 走りながらシュートをする
            for tm_ in self.teams.values():
                if tm_.pp is not None:
                    tm_.pp.finish("goal")
            tm_ = self.teams[kick_team]
            first, p0, yaw_p, r0, r_yaw, vt0 = pps_match.formation(tm_.dir, rng)
            ks_ = sorted(tm_.kickers, key=lambda b: b.num)
            psr_, rec_ = (ks_[0], ks_[1]) if first else (ks_[1], ks_[0])
            for b_, xy_, yaw_ in ((psr_, p0, yaw_p), (rec_, r0, r_yaw)):
                d.qpos[b_.k.tq:b_.k.tq + 2] = xy_
                d.qpos[b_.k.tq + 3:b_.k.tq + 7] = [np.cos(yaw_ / 2), 0, 0, np.sin(yaw_ / 2)]
            mujoco.mj_forward(m, d)
            tm_.pp = pps_match.KickoffPlay(self, tm_, psr_, rec_, r_yaw, vt0)
        self.ref.kickoff, self.ref.kick_t, self.ref.kick_touched = kick_team, float(d.time), False
        self.ref.keep = {BLUE: None, RED: None}
        self.ref.restart = None
        for t in self.teams.values():
            t.chaser = None

    # ---- 審判
    def ball_xy(self):
        return self.d.qpos[self.bq:self.bq + 2].copy()

    def ball_speed(self):
        return float(np.hypot(*self.d.qvel[self.bv:self.bv + 2]))

    def contacts(self):
        """このステップで、ボールに触れたロボット（名前の頭 → 足か）と、触れ合っているロボットの組。"""
        m, d = self.m, self.d
        ball_t, pairs = {}, set()
        self.ball_wall = False
        for c in d.contact[:d.ncon]:
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if self.ball in (b1, b2) and (c.geom1 in self.wall_geoms or c.geom2 in self.wall_geoms):
                self.ball_wall = True
            if self.ball in (b1, b2):
                o = b2 if b1 == self.ball else b1
                pre = self.root_pre.get(m.body_rootid[o])
                if pre is not None:
                    ball_t[pre] = ball_t.get(pre, False) or o in self.feet
            else:
                r1, r2 = self.root_pre.get(m.body_rootid[b1]), self.root_pre.get(m.body_rootid[b2])
                if r1 is not None and r2 is not None and r1 != r2:
                    pairs.add((r1, r2))
        return ball_t, pairs

    def goal_kind(self, scorer):
        """README 1.2。最後にボールに触れたものから決める。"""
        last = [tc for tc in self.touches if tc[0] >= self.ref.kick_t]
        if not last:
            return "none", False
        t, pre, foot = last[-1]
        b = self.bots[pre]
        if b.team != scorer:
            if b.role == "keeper":                     # 相手のキーパーだけが後に触れた：その前の得点した側の蹴りを見る
                prev = [tc for tc in last if self.bots[tc[1]].team == scorer]
                if prev and prev[-1][2] and self.bots[prev[-1][1]].role == "kicker" and \
                        all(self.bots[tc[1]].pre == pre for tc in last if tc[0] > prev[-1][0]):
                    return "aimed_keeper", self.from_pass(last, prev[-1])
            return "own_goal", False
        if b.role == "kicker" and foot:
            return "aimed", self.from_pass(last, last[-1])
        return "body", False

    def from_pass(self, last, shot):
        """パスからの点：シュートの前にボールに触れたのが、同じチームの別のキッカーの足（間に誰も触れていない）。"""
        before = [tc for tc in last if tc[0] < shot[0] and tc[1] != shot[1]]
        if not before:
            return False
        t, pre, foot = before[-1]
        return foot and self.bots[pre].team == self.bots[shot[1]].team and self.bots[pre].role == "kicker"

    def referee(self, ball_t, pairs):
        d, t = self.d, float(self.d.time)
        bp, sp = self.ball_xy(), self.ball_speed()
        self.bv_hist = [x for x in getattr(self, "bv_hist", []) if t - x[0] < 0.15] + [(t, self.d.qvel[self.bv:self.bv + 2].copy())]   # 記録：0.15 秒前のボールの速さ
        self.bv_prev = self.bv_hist[0][1]
        for pre, b in self.bots.items():                 # 記録：動いているボール（0.8 m/s より速い）がキッカーの 1 m 以内を通ったのに、触れなかった（スルー。2026-12-20 に言われた）
            if b.role != "kicker":
                continue
            dn_ = float(np.hypot(*(b.xy(d) - bp)))
            st_ = self.near_st.get(pre)
            if st_ is None:
                if dn_ < 1.0 and sp > 0.8 and not b.fallen and b.mode != "getup":
                    self.near_st[pre] = dict(t=round(t, 2), who=pre, why=b.why, chaser=self.teams[b.team].chaser is b, dmin=dn_, v0=round(sp, 2), n0=len(self.touches),
                                             act=getattr(b, "act_name", None),
                                             last=None if not self.touches else ("self" if self.touches[-1][1] == pre else "mate" if self.bots[self.touches[-1][1]].team == b.team else "opp"),
                                             bearing=round(float(np.degrees(np.arctan2(np.sin(np.arctan2(*(bp - b.xy(d))[::-1]) - np.arctan2(d.xmat[b.k.trunk][3], d.xmat[b.k.trunk][0])), np.cos(np.arctan2(*(bp - b.xy(d))[::-1]) - np.arctan2(d.xmat[b.k.trunk][3], d.xmat[b.k.trunk][0]))))), 0),   # ボールのある向き（胴の前が 0、度）
                                             kick_d=None if self.lt_xy is None else round(float(np.hypot(*(self.lt_xy - b.xy(d)))), 2), kick_dt=None if self.lt_xy is None else round(t - self.touches[-1][0], 2),   # 最後に触れた所から自分まで・触れてからの秒数
                                             spd=round(float(np.hypot(*d.qvel[b.body.base_v:b.body.base_v + 2])), 2),
                                             toward=round(float(self.d.qvel[self.bv:self.bv + 2] @ (b.xy(d) - bp)) / max(sp * dn_, 1e-6), 2))   # 最後に触れたのは誰か・ボールが自分へ向かっていたか（cos）
            else:
                st_["dmin"] = min(st_["dmin"], dn_)
                if dn_ > 1.3 or sp < 0.3 or b.fallen:
                    del self.near_st[pre]
                    hit_ = any(tc[1] == pre for tc in self.touches[st_.pop("n0"):])
                    if dn_ > 1.3 and sp > 0.5 and not b.fallen:
                        st_.update(dmin=round(st_["dmin"], 2), touched=hit_, why1=b.why, v1=round(sp, 2))
                        self.passby.append(st_)
        for pre, foot in ball_t.items():
            if pre not in self.was_touch:
                self.touches.append((t, pre, foot))
                self.lt_xy = bp.copy()
                b = self.bots[pre]
                aim = b.k.goal.copy() if b.mode == "ts" and b.cmd[0] == "ball" else None
                self.kick_pend.append(dict(t=t, who=pre, role=b.role, foot=foot, mode=b.mode, cmd=b.cmd[0],
                                           why=b.why, act=getattr(b, "act_name", None), bv0=round(float(np.hypot(*self.bv_prev)), 2),   # 記録：命令・使った方策・触れる前のボールの速さ・
                                           od=round(min(float(np.hypot(*(o_.xy(self.d) - bp))) for o_ in self.bots.values() if o_.team != b.team), 2),   # いちばん近い相手までの距離・
                                           yaw_err=round(float(np.degrees(np.arctan2(np.sin(np.arctan2(self.d.xmat[b.k.trunk][3], self.d.xmat[b.k.trunk][0]) - np.arctan2(*(b.k.goal - bp)[::-1])), np.cos(np.arctan2(self.d.xmat[b.k.trunk][3], self.d.xmat[b.k.trunk][0]) - np.arctan2(*(b.k.goal - bp)[::-1]))))), 0),   # 胴の向きと狙う向きのずれ（度）
                                           b0=bp.copy(), aim=None if aim is None else aim.tolist(),
                                           pass_to=self.teams[b.team].passing if b.role == "kicker" and b.cmd[0] == "ball" and getattr(b, "vball", None) is None else
                                           (getattr(self.teams[b.team], "kpass_to", None) if b.role == "keeper" and b.cmd[0] == "ball" and "kmate" in FIX else None)))
                pt_ = self.kick_pend[-1]["pass_to"]
                if b.role == "kicker" and foot and pt_ is not None and pt_ in self.bots and (self.ptrk is None or self.ptrk["who"] != pre):   # 記録：パスの蹴り始め
                    m_ = self.bots[pt_]
                    self.ptrk = dict(t=round(t, 2), who=pre, to=pt_, kv=round(float(b.kick_v), 2), b0=bp.round(2).tolist(), mate0=m_.xy(self.d).round(2).tolist(),
                                     aim=None if aim is None else np.round(aim, 2).tolist(), vmax=0.0, dmin=float(np.hypot(*(m_.xy(self.d) - bp))), mate_fell=False, wall=False,
                                     opp0=[o_.xy(self.d).round(2).tolist() for o_ in self.bots.values() if o_.team != b.team])
                if self.ref.restart is not None and b.team == self.ref.restart:
                    self.ref.restart = None
                if b.role == "keeper" and foot and in_area(bp, own_goal_x(b.team), 0.3):
                    lc_ = next((c for c in reversed(self.clears) if c["team"] == b.team), None)
                    if lc_ is not None and t - lc_.get("t_last", lc_["t"]) < 1.0:   # 1 回の蹴り出しで足が 2〜4 回触れることがある。1 秒以内の続きは同じ 1 回に数える
                        lc_["t_last"] = round(t, 2)                           # （2026-12-22 まで別々に数えていた：目の 48 試合で 200 回 → 156 回、倒れた 11 → 5）
                    else:
                        self.clears.append(dict(t=round(t, 2), team=b.team, fall_self=False))
        if self.ptrk is not None:                                   # 記録：パスの行き先（次に触れたロボット・止まった所・受け手にいちばん近づいた距離）
            q_ = self.ptrk
            m_ = self.bots[q_["to"]]
            q_["vmax"] = max(q_["vmax"], sp) if t - q_["t"] < 0.4 else q_["vmax"]
            q_["dmin"] = min(q_["dmin"], float(np.hypot(*(m_.xy(d) - bp))))
            q_["mate_fell"] = q_["mate_fell"] or bool(m_.fallen)
            q_["wall"] = q_["wall"] or self.ball_wall                 # 板・ゴールの枠に当たった（まっすぐ届いたパスかどうかを見るため。2026-12-23）
            nx_ = next((pre for pre in ball_t if pre != q_["who"] and pre not in self.was_touch), None)
            end_ = "touch" if nx_ is not None else "stop" if (t - q_["t"] > 0.6 and sp < 0.2) else "time" if t - q_["t"] > 8.0 else \
                "goal" if abs(bp[0]) > FX else None
            if end_ is not None:
                q_.update(end=end_, dt=round(t - q_["t"], 2), b1=bp.round(2).tolist(), mate1=m_.xy(d).round(2).tolist(), vmax=round(q_["vmax"], 2), dmin=round(q_["dmin"], 2),
                          next=nx_, got=nx_ == q_["to"], next_same=None if nx_ is None else self.bots[nx_].team == self.bots[q_["who"]].team,
                          next_role=None if nx_ is None else self.bots[nx_].role)
                self.passlog.append(q_)
                self.ptrk = None
        self.was_touch = set(ball_t)
        while self.kick_pend and t >= self.kick_pend[0]["t"] + 0.25:     # 記録：触れて 0.25 秒後のボールの速さと向き（狙った向きとのずれ）
            k = self.kick_pend.pop(0)
            v = self.d.qvel[self.bv:self.bv + 2]
            k["v"] = round(float(np.hypot(*v)), 2)
            if k["aim"] is not None and k["v"] > 0.3:
                a = np.asarray(k["aim"]) - k["b0"]
                e = np.arctan2(v[1], v[0]) - np.arctan2(a[1], a[0])
                k["err_deg"] = round(float(np.degrees(np.arctan2(np.sin(e), np.cos(e)))), 1)
            k["b0"] = k["b0"].round(2).tolist()
            self.kicks.append(k)
        # キックオフ：蹴る側が触れたら、相手は寄ってよい。8 秒たったら待つのをやめる
        if self.ref.kickoff is not None and not self.ref.kick_touched:
            if any(self.bots[p].team == self.ref.kickoff for p in ball_t) or t - self.ref.kick_t > KICKOFF_MAX:
                self.ref.kick_touched = True
        if self.ref.restart is not None and t - self.ref.restart_t > KICKOFF_MAX:
            self.ref.restart = None
        for p1, p2 in pairs:
            self.t_contact[p1] = self.t_contact[p2] = t
            self.c_with[p1], self.c_with[p2] = p2, p1
        dt = self.m.opt.timestep
        xy = {pre: b.xy(d) for pre, b in self.bots.items()}
        if sp < 0.2 and min(float(np.hypot(*(v - bp))) for v in xy.values()) > 1.5:
            self.idle_t += dt
            if int(t) != int(t - dt):                              # 記録：1 秒ごとに、止まっているボールの位置
                self.idle_xy.append(bp.round(1).tolist())
                rec_ = []                                              # 記録：その時、両方のチームの追う役が何をしていたか・ボールまでの距離
                for tm_ in (BLUE, RED):
                    c_ = self.teams[tm_].chaser
                    rec_ += [None, None] if c_ is None else ["down" if c_.mode == "getup" else c_.why, round(float(np.hypot(*(c_.xy(d) - bp))), 1)]
                self.idle_who.append(rec_)
        for pre, b in self.bots.items():                # 記録：立って動いている間に体が回った量（rad）。追う時・それ以外で分ける
            if pre in self.yaw_last and t - self.yaw_last[pre][0] < 0.5:    # 0.5 秒ごとに比べる（歩く時の小さな揺れは数えない）
                continue
            yaw = float(np.arctan2(d.xmat[b.k.trunk][3], d.xmat[b.k.trunk][0]))
            if TRACE and b.role == "keeper":                         # 調べる時だけ：キーパーの 0.5 秒ごとの様子
                with open(TRACE, "a") as f_:
                    tb_ = self.teams[b.team].ball(t)
                    f_.write(f"{t:.1f} {pre} KEEPER {b.mode} {b.cmd[0]} {getattr(b, 'act_name', '-')} xy={b.xy(d)[0]:.2f},{b.xy(d)[1]:.2f} ball={bp[0]:.2f},{bp[1]:.2f} pt={None if b.cmd[1] is None else np.round(b.cmd[1], 1).tolist()} own_seen={None if b.seen_xy is None else np.round(b.seen_xy, 1).tolist()}@{t - b.seen_t:.1f}s team_ball={None if tb_ is None else np.round(tb_, 1).tolist()} fallen={b.fallen}\n")
            if b.role == "kicker":                                   # 記録：キッカーが何をしていたか（0.5 秒ごと）。命令の理由ごとの時間と、そのうち立ち止まっていた時間
                pz = b.xy(d)
                if pre in self.pos_last:
                    key = "down" if b.mode == "getup" else b.why
                    self.use[key] = self.use.get(key, 0.0) + 0.5
                    if b.mode != "getup" and np.hypot(*(pz - self.pos_last[pre])) < 0.5 * STILL_V:
                        self.use_still[key] = self.use_still.get(key, 0.0) + 0.5
                bd_ = float(np.hypot(*(pz - bp)))                     # 記録：ボールが止まっている時、追う役がボールへ近づく速さ（距離ごと。0.5 秒ごと）
                if pre in self.bd_last and b.why == "chase" and b.mode != "getup" and np.hypot(*d.qvel[self.bv:self.bv + 2]) < 0.3:
                    c_ = (self.bd_last[pre] - bd_) / 0.5
                    kb_ = "d1" if bd_ < 2 else "d2" if bd_ < 3 else "d3" if bd_ < 4.5 else "d4"
                    if bd_ > 1.0:
                        self.close.setdefault(kb_, []).append(round(c_, 2))
                        od_ = min(float(np.hypot(*(o_.xy(d) - bp))) for o_ in self.bots.values() if o_.team != b.team and o_.role == "kicker")
                        self.close.setdefault(kb_ + ("_opp_nearer" if od_ < bd_ else "_opp_far" if od_ > bd_ + 2.0 else "_opp_close"), []).append(round(c_, 2))   # 相手のキッカーがボールに自分より近い・2 m より遠い・その間
                self.bd_last[pre] = bd_
                self.why_hist[pre] = (self.why_hist.get(pre, []) + ["down" if b.mode == "getup" else b.why])[-6:]
                if TRACE:                                             # 調べる時だけ：キッカーごとの 0.5 秒ごとの様子
                    with open(TRACE, "a") as f_:
                        f_.write(f"{t:.1f} {pre} {b.why} {b.mode} {b.cmd[0]} {getattr(b, 'act_name', '-')} d={bd_:.2f} xy={pz[0]:.1f},{pz[1]:.1f} ball={bp[0]:.1f},{bp[1]:.1f} chaser={getattr(self.teams[b.team].chaser, 'pre', None)} pt={None if b.cmd[1] is None else np.round(b.cmd[1], 1).tolist()} goal={np.round(b.kc.goal, 1).tolist() if getattr(b, 'kc', None) is not None else None} kv={getattr(getattr(b, 'kc', None), 'kick_v', None)} vel={np.round(d.qvel[b.body.base_v:b.body.base_v + 2], 2).tolist()}\n")
                self.pos_last[pre] = pz.copy()
            if b.mode in ("ts", "walk") and pre in self.yaw_last:
                dy = abs(np.arctan2(np.sin(yaw - self.yaw_last[pre][1]), np.cos(yaw - self.yaw_last[pre][1])))
                key = b.role + ("_chase" if b.cmd[0] == "ball" else "_other")
                self.turn[key] = self.turn.get(key, 0.0) + dy
                if b.role == "kicker":                                # 記録：命令の理由ごとの回った量と、自分が蹴った後 3 秒の間に回った量（左回りが正、度）・その間の命令
                    self.turn["why_" + b.why] = self.turn.get("why_" + b.why, 0.0) + dy
                    sd = float(np.degrees(np.arctan2(np.sin(yaw - self.yaw_last[pre][1]), np.cos(yaw - self.yaw_last[pre][1]))))
                    for k_ in self.kicks[-12:]:
                        if k_["who"] == pre and t - k_["t"] <= 3.3:
                            k_["turn3"] = round(k_.get("turn3", 0.0) + sd, 1)
                            k_["turn3abs"] = round(k_.get("turn3abs", 0.0) + abs(sd), 1)
                            if b.why not in k_.setdefault("why3", []):
                                k_["why3"].append(b.why)
            self.yaw_last[pre] = (t, yaw)
        for team in (BLUE, RED):                         # 記録：キーパーが自分のゴールの真ん中から KAWAY m より離れていた時間
            kp_ = self.teams[team].keeper
            if np.hypot(*(kp_.xy(d) - np.array([own_goal_x(team), 0.0]))) > KAWAY:
                self.kaway_t += dt
        hit = False
        for p1, b1 in self.bots.items():
            for p2, b2 in self.bots.items():
                if b1.team == BLUE and b2.team == RED and np.hypot(*(xy[p1] - xy[p2])) < 0.8:
                    hit = True
                    w = "/".join(sorted(("down" if b.mode == "getup" else b.why) for b in (b1, b2)))
                    self.clump_why[w] = self.clump_why.get(w, 0.0) + dt
        if hit:
            self.clump_t += dt
        # 倒れた・起きた
        for pre, b in self.bots.items():
            z = d.xpos[b.k.trunk, 2]
            if not b.fallen and z < FALL_Z:
                b.fallen = True
                ff = b.fall_from if b.mode == "getup" else (b.mode, round(t - b.t_mode, 2), b.prev_mode, b.cmd[0])
                o = self.bots[self.c_with[pre]] if t - self.t_contact[pre] <= 1.0 else None
                self.falls.append(dict(t=round(t, 2), who=pre, team=b.team, role=b.role, contact=o is not None, xy=b.xy(d).round(2).tolist(),
                                       mode=ff[0], since=ff[1], prev=ff[2], cmd=ff[3], why=b.why,
                                       other=None if o is None else dict(same=o.team == b.team, role=o.role, why=o.why,
                                                                         down=o.mode == "getup")))
                b.fall_from = (None, None, None, None)
                dive = ff[0] == "save" or (ff[0] == "walk" and ff[2] == "save")   # 次のシュートに飛びつくセーブで倒れた（1.3 の 5 では除く、と決めてある。
                if b.role == "keeper":                 # 蹴り出しの後 3 秒以内に自分だけで倒れた（1.3 の 5）   # 2026-12-21 まで除いていなかった：63 回のうち 36 回がセーブ）
                    for c in self.clears:
                        if c["team"] == b.team and t - c.get("t_last", c["t"]) <= 3.0 and t >= c["t"] and t - self.t_contact[pre] > 1.0:
                            c["fall_dive" if dive else "fall_self"] = True
            elif b.fallen and z > UP_Z and b.mode != "getup":     # 起き上がる途中の上下は数えない
                b.fallen = False
                lf_ = next((f_ for f_ in reversed(self.falls) if f_["who"] == pre), None)   # 記録：倒れてから、起き上がって命令に戻るまでの秒数
                if lf_ is not None and "dur" not in lf_:
                    lf_["dur"] = round(t - lf_["t"], 2)
            # キッカーがエリアに入った（A5）
            if b.role == "kicker":
                now = any_area(b.xy(d))
                if now and not self.was_in[pre]:
                    self.area_in.append(dict(t=round(t, 2), who=pre, team=b.team, why="down" if b.mode == "getup" else b.why,
                                             xy=b.xy(d).round(2).tolist(), vel=np.round(d.qvel[b.body.base_v:b.body.base_v + 2], 2).tolist(), cmd=b.cmd[0], act=getattr(b, "act_name", None),
                                             ball=self.ball_xy().round(2).tolist(), why_hist=list(self.why_hist.get(pre, [])),   # 記録：入った所・速さ・ボール・その前 3 秒の命令
                                             own=bool(b.xy(d)[0] * own_goal_x(b.team) > 0)))   # 記録：その時していたこと・自分のゴールの側か
                self.was_in[pre] = now
        # キープ（A8）
        for team in (BLUE, RED):
            kp = self.teams[team].keeper
            gx = own_goal_x(team)
            kd = float(np.hypot(*(kp.xy(d) - bp)))
            opp_d = min(float(np.hypot(*(b.xy(d) - bp))) for b in self.bots.values() if b.team != team)
            st = self.ref.keep[team]
            if st is None:
                if in_area(bp, gx) and sp < 0.5 and kd < 1.0 and kd < opp_d:
                    self.ref.keep[team] = t
            else:
                if not in_area(bp, gx) or sp > 1.0 or kd > 1.5:
                    self.keeps.append(dict(team=team, s=round(t - st, 2), over=False))
                    self.ref.keep[team] = None
                elif opp_d < 2.0:
                    self.ref.keep[team] = t              # 敵が 2 m 以内に入った：数え直す
                elif t - st > KEEP_MAX:                  # 8 秒で蹴り出せなかった：相手のボールで再開
                    self.keeps.append(dict(team=team, s=round(t - st, 2), over=True))
                    self.ref.keep[team] = None
                    side = 1.0 if bp[1] >= 0 else -1.0
                    near = min(float(np.hypot(*(b.xy(d) - np.array([gx + DIR[team] * 1.0, side * 4.0])))) for b in self.bots.values())
                    if near < 1.0:
                        side = -side
                    d.qpos[self.bq:self.bq + 3] = [gx + DIR[team] * 1.0, side * 4.0, scene.BALL_R]
                    d.qvel[self.bv:self.bv + 6] = 0.0
                    self.ref.restart, self.ref.restart_t = other(team), t

    def run(self, frame_cb=None):
        d = self.d
        next_brain = 0.0
        while d.time < SECONDS:
            bp = self.ball_xy()
            if abs(bp[1]) < GY and abs(bp[0]) > FX + scene.BALL_R:
                scorer = BLUE if bp[0] > 0 else RED
                kind, from_pass = self.goal_kind(scorer)
                self.score[scorer] += 1
                self.goals.append(dict(t=round(float(d.time), 2), team=scorer, kind=kind, from_pass=from_pass))
                self.place(other(scorer))
                next_brain = float(d.time)
                continue
            if d.time >= next_brain - 1e-9:
                for tm in self.teams.values():
                    tm.think(d, self.ref)
                    if "ppsgk" in FIX and tm.pp is None:               # ppsgk：キーパーがキープしている間に、守りから攻めへの長いパスを始める
                        import pps_match
                        tm.pp = pps_match.try_gk(tm, self, self.ref)
                    if "ppsshot" in FIX and tm.pp is None:             # ppsshot：転がっているボールを、前の作品の受け手（recv8）で走りながら蹴る
                        import pps_match
                        tm.pp = pps_match.try_shot(tm, self, self.ref)
                    if "ppsopen" in FIX and tm.pp is None:             # ppsopen：試合の流れの中でも、止まったボールのそばに相手がいなければ、2 体をパスの形へ行かせて始める
                        import pps_match
                        tm.pp = pps_match.try_open(tm, self, self.ref)
                next_brain = d.time + BRAIN_DT
            ball3 = d.qpos[self.bq:self.bq + 3].copy()
            for tm in self.teams.values():
                if tm.pp is not None:
                    tm.pp.step()
            for b in self.bots.values():
                b.step(d, ball3)
            if frame_cb is not None and abs(d.time / 0.02 - round(d.time / 0.02)) < 1e-6:
                frame_cb(self)
            scene.step(self.m, d)
            self.referee(*self.contacts())
        return self.record()

    def record(self):
        g = self.goals
        return dict(seed=self.seed, score=self.score, goals=g, falls=self.falls, area_in=self.area_in,
                    clears=self.clears, keeps=self.keeps, touches=len(self.touches),
                    use=self.use, use_still=self.use_still, idle_s=round(self.idle_t, 1), clump_s=round(self.clump_t, 1), kicks=self.kicks, idle_xy=self.idle_xy, idle_who=self.idle_who, passby=self.passby, passlog=self.passlog, close=self.close, kaway_s=round(self.kaway_t, 1), turns={k: round(v / (2 * np.pi), 1) for k, v in self.turn.items()},
                    clump_why={k: round(v, 1) for k, v in self.clump_why.items()}, saves=self.saves, pps=self.pps_log, pps_why=getattr(self, 'pps_why', {}))


def _sum_why(recs):
    out = {}
    for r in recs:
        for k, v in r.get("clump_why", {}).items():
            out[k] = out.get(k, 0.0) + v
    return out


def _pps_plays(recs, kind="ko"):
    """ppsko・ppsopen：パスとシュート。(回数, 出し手が蹴った, 受け手が足で蹴った, 受け手が蹴って 2.5 秒以内にそのチームの点になった)。"""
    P = [(r, p) for r in recs for p in r.get("pps", []) if p.get("kind", "ko") == kind]
    g = sum(1 for r, p in P if p.get("t_rec") and p.get("rec_foot") and any(q["team"] == p["team"] and 0 < q["t"] - p["t_rec"] < 2.5 for q in r["goals"]))
    return len(P), sum(bool(p["passed"]) for _, p in P), sum(bool(p.get("rec_foot")) for _, p in P), g


def _direct_passes(recs):
    """まっすぐ届いたパス：板・ゴールの枠に当たらず、次に触れたのが受け手（got）か、受け手の DIRECT_R m 以内で止まったもの。
    返すのは（パスの本数・まっすぐ届いた本数・そのうち受け手が次に蹴って入れた点・そのうち出し手が自分の側で受け手が前にいたもの）。
    2026-12-23：「パスの命令で蹴り、次に受け手が蹴って入った」だけでは、強すぎて板で跳ね返ったボールを後で蹴った点も入っていた（ユーザーの指摘）。"""
    npass = ndir = ngoal = nfwd = 0
    for r in recs:
        ks = [k for k in r.get("kicks", []) if k["role"] == "kicker"]
        for q in r.get("passlog", []):
            if "wall" not in q:
                continue
            npass += 1
            near = q["end"] == "stop" and np.hypot(q["b1"][0] - q["mate1"][0], q["b1"][1] - q["mate1"][1]) < DIRECT_R
            if q["wall"] or not (q["got"] or near):
                continue
            ndir += 1
            for g in r["goals"]:                                  # このパスの次に、受け手が蹴って入れた点か
                if not g["from_pass"] or not (0 < g["t"] - q["t"] < 15.0):
                    continue
                pre = [k for k in ks if k["t"] <= g["t"]]
                prev = [k for k in pre if k["who"] != pre[-1]["who"]] if pre else []
                if pre and prev and pre[-1]["who"] == q["to"] and prev[-1]["who"] == q["who"] and abs(prev[-1]["t"] - q["t"]) < 1.0:
                    ngoal += 1
                    d_ = 1.0 if g["team"] == BLUE else -1.0
                    nfwd += q["b0"][0] * d_ < 0 and (q["mate0"][0] - q["b0"][0]) * d_ > 1.0
                    break
    return npass, ndir, ngoal, nfwd


def _aimed_pass_goals(recs):
    """パスからの点のうち、「パスの命令で味方を狙って蹴り、その受け手が次に蹴って入れた」ものの数（2026-12-23：パスからの点の印は、
    味方がはじいただけのボールを後で別の味方が蹴った点にも付いていた。目の 48 試合で 4 点のうち 0 点）。"""
    n = 0
    for r in recs:
        ks = [k for k in r.get("kicks", []) if k["role"] == "kicker"]
        for g in r["goals"]:
            if not g["from_pass"]:
                continue
            pre = [k for k in ks if k["t"] <= g["t"]]
            if not pre:
                continue
            prev = [k for k in pre if k["who"] != pre[-1]["who"]]
            n += bool(prev) and prev[-1].get("pass_to") == pre[-1]["who"]
    return n


def _use(recs):
    tot, st = {}, {}
    for r in recs:
        for k, v in r.get("use", {}).items():
            tot[k] = tot.get(k, 0.0) + v
        for k, v in r.get("use_still", {}).items():
            st[k] = st.get(k, 0.0) + v
    T = sum(tot.values())
    if not T:
        return "—"
    name = dict(chase="追う", support="前で受ける所へ", area="エリアのそばのボールを待つ", defend="ゆずる", wait="決まりで待つ", guard="エリアから離れる", unstick="くっついた所から離れる", down="倒れている・起き上がる", none="命令なし", lost="探す")
    return "・".join(f"{name.get(k, k)} {100 * v / T:.0f} %（{100 * st.get(k, 0.0) / T:.0f} %）" for k, v in sorted(tot.items(), key=lambda kv: -kv[1])[:7]) + \
        f"。立ち止まっていた合計 {100 * sum(st.values()) / T:.0f} %"


def summary(recs, name):
    n = len(recs)
    goals = [gl for r in recs for gl in r["goals"]]
    ng = len(goals)
    kinds = {k: sum(gl["kind"] == k for gl in goals) for k in ("aimed", "aimed_keeper", "body", "own_goal", "none")}
    aimed = kinds["aimed"] + kinds["aimed_keeper"]
    npass = nrecv = nkp = nkr = 0
    for r in recs:                                               # パス：味方を狙って蹴った足の蹴りと、その次にボールに触れたロボット
        ks = r.get("kicks", [])
        for i, k in enumerate(ks):
            if k.get("pass_to") is not None and k.get("foot"):
                nx = next((q["who"] for q in ks[i + 1:] if q["who"] != k["who"]), None)
                if k["role"] == "keeper":
                    nkp, nkr = nkp + 1, nkr + (nx == k["pass_to"])
                else:
                    npass, nrecv = npass + 1, nrecv + (nx == k["pass_to"])
    bw = sum(r["score"][BLUE] > r["score"][RED] for r in recs)
    rw = sum(r["score"][RED] > r["score"][BLUE] for r in recs)
    from math import comb
    k_, n_ = min(bw, rw), bw + rw
    p = min(1.0, 2 * sum(comb(n_, i) for i in range(k_ + 1)) / 2 ** n_) if n_ else 1.0
    clears = [c for r in recs for c in r["clears"]]
    cs = sum(c["fall_self"] for c in clears)
    falls = [f for r in recs for f in r["falls"]]
    fr = lambda role, c: sum(f["role"] == role and f["contact"] == c and f.get("mode") != "save" for f in falls)
    saves = [s for r in recs for s in r.get("saves", [])]
    sgoal = sum(any(0 <= gl["t"] - s["t"] <= 3.0 and gl["team"] != s["team"] for gl in r["goals"]) for r in recs for s in r.get("saves", []))
    keeps = [k for r in recs for k in r["keeps"]]
    lines = [f"# {name}", "",
             f"3 対 3 の仮の試合（M0）。{SECONDS:.0f} 秒・種 {recs[0]['seed']}〜{recs[-1]['seed']}（{n} 試合）", "",
             "| 数字 | 値 | 1.3 の基準 |", "|---|---|---|",
             f"| 1 試合の平均の得点 | {ng / n:.2f}（合計 {ng}） | 1 以上 |",
             f"| 狙った蹴りの点 | {aimed}/{ng}（{100 * aimed / max(ng, 1):.0f} %。うちキーパーに触れた {kinds['aimed_keeper']}） | 80 % 以上 |",
             f"| ほかの点 | 体・足が当たった {kinds['body']}・自分のゴールへ {kinds['own_goal']}・触れずに {kinds['none']} | — |",
             f"| パスからの点（シュートの前に触れたのが味方の足。はじいただけのものも入る） | {sum(gl['from_pass'] for gl in goals)}/{ng} | （記録だけ） |",
             f"| そのうち、味方を狙って出したパスを、受け手が次に蹴って入れた点（板で跳ね返ったものも入る） | {_aimed_pass_goals(recs)}/{ng} | （記録だけ） |",
             "| キックオフのパスとシュート（ppsko）：回数・出し手が蹴った・受け手が足で蹴った・蹴って 2.5 秒以内に点 | %d・%d・%d・%d | （記録だけ） |" % _pps_plays(recs),
             "| キックオフで、ボールが蹴られた時に受け手がセンターラインを越えていた（胴が線の 0.15 m 手前より前） | %d | 0 |" % sum(1 for r in recs for p in r.get("pps", []) if p.get("kind", "ko") == "ko" and p.get("rec_x_pass") is not None and p["rec_x_pass"] > -0.15),
             "| キーパーのキープからの長いパスとシュート（ppsgk）：回数・出し手が蹴った・受け手が足で蹴った・蹴って 2.5 秒以内に点 | %d・%d・%d・%d | （記録だけ） |" % _pps_plays(recs, "gk"),
             "| 転がるボールを走りながら蹴る（ppsshot）：回数・（—）・足で蹴った・蹴って 2.5 秒以内に点 | %d・%d・%d・%d | （記録だけ） |" % _pps_plays(recs, "shot"),
             "| 試合の流れの中のパスとシュート（ppsopen）：回数・出し手が蹴った・受け手が足で蹴った・蹴って 2.5 秒以内に点 | %d・%d・%d・%d | （記録だけ） |" % _pps_plays(recs, "open"),
             "| まっすぐ届いたパス（板に当たらず、受け手が次に触れたか、受け手の %.1f m 以内で止まった）：パスの本数・届いた本数・受け手がそれを蹴って入れた点・そのうち出し手が自分の側にいて受け手が前にいた | %d・%d・%d・%d | （記録だけ） |" % ((DIRECT_R,) + _direct_passes(recs)),
             f"| パスを蹴った回数・次に触れたのがその味方だった | {npass}・{nrecv} | （記録だけ） |",
             f"| キーパーが味方を狙って蹴った回数・次に触れたのがその味方だった | {nkp}・{nkr} | （記録だけ） |",
             f"| 勝ち数（青・赤・引き分け） | {bw}・{rw}・{n - bw - rw}（二項検定 p = {p:.2f}） | p ≥ 0.05 |",
             f"| キッカーがゴールエリアに入った | {sum(len(r['area_in']) for r in recs)} | 0 |",
             f"| キーパーの蹴り出しの後 3 秒以内に自分だけで倒れた | {cs}/{len(clears)} | 5 % 以下 |",
             f"| 倒れた（キッカー：ぶつかって・自分だけで） | {fr('kicker', True)}・{fr('kicker', False)} | — |",
             f"| 倒れた（キーパー：ぶつかって・自分だけで） | {fr('keeper', True)}・{fr('keeper', False)} | — |",
             f"| セーブ（回数・その後 3 秒以内に入れられた・セーブの間に倒れた） | {len(saves)}・{sgoal}・{sum(f.get('mode') == 'save' for f in falls)} | — |",
             f"| キープ（回数・8 秒を超えた） | {len(keeps)}・{sum(k['over'] for k in keeps)} | — |",
             f"| 1 試合でボールに触れた回数（中央値） | {np.median([r['touches'] for r in recs]):.0f} | — |",
             f"| ボールが止まり、誰も 1.5 m 以内にいない時間（1 試合の平均） | {np.mean([r.get('idle_s', np.nan) for r in recs]):.1f} 秒 | — |",
             f"| 青と赤のロボットが 0.8 m より近い時間（1 試合の平均） | {np.mean([r.get('clump_s', np.nan) for r in recs]):.1f} 秒 | — |",
             f"| キーパーが自分のゴールの真ん中から {KAWAY} m より離れていた時間（1 試合・2 体の合計） | {np.mean([r.get('kaway_s', np.nan) for r in recs]):.1f} 秒 | — |",
             "| キッカーが何をしていたか（時間の割合。かっこの中は、そのうち立ち止まっていた＝0.15 m/s より遅い） | " + _use(recs) + " | — |",
             "| 体が回った量（1 試合・1 体あたりの回転の数。キッカー：追う時・それ以外／キーパー：追う時・それ以外） | " +
             "・".join(f"{np.mean([r.get('turns', {}).get(k, 0.0) for r in recs]) / (2 if k.startswith('kicker') else 1) / 2:.1f}"
                      for k in ("kicker_chase", "kicker_other", "keeper_chase", "keeper_other")) + " | — |",
             "| くっついていた 2 体の命令（秒/試合、多い順） | " + "・".join(
                 f"{k} {v / n:.1f}" for k, v in sorted(_sum_why(recs).items(), key=lambda kv: -kv[1])[:8]) + " | — |",
             "", "方策：ボールを追う＝p1a、ある所へ行く＝keeper1、起き上がる＝getup_k3（仮の試合だけ、方策を替える）。"]
    return "\n".join(lines) + "\n"


def main():
    global SECONDS
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs=2, type=int, default=[1, 1])
    ap.add_argument("--name", default="m0")
    ap.add_argument("--weights", default="out/train/ks4/model_100.pth")
    ap.add_argument("--kicker_weights", default="out/train/s2c/model_50.pth", help="キッカーだけ別の重み（S1 の方策など）。キーパーは --weights")
    ap.add_argument("--keeper_weights", default=None, help="キーパーの位置取りを S1 の方策でする時の重み（蹴り出しは --weights）")
    ap.add_argument("--keeper_ret_weights", default=None, help="kret：キーパーが蹴り出した後に持ち場へ戻る時の S1 の重み")
    ap.add_argument("--keeper_save_weights", default=None, help="キーパーのセーブ（k1save）の間だけ使う p1 系の重み（k2 など）")
    ap.add_argument("--keeper_clear_weights", default=None, help="キーパーの蹴り出しの間だけ使う p2 系の重み（kc2 など）")
    ap.add_argument("--pass2_weights", default=None, help="味方へのパスの時だけ使う p2 系の重み（--weights が強く蹴る重みの時に、パスを別の重みで蹴る）")
    ap.add_argument("--pass_weights", default=None, help="味方へのパスの蹴りだけに使う S1 の重み（S2）")
    ap.add_argument("--ball", default="eyes", choices=["eyes", "truth"], help="truth は調べるためだけ")
    ap.add_argument("--seconds", type=float, default=SECONDS)
    ap.add_argument("--video", default=None)
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    SECONDS = a.seconds
    outd = scene.ROOT / "out" / "eval" / a.name
    if a.merge:
        recs = sorted((r for f in outd.glob("runs_*.json") for r in json.load(open(f))), key=lambda r: r["seed"])
        txt = summary(recs, a.name)
        (outd / "summary.md").write_text(txt)
        print(txt)
        return
    torch.set_num_threads(1)
    model = tsinghua.load_model(a.weights)
    global PASS_MODEL, SAVE_MODEL, PASS2_MODEL, CLEAR_MODEL
    CLEAR_MODEL = tsinghua.load_model(a.keeper_clear_weights) if a.keeper_clear_weights else None
    PASS2_MODEL = tsinghua.load_model(a.pass2_weights) if a.pass2_weights else None
    PASS_MODEL = tsinghua.load_model(a.pass_weights) if a.pass_weights else None
    SAVE_MODEL = tsinghua.load_model(a.keeper_save_weights) if a.keeper_save_weights else None
    outd.mkdir(parents=True, exist_ok=True)
    recs = []
    for s in range(a.seeds[0], a.seeds[1] + 1):
        mt = Match(s, model, a.ball, tsinghua.load_model(a.kicker_weights) if a.kicker_weights else None,
                   tsinghua.load_model(a.keeper_weights) if a.keeper_weights else None,
                   tsinghua.load_model(a.keeper_ret_weights) if a.keeper_ret_weights else None)
        cb = None
        if a.video:
            import video_match3v3
            vid = video_match3v3.Video(a.video if a.seeds[0] == a.seeds[1] else a.video.replace(".mp4", f"_{s}.mp4"), s)
            cb = vid.frame
        r = mt.run(cb)
        if a.video:
            vid.close()
        r["args"] = dict(weights=a.weights, kicker_weights=a.kicker_weights, keeper_weights=a.keeper_weights, ball=a.ball, seconds=SECONDS)
        recs.append(r)
        print(json.dumps(dict(seed=s, score=r["score"], goals=r["goals"], falls=len(r["falls"]), area_in=len(r["area_in"]))), flush=True)
    json.dump(recs, open(outd / f"runs_{a.seeds[0]}_{a.seeds[1]}.json", "w"))
    print(summary(recs, a.name))


if __name__ == "__main__":
    main()
