"""広い視野の目：前を向いた左右の目（ステレオ、横 約 90°）はそのままにして、外へ SIDE_YAW（度）向けた横の目を左右に 1 つずつ足す
（scene.EYE_YAW = 70 で、横 ±約 115° まで映る。使うのは ±90° の 180°。2026-12-16 に言われた）。

前の 2 つの目の測り方は track_ball.Eyes のまま（足元のボールを蹴る時の正確さを変えない）。前の目にボールが映っていない時だけ、横の目で探す。
横の目は 1 つずつなので視差は使わず、ボールは、目からボールへの線と、ボールの中心の高さの面の交点で測る。
相手のロボットは、前の目では視差（track_ball.Eyes.find_robots）、横の目ではチームの色の塊の真ん中への線と胴の高さ（ROBOT_Z）の面の交点で測る。
使う時：環境変数 M0_EYE_YAW=70（scene.EYE_YAW）。match3v3.py が、目をこのクラスに替える。
"""
import os

import mujoco
import numpy as np

import scene
import track_ball
from track_ball import cv2

ROBOT_Z = 0.6                     # 相手の塊の真ん中の高さと見なす値（m）
SIDES = ("left_side_eye", "right_side_eye")
SIDE_OPP = os.environ.get("M0_SIDE_OPP", "0") == "1"   # 横の目の相手の位置は、塊の真ん中と胴の高さから出すので粗い（種 3 の 25 秒：ずれの中央値 1.25 m、
                                                       # 1 m より大きいのが 57 %。前の目の視差は 0.19 m・6 %）。ボールのそばに相手がいると見まちがえて、
                                                       # ゆずり合いで止まった（out/eval/m0_v14_wide）。相手は前の目だけで測る
HALF = np.radians(90.0)           # 使う視野：前から左右へこの角度まで


class WideEyes(track_ball.Eyes):

    def __init__(self, m, prefix="", renderer=None, opp_hue=None):
        super().__init__(m, prefix, renderer, opp_hue)
        self.side = {n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, prefix + n) for n in SIDES}
        self.head = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, prefix + scene.HEAD)

    def ray(self, d, cam, u, v):
        return d.cam_xmat[cam].reshape(3, 3) @ np.array([(u - self.cx) / self.f, -(v - self.cy) / self.f, -1.0])

    def in_half(self, d, p):
        """p が、頭の前から左右 90° の中にあるか。"""
        v = d.xmat[self.head].reshape(3, 3).T @ (p - d.xpos[self.head])
        return abs(np.arctan2(v[1], v[0])) < HALF

    def look(self, d):
        out = super().look(d)                                      # 前の 2 つの目（今までどおり）
        need_opp = self.opp_hue is not None and SIDE_OPP      # 横の目で相手を測るか（SIDE_OPP）
        if out["pos"] is not None and not need_opp:
            return out
        opp = list(out["opp"] or []) if need_opp else None
        for n in SIDES:
            self.r.update_scene(d, camera=self.side[n])
            img = self.r.render().copy()
            o = d.cam_xpos[self.side[n]]
            if out["pos"] is None:                                   # 前の目で測れなかった（映っていない・端で切れた）時だけ、横の目で探す
                det_ = self.find_ball(img)
                if det_ is not None:
                    ri = self.ray(d, self.side[n], det_[0], det_[1])
                    if ri[2] < -1e-3:
                        p = o + (scene.BALL_R - o[2]) / ri[2] * ri
                        if self.in_half(d, p):
                            out["det"]["left_eye" if n == SIDES[0] else "right_eye"] = det_   # 「見えた」の印に使う
                            out["ray"], out["pix"] = ri / np.linalg.norm(ri), det_[:2]
                            if det_[3]:
                                out["pos"] = p
            if need_opp:
                hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
                mask = cv2.inRange(hsv, (self.opp_hue - 6, 90, 40), (self.opp_hue + 6, 255, 255))
                mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
                k, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for c in k:
                    a = cv2.contourArea(c)
                    if a < 60:
                        continue
                    x, y, w, h = cv2.boundingRect(c)
                    ri = self.ray(d, self.side[n], x + w / 2, y + h / 2)
                    if ri[2] > -1e-3:
                        continue
                    p = o + (ROBOT_Z - o[2]) / ri[2] * ri
                    if self.in_half(d, p) and all(np.hypot(*(p[:2] - q[0][:2])) > 0.7 for q in opp):
                        opp.append((p, None, a))
        if need_opp:
            out["opp"] = opp
        return out
