"""3 対 3 の試合（match3v3.py）の動画：競技場の全体を斜め上から撮り、時刻と点を上に書く。match3v3.py --video から使う。"""
from pathlib import Path

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 1280, 720
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
KIND = {"aimed": "狙った蹴り", "aimed_keeper": "狙った蹴り（キーパーに触れた）", "body": "体・足が当たった", "own_goal": "自分のゴールへ", "none": "—"}


class Video:
    def __init__(self, path, seed):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.seed, self.ren = seed, None
        self.wr = imageio_ffmpeg.write_frames(str(path), (W, H), fps=25, codec="libx264", quality=7, macro_block_size=8,
                                              output_params=["-pix_fmt", "yuv420p"])
        self.wr.send(None)
        self.f1 = ImageFont.truetype(FONT, 26)
        self.n = 0

    def frame(self, mt):
        self.n += 1
        if self.n % 2:                                   # 1 秒 25 枚
            return
        if self.ren is None:
            self.ren = mujoco.Renderer(mt.m, H, W)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [0.0, -0.6, 0.0]
        cam.distance, cam.azimuth, cam.elevation = 13.5, 90.0, -52.0
        self.ren.update_scene(mt.d, camera=cam)
        im = Image.fromarray(self.ren.render())
        dr = ImageDraw.Draw(im)
        dr.rectangle([0, 0, W, 44], fill=(255, 255, 255))
        s = mt.score
        txt = f"種 {self.seed}　3 対 3（仮の試合）　{mt.d.time:5.1f} 秒　青 {s['blue']} − {s['red']} 赤　（青は右、赤は左のゴールへ）"
        if mt.goals and mt.d.time - mt.goals[-1]["t"] < 3.0:
            g = mt.goals[-1]
            txt += f"　ゴール：{'青' if g['team'] == 'blue' else '赤'}・{KIND[g['kind']]}{'・パスから' if g['from_pass'] else ''}"
        dr.text((14, 6), txt, font=self.f1, fill=(20, 20, 20))
        self.wr.send(np.ascontiguousarray(np.asarray(im)))

    def close(self):
        self.wr.close()
