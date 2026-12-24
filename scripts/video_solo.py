#!/usr/bin/env python3
"""1 体の試験（solo.py）の動画：斜め上からロボットについて行くカメラで撮る。左上に、時刻・ボールが見えているか・方策に渡したボールの位置の誤差。
    .venv/bin/python scripts/video_solo.py --seed 1 --ball eyes --out out/video/solo_eyes_1.mp4
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import imageio_ffmpeg  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import solo  # noqa: E402
import tsinghua  # noqa: E402

W, H = 1280, 720
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--ball", choices=["eyes", "truth"], default="eyes")
    ap.add_argument("--stand", action="store_true")
    ap.add_argument("--seconds", type=float, default=40.0)
    ap.add_argument("--out", default="out/video/solo.mp4")
    a = ap.parse_args()
    torch.set_num_threads(1)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    wr = imageio_ffmpeg.write_frames(a.out, (W, H), fps=50, codec="libx264", quality=7, macro_block_size=8,
                                     output_params=["-pix_fmt", "yuv420p"])
    wr.send(None)
    st = {}
    f1 = ImageFont.truetype(FONT, 26)

    def cb(m, d, k):
        if "ren" not in st:
            st["ren"] = mujoco.Renderer(m, H, W)
            st["look"] = d.xpos[k.trunk].copy()
        st["look"] += 0.05 * (d.xpos[k.trunk] - st["look"])
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [st["look"][0], st["look"][1], 0.4]
        cam.distance, cam.azimuth, cam.elevation = 5.5, 225.0, -30.0
        st["ren"].update_scene(d, camera=cam)
        im = Image.fromarray(st["ren"].render())
        dr = ImageDraw.Draw(im)
        seen, bxy, true = (k.log[-1][1], k.log[-1][2], k.log[-1][3]) if k.log else (0, [0, 0], [0, 0])
        err = np.hypot(bxy[0] - true[0], bxy[1] - true[1]) * 100
        txt = f"{d.time:5.1f} 秒　ボール：{'見えている' if seen else '見えていない'}" + (f"（誤差 {err:.0f} cm）" if seen else "")
        dr.rectangle([0, 0, W, 44], fill=(255, 255, 255))
        dr.text((14, 6), f"清華大学の方策（目でボールを測る）　{txt}" if a.ball == "eyes" else f"清華大学の方策（正解の位置）　{txt}",
                font=f1, fill=(20, 20, 20))
        wr.send(np.ascontiguousarray(np.asarray(im)))

    rec = solo.run(a.seed, tsinghua.load_model(), a.ball, a.seconds, frame_cb=cb, stand=a.stand)
    wr.close()
    print(rec)
    print("書いた", a.out)
