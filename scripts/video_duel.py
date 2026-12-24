#!/usr/bin/env python3
"""1 対 1 の試験（duel.py）の動画：2 体とボールが入るように、斜め上から撮る。
    .venv/bin/python scripts/video_duel.py --seeds 1 2 --out out/video/duel.mp4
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
import duel  # noqa: E402
import tsinghua  # noqa: E402

W, H = 1280, 720
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
HOLD = 1.0                                    # 終わった所を止めて見せる秒数

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[1])
    ap.add_argument("--out", default="out/video/duel.mp4")
    a = ap.parse_args()
    torch.set_num_threads(1)
    model = tsinghua.load_model()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    wr = imageio_ffmpeg.write_frames(a.out, (W, H), fps=50, codec="libx264", quality=7, macro_block_size=8,
                                     output_params=["-pix_fmt", "yuv420p"])
    wr.send(None)
    f1 = ImageFont.truetype(FONT, 26)
    for seed in a.seeds:
        st = {}

        def cb(m, d, ks):
            pts = np.array([d.xpos[k.trunk][:2] for k in ks.values()])
            c = pts.mean(axis=0)
            if "ren" not in st:
                st["ren"] = mujoco.Renderer(m, H, W)
                st["look"] = c.copy()
            st["look"] += 0.05 * (c - st["look"])
            cam = mujoco.MjvCamera()
            cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            cam.lookat[:] = [st["look"][0], st["look"][1], 0.4]
            cam.distance, cam.azimuth, cam.elevation = 7.0, 270.0, -30.0
            st["ren"].update_scene(d, camera=cam)
            im = Image.fromarray(st["ren"].render())
            dr = ImageDraw.Draw(im)
            dr.rectangle([0, 0, W, 44], fill=(255, 255, 255))
            dr.text((14, 6), f"種 {seed}　1 対 1（どちらも清華大学の方策、目でボールを測る）　青は右、赤は左のゴールへ　{d.time:5.1f} 秒",
                    font=f1, fill=(20, 20, 20))
            st["last"] = np.ascontiguousarray(np.asarray(im))
            wr.send(st["last"])

        rec = duel.run(seed, model, frame_cb=cb)
        print(rec)
        if "last" in st:
            im = Image.fromarray(st["last"])
            dr = ImageDraw.Draw(im)
            lab = {"goal": f"ゴール（{rec['who']}）", "fall_contact": f"ぶつかって倒れた（{rec['who']}）",
                   "fall_self": f"自分だけで倒れた（{rec['who']}）", "time": "時間切れ"}[rec["end"]]
            dr.rectangle([0, H - 50, W, H], fill=(255, 255, 255))
            dr.text((14, H - 44), f"終わり：{lab}", font=f1, fill=(200, 20, 20))
            for _ in range(int(HOLD * 50)):
                wr.send(np.ascontiguousarray(np.asarray(im)))
    wr.close()
    print("書いた", a.out)
