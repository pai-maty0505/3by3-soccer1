#!/usr/bin/env python3
"""狙う所を変える試験（aim.py）の動画。狙う点 T を、床の上の赤い円（半径 1 m = 届いたと見なす範囲）で描く。
円は動画を描く時だけ足す印で、物理にもロボットの目の画像にも入らない。
    .venv/bin/python scripts/video_aim.py --seeds 5 6 --frame kick --out out/video/aim_kick.mp4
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
import aim  # noqa: E402
import tsinghua  # noqa: E402

W, H = 1280, 720
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[5])
    ap.add_argument("--frame", choices=["world", "kick"], default="kick")
    ap.add_argument("--ball", choices=["eyes", "truth"], default="eyes")
    ap.add_argument("--out", default="out/video/aim.mp4")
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

        def cb(m, d, k, T):
            if "ren" not in st:
                st["ren"] = mujoco.Renderer(m, H, W)
                st["look"] = 0.5 * (d.xpos[k.trunk][:2] + T)
            st["look"] += 0.03 * (0.5 * (d.xpos[k.trunk][:2] + T) - st["look"])
            cam = mujoco.MjvCamera()
            cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            cam.lookat[:] = [st["look"][0], st["look"][1], 0.3]
            cam.distance, cam.azimuth, cam.elevation = 8.0, 225.0, -40.0
            ren = st["ren"]
            ren.update_scene(d, camera=cam)
            scn = ren.scene
            if scn.ngeom < scn.maxgeom:
                g = scn.geoms[scn.ngeom]
                mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CYLINDER, np.array([aim.REACH, 0.005, 0]),
                                    np.array([T[0], T[1], 0.006]), np.eye(3).flatten(), np.array([0.9, 0.1, 0.1, 0.45], np.float32))
                scn.ngeom += 1
            im = Image.fromarray(ren.render())
            dr = ImageDraw.Draw(im)
            dr.rectangle([0, 0, W, 44], fill=(255, 255, 255))
            dr.text((14, 6), f"種 {seed}　清華大学の方策　狙う所＝赤い円（ボールから 4 m・{st.get('alpha', '')}）　{d.time:5.1f} 秒",
                    font=f1, fill=(20, 20, 20))
            wr.send(np.ascontiguousarray(np.asarray(im)))

        rng = np.random.default_rng(seed)
        rng.uniform(-1, 1, 2)
        st["alpha"] = f"{aim.ANGLES[int(rng.integers(len(aim.ANGLES)))]}°"
        rec = aim.run(seed, model, a.ball, a.frame, frame_cb=cb)
        print(rec)
    wr.close()
    print("書いた", a.out)
