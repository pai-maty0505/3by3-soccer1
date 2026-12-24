"""S1 の方策の蹴りが、狙う所（aim）へ向かっているかを数える（256 場面 × 4 体（1024 体）、30 秒、初めの 6 秒は数えない。行って待つ・パスなし）。
試合では、0.25 秒後に 1〜6 m/s の蹴りの 60〜69 % が狙いから 45° 以上ずれていた（#7）。蹴り：足のそばでボールが 1 歩で 0.5 m/s より速くなった時。
    .venv/bin/python scripts/learn/kick_diag.py out/train/s1k/model_600.pth
  KICK_PASS=1：全員パス（味方へ pass_speed で蹴る）にして数える（名前の後ろに _pass）。試合では、S1 の弱いパスの狙いから 20° 以内は 27 %、
  p1a の 5 m/s より速い蹴りは 80 %（試合の側の調べ、12/16）。S2 では「3〜4 m/s で 20° 以内」を見る
"""
import os
import sys, argparse, math, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ts_train, yaml
c0 = yaml.safe_load(open(ts_train.ROOT / "configs/team.yaml", encoding="utf-8"))
c0["env"]["goto_prob"] = 0.0; c0["env"]["pass_prob"] = 1.0 if os.environ.get("KICK_PASS") else 0.0
envs = int(os.environ.get("KICK_ENVS", 1024))  # 体の数（例：KICK_ENVS=4096。名前の後ろに _e4096 がつく）。パスの蹴りは少ないので、数を増やして測る
fov = os.environ.get("KICK_FOV")                # 横の視野を変えて測る（例：KICK_FOV=180。名前の後ろに _fov180 がつく）
if fov:
    c0["asset"]["camera_fov"][0] = float(fov)
cfg_path = f"out/tmp_kick_diag_{os.getpid()}.yaml"
yaml.safe_dump(c0, open(ts_train.ROOT / cfg_path, "w", encoding="utf-8"), allow_unicode=True)
ap = argparse.Namespace(name=f"diag_tmp5_{os.getpid()}", cfg=cfg_path, init=sys.argv[1], iters=0, envs=envs, seed=7,
                        save_every=100, save_minutes=30, lr=None, warmup=0, play=1)
r = ts_train.Runner(ap)
env = r.env
obs, infos = env.reset(); st = infos["stacked_obs"]
W, dev = env.W, env.device
cd = torch.full((W,), -1, device=dev)             # 蹴ってから 0.25 秒（12 歩）を数える。-1 は待っていない
aim = torch.zeros(W, 2, device=dev)               # 蹴った時の、狙う向き（世界の座標）
BINS = [(1, 2), (2, 4), (4, 6), (6, 99), (3, 4)]
n = [0] * len(BINS); off = [0] * len(BINS); in20 = [0] * len(BINS); steps = 0
for t in range(1500):
    with torch.no_grad():
        act = r.model(obs, st)
    obs, rew, done, infos = env.step(act); st = infos["stacked_obs"]
    cd[env.world_reset_buf] = -1
    cd[cd > 0] -= 1
    m = cd == 0
    if t >= 300 and m.any():
        v = env.ball_vel_w[m, :2]
        sp = v.norm(dim=-1)
        cos = (v * aim[m]).sum(-1) / sp.clamp(min=1e-6)
        for k, (lo, hi) in enumerate(BINS):
            b = (sp >= lo) & (sp < hi)
            n[k] += int(b.sum()); off[k] += int((b & (cos < math.cos(math.pi / 4))).sum()); in20[k] += int((b & (cos > math.cos(math.pi / 9))).sum())
    cd[m] = -1
    if t >= 300:
        steps += 1
    e2b = (env.feet_edge_pos[..., 0:2] - env.ball_pos[:, None, None, 0:2]).norm(dim=-1).min(-1).values.min(-1).values
    dv = env.ball_vel_w.norm(dim=-1) - env.last_ball_vel_w.norm(dim=-1)
    kicked = (e2b < 0.25) & (dv[env.wid] > 0.5) & ~env.goto_mode
    if os.environ.get("KICK_PASS"):                 # パスの途中の蹴りだけ（パスを出し終えるとシュートに戻る）
        kicked &= env.pass_mode
    g = env.aim_t - env.ball_t
    u = g / g.norm(dim=-1, keepdim=True).clamp(min=1e-6) * env.team.unsqueeze(-1)   # チームの座標 → 世界の座標
    for i in kicked.nonzero().flatten().tolist():
        w = int(env.wid[i])
        if cd[w] < 0:
            cd[w] = 12; aim[w] = u[i]
minutes = steps * env.dt / 60
lines = []
for k, (lo, hi) in enumerate(BINS):
    lab = f"{lo}〜{hi} m/s" if hi < 99 else f"{lo} m/s 以上"
    lines.append(f"| 0.25 秒後に {lab}：1 場面・1 分あたりの数・狙いから 45° 以上ずれた割合・20° 以内の割合（数えた蹴り） | {n[k] / W / minutes:.2f}・{off[k] / max(n[k], 1):.2f}・{in20[k] / max(n[k], 1):.2f}（{int(n[k])}） |")
w = Path(sys.argv[1])
name = f"kick_{w.parent.name}_{w.stem.split('_')[-1]}" + ("_pass" if os.environ.get("KICK_PASS") else "") + (f"_fov{fov}" if fov else "") + (f"_e{envs}" if envs != 1024 else "")
out = ts_train.ROOT / "out" / "eval" / name
out.mkdir(parents=True, exist_ok=True)
(out / "summary.md").write_text(f"# {name}\n\n重み：{sys.argv[1]}。{envs // 4} 場面 × 4 体（{envs} 体）、30 秒（初めの 6 秒は数えない）。視野 {c0['asset']['camera_fov'][0]:g}°。"
                                f"{'全員パス（パスの途中の蹴りだけ）' if os.environ.get('KICK_PASS') else '行って待つ・パスなし'}。"
                                "蹴り：足のそばでボールが 1 歩で 0.5 m/s より速くなった時（行って待つ途中は除く）\n\n| 数えたもの | 値 |\n|---|---|\n" + "\n".join(lines) + "\n")
print("\n".join(lines))
__import__("shutil").rmtree(ts_train.ROOT / "out" / "train" / f"diag_tmp5_{os.getpid()}", ignore_errors=True); (ts_train.ROOT / cfg_path).unlink(missing_ok=True)
