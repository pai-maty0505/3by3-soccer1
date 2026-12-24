"""p1g：1 体が「点へ歩いて止まり、ボールの方を向いて立つ」をできているかを数える（1024 体、40 秒、初めの 4 秒は数えない。全員が行って待つ）。
点は今いる所から 1〜4 m（前・横・後ろ）。点で 2 秒止まるたびに次の点へ。role_reach（S1、4 体の場）と同じく、点が決まってから 5 秒後に点の 0.5 m 以内にいた割合を出す。
    .venv/bin/python scripts/learn/goto_p1_diag.py out/train/p1g/model_300.pth
"""
import os
import sys, math, argparse, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ts_train, yaml
CFG = os.environ.get("GOTO_CFG", "configs/kick_g.yaml")
c0 = yaml.safe_load(open(ts_train.ROOT / CFG, encoding="utf-8"))
e = c0["env"]
e["wrong_side_prob"] = e["roll_prob"] = e["save_prob"] = 0.0
e["p1_goto_prob"], e["p1_goto_again"], e["scene_end_s"] = 1.0, 1.0, 1000.0
if not os.environ.get("GOTO_BUMP"):                  # 横から押す（bump_*）は、比べやすいように外す（GOTO_BUMP=1 で入れたまま）
    c0["randomization"]["bump_interval_s"] = 0.0
cfg_path = f"out/tmp_goto_diag_{os.getpid()}.yaml"
yaml.safe_dump(c0, open(ts_train.ROOT / cfg_path, "w", encoding="utf-8"), allow_unicode=True)
ap = argparse.Namespace(name=f"diag_tmp7_{os.getpid()}", cfg=cfg_path, init=sys.argv[1], iters=0, envs=1024, seed=7,
                        save_every=100, save_minutes=30, lr=None, warmup=0, play=1)
r = ts_train.Runner(ap)
env = r.env
obs, infos = env.reset(); st = infos["stacked_obs"]
N, dev = env.num_envs, env.device
H = int(round(5.0 / env.dt))
leg_t = torch.full((N,), -1, device=dev, dtype=torch.long)   # 点が決まってからの歩数（-1：数えない）
leg_dir = torch.zeros(N, dtype=torch.long, device=dev)       # 0 前・1 横・2 後ろ
prev_pt = env.goto_pt.clone(); prev_mode = torch.zeros_like(env.goto_mode)   # 始めの点も数える
d5, dir5 = [], []
falls = steps_goto = still_far = far_steps = 0
look, spd = [], []
for t in range(2000):
    with torch.no_grad():
        act = r.model(obs, st)
    obs, rew, done, infos = env.step(act); st = infos["stacked_obs"]
    new = env.goto_mode & (~prev_mode | (env.goto_pt - prev_pt).norm(dim=-1).gt(1e-4))
    if new.any():
        to = env.goto_pt[new] - env.base_t[new]
        a = torch.atan2(to[:, 1], to[:, 0]) - env.base_yaw_t[new]
        a = torch.atan2(torch.sin(a), torch.cos(a)).abs()
        leg_dir[new] = (a > math.pi / 4).long() + (a > 3 * math.pi / 4).long()
        leg_t[new] = 0
    prev_pt, prev_mode = env.goto_pt.clone(), env.goto_mode.clone()
    fell = infos["fall"] > 0
    leg_t[fell | ~env.goto_mode] = -1
    if t >= 200:
        d = (env.goto_pt - env.base_t).norm(dim=-1)
        v = env.root_lin_vel[:, :2].norm(dim=-1)
        steps_goto += int(env.goto_mode.sum())
        falls += int((fell & prev_mode).sum())
        far = env.goto_mode & (d > 1.0)
        far_steps += int(far.sum()); still_far += int((far & (v < 0.15)).sum())
        spd.append(v[far])
        at = env.goto_mode & (d < 0.5)
        to = env.ball_pos[:, :2] - env.base_pos[:, :2]
        look.append(torch.cos(torch.atan2(to[:, 1], to[:, 0]) - env.base_yaw)[at])
        hit = leg_t == H
        if hit.any():
            d5.append(d[hit]); dir5.append(leg_dir[hit])
    leg_t[leg_t >= 0] += 1
d5, dir5, look, spd = torch.cat(d5), torch.cat(dir5), torch.cat(look), torch.cat(spd)
minutes = steps_goto * env.dt / 60
lines = [f"| 数えた点（倒れずに 5 秒たった回数） | {len(d5)} |",
         f"| 5 秒後に点から 0.3 m 以内・0.5 m 以内・1 m より遠い割合 | {(d5 < 0.3).float().mean():.3f}・{(d5 < 0.5).float().mean():.3f}・{(d5 > 1.0).float().mean():.3f} |",
         f"| 5 秒後の点までの距離の中央値 | {d5.median():.2f} m |",
         "| 点が前・横・後ろにあった時、5 秒後に 0.5 m 以内の割合（回数） | " + "・".join(f"{(d5[dir5 == k] < 0.5).float().mean():.3f}（{int((dir5 == k).sum())}）" for k in range(3)) + " |",
         f"| 点から 1 m より遠い間に立ち止まっていた割合（0.15 m/s より遅い）・歩く速さの中央値 | {still_far / max(far_steps, 1):.3f}・{spd.median():.2f} m/s |",
         f"| 点の 0.5 m 以内で、胴がボールの方を向いている（ずれ 30° 以内）割合 | {(look > math.cos(math.pi / 6)).float().mean():.3f} |",
         f"| 行って待つの間に倒れた（1 体・1 分あたり） | {falls / max(minutes, 1e-6) / 1:.2f} |"]
w = Path(sys.argv[1])
name = f"goto_p1_{w.parent.name}_{w.stem.split('_')[-1]}"
out = ts_train.ROOT / "out" / "eval" / name
out.mkdir(parents=True, exist_ok=True)
(out / "summary.md").write_text(f"# {name}\n\n重み：{sys.argv[1]}。1 体 × 1024、40 秒（初めの 4 秒は数えない）。全員が行って待つ（{CFG}）：点は今いる所から 1〜4 m（前・横・後ろ）、"
                                "点で 2 秒止まると次の点へ。ボールは止まったまま、点への線から 1.2 m より離れた所\n\n"
                                "| 数えたもの | 値 |\n|---|---|\n" + "\n".join(lines) + "\n")
print("\n".join(lines))
__import__("shutil").rmtree(ts_train.ROOT / "out" / "train" / f"diag_tmp7_{os.getpid()}", ignore_errors=True); (ts_train.ROOT / cfg_path).unlink(missing_ok=True)
