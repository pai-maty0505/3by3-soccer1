"""キックオフのように、止まって立った所から「行って待つ」で近い点（0.2〜1.7 m、後ろ・横も）へ動き出した時に倒れるかを数える。
試合（目で測る 48 試合）では、自分だけで倒れた 669 回のうち 479 回がこの場面だった（#7）。256 場面 × 4 体（1024 体）、初めの 3 秒。
    .venv/bin/python scripts/learn/kickoff_diag.py out/train/s1k/model_600.pth
"""
import sys, argparse, math, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ts_train, yaml
c0 = yaml.safe_load(open(ts_train.ROOT / "configs/team.yaml", encoding="utf-8"))
c0["env"].update(goto_prob=1.0, goto_near_prob=1.0, stand_init_prob=1.0, pass_prob=0.0)
cfg_path = "out/tmp_kickoff.yaml"
yaml.safe_dump(c0, open(ts_train.ROOT / cfg_path, "w", encoding="utf-8"), allow_unicode=True)
ap = argparse.Namespace(name="diag_tmp4", cfg=cfg_path, init=sys.argv[1], iters=0, envs=1024, seed=7,
                        save_every=100, save_minutes=30, lr=None, warmup=0, play=1)
r = ts_train.Runner(ap)
env = r.env
obs, infos = env.reset(); st = infos["stacked_obs"]
N = env.num_envs
to = env.goto_pt - env.base_t                     # チームの座標。向きもチームの座標にそろえる
yaw_t = env.base_yaw + (env.team < 0).float() * math.pi
b = torch.atan2(to[:, 1], to[:, 0]) - yaw_t
b = torch.atan2(torch.sin(b), torch.cos(b)).abs() * 180 / math.pi   # 行く点の向き（体の前から何度）
d0 = to.norm(dim=-1)
fell = torch.zeros(N, dtype=torch.bool, device=env.device)
reached = torch.zeros(N, dtype=torch.bool, device=env.device)
for t in range(150):
    with torch.no_grad():
        act = r.model(obs, st)
    pt0 = env.goto_pt.clone()
    obs, rew, done, infos = env.step(act); st = infos["stacked_obs"]
    f = infos["fall"] > 0
    reached |= ~fell & ~f & ((pt0 - env.base_t).norm(dim=-1) < 0.3)
    fell |= f
near = (d0 > 0.15) & (d0 < 1.75)                  # 近い点になった分（場の端・エリアで遠い点のままの分は除く）
rows = [("前（0〜60°）", b < 60), ("横（60〜100°）", (b >= 60) & (b < 100)), ("後ろ（100〜180°）", b >= 100)]
lines = [f"| 近い点へ動き出した数（体） | {int(near.sum())} |",
         f"| 3 秒以内に倒れた割合（全部） | {fell[near].float().mean():.3f} |"]
for name, m in rows:
    m = m & near
    lines.append(f"| 3 秒以内に倒れた割合：点が{name} | {fell[m].float().mean():.3f}（{int(m.sum())} 体） |")
lines.append(f"| 3 秒以内に点から 0.3 m 以内に着いた割合 | {reached[near].float().mean():.3f} |")
w = Path(sys.argv[1])
name = f"kickoff_{w.parent.name}_{w.stem.split('_')[-1]}"
out = ts_train.ROOT / "out" / "eval" / name
out.mkdir(parents=True, exist_ok=True)
(out / "summary.md").write_text(f"# {name}\n\n重み：{sys.argv[1]}。256 場面 × 4 体（1024 体）。全員が止まって立った姿勢から、0.2〜1.7 m の点（向きはでたらめ）へ「行って待つ」。"
                                "初めの 3 秒\n\n| 数えたもの | 値 |\n|---|---|\n" + "\n".join(lines) + "\n")
print("\n".join(lines))
