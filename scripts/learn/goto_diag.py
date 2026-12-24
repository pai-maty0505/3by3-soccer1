"""S1 の方策で「行って待つ」の 1 回ごとの様子を数える（256 場面 × 4 体（1024 体）、60 秒）。行く点に着いたか・何で終わったか・近づく速さ。
    .venv/bin/python scripts/learn/goto_diag.py out/train/s1j/model_600.pth
"""
import sys, argparse, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ts_train
ap = argparse.Namespace(name="diag_tmp2", cfg="configs/team.yaml", init=sys.argv[1], iters=0, envs=1024, seed=7,
                        save_every=100, save_minutes=30, lr=None, warmup=0, play=1)
r = ts_train.Runner(ap)
env = r.env
obs, infos = env.reset(); st = infos["stacked_obs"]
N = env.num_envs
d0 = (env.goto_pt - env.base_t).norm(dim=-1)     # 始めの距離
dmin = d0.clone(); t0 = torch.zeros(N, device=env.device); reached = torch.zeros(N, dtype=torch.bool, device=env.device)
t_reach = torch.zeros(N, device=env.device)
hold = torch.zeros(N, device=env.device)   # 点から 0.3 m 以内に続けていた一番長い歩数
at_n, at_v = 0, 0.0                        # 点から 0.3 m 以内の歩数と、その時の速さの合計
ends = dict(done=0, fall=0, world=0)             # 待ち終えてボールへ戻った・倒れた・場面の終わり
segs = []                                        # (始めの距離, 着いたか, 着くまでの秒, 一番近づいた距離, 続いた秒)
for t in range(3000):
    with torch.no_grad():
        act = r.model(obs, st)
    pt0 = env.goto_pt.clone(); was = env.goto_mode.clone()
    obs, rew, done, infos = env.step(act); st = infos["stacked_obs"]
    fall = infos["fall"] > 0
    wr = env.world_reset_buf[env.wid]
    d = (pt0 - env.base_t).norm(dim=-1)
    live = was & ~fall & ~wr                      # 前の歩と同じ「行って待つ」が続いている（倒れた・置き直した時の位置は数えない）
    dmin = torch.where(live, torch.minimum(dmin, d), dmin)
    at = live & (d < 0.3)
    at_n += int(at.sum()); at_v += float(env.root_lin_vel[:, :2].norm(dim=-1)[at].sum())
    hold = torch.where(live, torch.maximum(hold, env.goto_cnt), hold)
    newr = live & ~reached & (d < 0.3)
    t_reach = torch.where(newr, (t + 1 - t0) * env.dt, t_reach); reached |= newr
    fin_world = was & wr
    fin_fall = was & fall & ~wr
    fin_done = was & ~fall & ~wr & ~env.goto_mode
    fin = fin_done | fin_fall | fin_world
    ends["done"] += int(fin_done.sum()); ends["fall"] += int(fin_fall.sum()); ends["world"] += int(fin_world.sum())
    for i in fin.nonzero().flatten().tolist():
        segs.append((float(d0[i]), bool(reached[i]), float(t_reach[i]), float(dmin[i]), float((t + 1 - t0[i]) * env.dt), float(hold[i] * env.dt)))
    start = env.goto_mode & (~was | fall | wr)
    d0 = torch.where(start, (env.goto_pt - env.base_t).norm(dim=-1), d0)
    dmin = torch.where(start, d0, dmin); t0 = torch.where(start, torch.full_like(t0, t + 1), t0)
    reached &= ~start; hold = torch.where(start, torch.zeros_like(hold), hold); t_reach = torch.where(start, torch.zeros_like(t_reach), t_reach)
S = torch.tensor(segs)
n = len(segs)
lines = [f"| 「行って待つ」の回数（終わったもの） | {n} |",
         f"| うち待ち終えてボールへ戻った | {ends['done'] / max(n, 1):.2f} |",
         f"| うち倒れて終わった（新しい点になる） | {ends['fall'] / max(n, 1):.2f} |",
         f"| うち場面の終わり | {ends['world'] / max(n, 1):.2f} |",
         f"| 点から 0.3 m 以内に一度でも着いた割合 | {S[:, 1].mean():.2f} |",
         f"| 始めの距離（平均） | {S[:, 0].mean():.2f} m |",
         f"| 一番近づいた距離（中央値） | {S[:, 3].median():.2f} m |",
         f"| 続いた長さ（平均） | {S[:, 4].mean():.1f} 秒 |"]
if S[:, 1].any():
    R_ = S[S[:, 1] > 0]
    lines.append(f"| 着いた時：着くまで（中央値） | {R_[:, 2].median():.1f} 秒 |")
    lines.append(f"| 着いた時：点から 0.3 m 以内に続けていた一番長い時間（中央値） | {R_[:, 5].median():.2f} 秒 |")
    lines.append(f"| 着いた時：1 秒以上続けた割合 | {(R_[:, 5] >= 1.0).float().mean():.2f} |")
    lines.append(f"| 点から 0.3 m 以内の時の速さ（平均） | {at_v / max(at_n, 1):.2f} m/s |")
    lines.append(f"| 着いた時：始めの距離 ÷ 着くまで（中央値） | {(R_[:, 0] / R_[:, 2].clamp(min=0.1)).median():.2f} m/s |")
nr = S[S[:, 1] == 0]
if len(nr):
    lines.append(f"| 着かなかった時：一番近づいた距離（中央値） | {nr[:, 3].median():.2f} m |")
    lines.append(f"| 着かなかった時：近づいた割合（1 − 一番近い ÷ 始め、中央値） | {(1 - nr[:, 3] / nr[:, 0].clamp(min=0.1)).median():.2f} |")
w = Path(sys.argv[1])
name = f"goto_{w.parent.name}_{w.stem.split('_')[-1]}"
out = ts_train.ROOT / "out" / "eval" / name
out.mkdir(parents=True, exist_ok=True)
text = f"# {name}\n\n重み：{sys.argv[1]}、256 場面 × 4 体（1024 体）、60 秒\n\n| 数えたもの | 値 |\n|---|---|\n" + "\n".join(lines) + "\n"
(out / "summary.md").write_text(text)
print(text)
__import__("shutil").rmtree(ts_train.ROOT / "out" / "train" / "diag_tmp2", ignore_errors=True)
