"""止まったボールへ追う速さ：1 体で歩いて蹴る場面だけ（kick_p2x.yaml の away：相手はボールから 6〜10 m）にして、
ボールが遅い（0.3 m/s より遅い）間の、ボールへ近づく速さを、ボールまでの距離ごとに数える（1024 体 = 512 場面、30 秒、初めの 6 秒は数えない）。
試合で「止まったボールに誰も行かない時間」のほとんどが、追う役が 3〜4.5 m 離れた所から歩いている途中だった（試合の作業 12/20）。
    .venv/bin/python scripts/learn/chase_diag.py out/train/p2w/model_100.pth
"""
import os
import sys, argparse, torch, yaml
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ts_train
c0 = yaml.safe_load(open(ts_train.ROOT / "configs/kick_p2x.yaml", encoding="utf-8"))
c0["env"].update(duel_prob=0.0, away_prob=1.0, goto_prob=0.0, wall_prob=0.0, passby_prob=0.0)
CFG = f"out/tmp_chase_{os.getpid()}.yaml"
yaml.safe_dump(c0, open(ts_train.ROOT / CFG, "w", encoding="utf-8"), allow_unicode=True)
ap = argparse.Namespace(name=f"diag_tmp14_{os.getpid()}", cfg=CFG, init=sys.argv[1], iters=0, envs=1024, seed=7,
                        save_every=100, save_minutes=30, lr=None, warmup=0, play=1)
r = ts_train.Runner(ap)
env = r.env
obs, infos = env.reset(); st = infos["stacked_obs"]
N, dev, dt = env.num_envs, env.device, env.dt
me = torch.arange(N, device=dev) % env.R == 0            # 各場面の 1 体目（相手は遠くに置かれる）
BINS = [(1.0, 2.0), (2.0, 3.0), (3.0, 4.5), (4.5, 8.0)]
vs = {b: [] for b in BINS}
sp = {b: [] for b in BINS}
for t in range(1500):
    p0 = env.base_pos[:, :2].clone()
    with torch.no_grad():
        act = r.model(obs, st)
    obs, rew, done, infos = env.step(act); st = infos["stacked_obs"]
    if t < 300:
        continue
    v = (env.base_pos[:, :2] - p0) / dt
    to = env.ball_pos[:, :2] - p0
    d = to.norm(dim=-1)
    vap = (v * to).sum(-1) / d.clamp(min=1e-3)
    ok = me & ~env.goto_mode & (env.ball_vel[:, :2].norm(dim=-1) < 0.3) & ~(infos["fall"] > 0) & (v.norm(dim=-1) < 3.0)   # 置き直した歩は飛ぶので除く
    for b in BINS:
        k = ok & (d >= b[0]) & (d < b[1])
        if k.any():
            vs[b].append(vap[k]); sp[b].append(v[k].norm(dim=-1))
lines = []
for b in BINS:
    x = torch.cat(vs[b]) if vs[b] else torch.zeros(1, device=dev)
    s = torch.cat(sp[b]) if sp[b] else torch.zeros(1, device=dev)
    q = torch.quantile(x[:100000].float(), torch.tensor([0.25, 0.5, 0.75], device=dev)) if len(x) > 1 else torch.zeros(3)
    lines.append(f"| ボールまで {b[0]}〜{b[1]} m：ボールへ近づく速さ 25・50・75 % 点（m/s）・速さの中央値・0.3 m/s より遅い割合（{len(x)} 歩） | "
                 f"{q[0]:.2f}・{q[1]:.2f}・{q[2]:.2f}・{s.median():.2f}・{(x < 0.3).float().mean():.2f} |")
w = Path(sys.argv[1])
name = f"chase_{w.parent.name}_{w.stem.split('_')[-1]}"
out = ts_train.ROOT / "out" / "eval" / name
out.mkdir(parents=True, exist_ok=True)
(out / "summary.md").write_text(f"# {name}\n\n重み：{sys.argv[1]}。1 体で歩いて蹴る場面だけ（kick_p2x.yaml の away：相手はボールから 6〜10 m、行って待つ・板・通るボールはなし）× 512 場面、"
                                "30 秒（初めの 6 秒は数えない）。各場面の 1 体目の、ボールが 0.3 m/s より遅い・倒れていない歩の、ボールへ近づく速さ（胴の動き）。目の雑音あり\n\n"
                                "| 数えたもの | 値 |\n|---|---|\n" + "\n".join(lines) + "\n")
print("\n".join(lines))
__import__("shutil").rmtree(ts_train.ROOT / "out" / "train" / f"diag_tmp14_{os.getpid()}", ignore_errors=True)
(ts_train.ROOT / CFG).unlink(missing_ok=True)
