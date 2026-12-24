"""S1 の方策で、キッカーがキーパーエリアの中にいる時の様子を数える（256 場面 × 4 体（1024 体）、30 秒、初めの 6 秒は数えない）。
    .venv/bin/python scripts/learn/area_diag.py out/train/s1e/model_600.pth [名前の後ろ]
"""
import sys, argparse, torch
from pathlib import Path
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import ts_train
ap = argparse.Namespace(name="diag_tmp", cfg="configs/team.yaml", init=sys.argv[1], iters=0, envs=1024, seed=7,
                        save_every=100, save_minutes=30, lr=None, warmup=0, play=1)
r = ts_train.Runner(ap)
env = r.env
obs, infos = env.reset(); st = infos["stacked_obs"]
c = dict(steps=0, area=0, own=0, opp=0, goto=0, chaser=0, ball_deep=0, ball_in=0, ball_near=0, new=0, ball_toward=0, g_steps=0, g_near=0, g_dist=0.0, falls=0, falls_quick=0, goals=0.0)
for t in range(1500):
    with torch.no_grad():
        act = r.model(obs, st)
    life = env.episode_length_buf.clone()                   # 倒れる前の、起き上がって（置かれて）からの歩数
    obs, rew, done, infos = env.step(act); st = infos["stacked_obs"]
    if t < 300:
        continue
    c["falls"] += int((infos["fall"] > 0).sum())
    c["goals"] += float(infos["success"].sum()) / 2      # 入れたチームの 2 体に 1 が立つ
    c["falls_quick"] += int(((infos["fall"] > 0) & (life < 50)).sum())
    ina = env._in_area(env.base_pos[:, :2], 0.2)
    c["steps"] += env.num_envs; c["area"] += int(ina.sum())
    own = env.base_t[:, 0] < 0
    c["own"] += int((ina & own).sum()); c["opp"] += int((ina & ~own).sum())
    c["goto"] += int((ina & env.goto_mode).sum()); c["chaser"] += int((ina & env._chaser()).sum())
    c["ball_deep"] += int((ina & env._in_area(env.ball_pos[:, :2], -0.3)).sum())
    c["ball_in"] += int((ina & env._in_area(env.ball_pos[:, :2], 0.0)).sum())
    c["ball_near"] += int((ina & ((env.ball_pos[:, :2] - env.base_pos[:, :2]).norm(dim=-1) < 1.0)).sum())
    c["new"] += int((ina & (env.episode_length_buf < 50)).sum())
    g = env.goto_mode
    d = (env.goto_pt - env.base_t).norm(dim=-1)
    c["g_steps"] += int(g.sum()); c["g_near"] += int((g & (d < 0.3)).sum()); c["g_dist"] += float(d[g].sum())
a = c["area"]
lines = [f"| エリアの中の割合 | {a / c['steps']:.3f} |"]
for k, lab in [("own", "うち自分のゴールのエリア"), ("opp", "うち相手のゴールのエリア"), ("goto", "うち行って待つの途中"), ("chaser", "うちボールに一番近い味方"),
               ("ball_in", "うちボールもエリアの中"), ("ball_deep", "うちボールがエリアの縁から 0.3 m より奥"), ("ball_near", "うちボールが 1 m 以内"),
               ("new", "うち起き上がって 1 秒以内")]:
    lines.append(f"| {lab} | {c[k] / max(a, 1):.2f} |")
lines.append(f"| 行って待つの間：点から 0.3 m 以内の割合 | {c['g_near'] / max(c['g_steps'], 1):.3f} |")
lines.append(f"| 行って待つの間：点までの平均 | {c['g_dist'] / max(c['g_steps'], 1):.2f} m |")
lines.append(f"| 倒れた回数（1 体・1 分あたり） | {c['falls'] / (c['steps'] * env.dt / 60):.2f} |")
lines.append(f"| ゴール（1 場面・1 分あたり） | {c['goals'] / (c['steps'] / env.R * env.dt / 60):.2f} |")
lines.append(f"| うち置かれて（起き上がって）1 秒以内に倒れた | {c['falls_quick'] / max(c['falls'], 1):.2f} |")
w = Path(sys.argv[1])
name = f"area_{w.parent.name}_{w.stem.split('_')[-1]}" + (sys.argv[2] if len(sys.argv) > 2 else "")   # 2 つ目：名前の後ろに足す（前の結果を上書きしないため）
out = ts_train.ROOT / "out" / "eval" / name
out.mkdir(parents=True, exist_ok=True)
text = f"# {name}\n\n重み：{sys.argv[1]}、256 場面 × 4 体（1024 体）、30 秒（初めの 6 秒は数えない）\n\n| 数えたもの | 値 |\n|---|---|\n" + "\n".join(lines) + "\n"
(out / "summary.md").write_text(text)
print(text)
__import__("shutil").rmtree(ts_train.ROOT / "out" / "train" / "diag_tmp", ignore_errors=True)
