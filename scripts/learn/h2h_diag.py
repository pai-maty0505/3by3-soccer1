"""2 つの重みを戦わせる（青：1 つ目、赤：2 つ目。256 場面 × 2 対 2（1024 体）、30 秒、初めの 6 秒は数えない）。
同じ方策どうし（自己対戦）のゴールの数は、攻めが弱くなっても守りが強くなっても減るので、決まった相手（p1a など）と比べるため。
    .venv/bin/python scripts/learn/h2h_diag.py out/train/s1k/model_600.pth out/train/p1a/model_1000.pth [shoot]
3 つ目に shoot：行って待つ・パスをなくし、全員がゴールを狙う（goto_prob 0・pass_prob 0）
"""
import sys, copy, argparse, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ts_train, yaml
shoot = len(sys.argv) > 3 and sys.argv[3] == "shoot"
c0 = yaml.safe_load(open(ts_train.ROOT / "configs/team.yaml", encoding="utf-8"))
c0["rewards"]["bump_mates_only"] = False                 # 数えるだけ：相手に触れた時も bump にする（動きは変わらない）
if shoot:
    c0["env"]["goto_prob"] = 0.0; c0["env"]["pass_prob"] = 0.0
cfg_path = "out/tmp_h2h.yaml"
yaml.safe_dump(c0, open(ts_train.ROOT / cfg_path, "w", encoding="utf-8"), allow_unicode=True)
ap = argparse.Namespace(name="diag_tmp3", cfg=cfg_path, init=sys.argv[1], iters=0, envs=1024, seed=7,
                        save_every=100, save_minutes=30, lr=None, warmup=0, play=1)
r = ts_train.Runner(ap)
env = r.env
red = copy.deepcopy(r.model)
d = torch.load(ts_train.ROOT / sys.argv[2], map_location=r.device, weights_only=False)
red.load_state_dict(ts_train.widen(d["model"], red.state_dict(), r.cfg["env"]["num_observations"], r.cfg["runner"]["num_stack"]), strict=False)
blue = (env.team > 0)
obs, infos = env.reset(); st = infos["stacked_obs"]
c = dict(steps=0, gb=0.0, gr=0.0, fb=0, fr=0, bb=0, br=0, hb=0, hr=0)
for t in range(1500):
    with torch.no_grad():
        act = torch.where(blue.unsqueeze(-1), r.model(obs, st), red(obs, st))
    obs, rew, done, infos = env.step(act); st = infos["stacked_obs"]
    if t < 300:
        continue
    s = infos["success"]; f = infos["fall"] > 0
    c["gb"] += float(s[blue].sum()) / 2; c["gr"] += float(s[~blue].sum()) / 2
    c["fb"] += int(f[blue].sum()); c["fr"] += int(f[~blue].sum())
    c["bb"] += int(env.bump[blue].sum()); c["br"] += int(env.bump[~blue].sum())
    h = env._reward_contest_hold() > 0                  # 相手がそばなのに、ボールのそばで蹴らずにいる
    c["hb"] += int(h[blue].sum()); c["hr"] += int(h[~blue].sum())
    c["steps"] += 1
mins = c["steps"] * env.dt / 60 * env.W                  # 場面・分
nb = int(blue.sum()); nr = int((~blue).sum())
mins_r = c["steps"] * env.dt / 60                       # 1 体あたりの分
lines = [f"| 青（{sys.argv[1]}）のゴール（1 場面・1 分あたり） | {c['gb'] / mins:.2f} |",
         f"| 赤（{sys.argv[2]}）のゴール（1 場面・1 分あたり） | {c['gr'] / mins:.2f} |",
         f"| 青の倒れた回数（1 体・1 分あたり） | {c['fb'] / (nb * mins_r):.2f} |",
         f"| 赤の倒れた回数（1 体・1 分あたり） | {c['fr'] / (nr * mins_r):.2f} |",
         f"| ほかのロボットに触れていた割合（青・赤） | {c['bb'] / (nb * c['steps']):.3f}・{c['br'] / (nr * c['steps']):.3f} |",
         f"| 相手がボールから 1.5 m 以内なのに、ボールのそば（0.5 m）で蹴らずにいた割合（青・赤） | {c['hb'] / (nb * c['steps']):.3f}・{c['hr'] / (nr * c['steps']):.3f} |"]
a, b = Path(sys.argv[1]), Path(sys.argv[2])
name = f"h2h_{a.parent.name}_{a.stem.split('_')[-1]}_vs_{b.parent.name}_{b.stem.split('_')[-1]}" + ("_shoot" if shoot else "")
out = ts_train.ROOT / "out" / "eval" / name
out.mkdir(parents=True, exist_ok=True)
text = f"# {name}\n\n青：{sys.argv[1]}、赤：{sys.argv[2]}。256 場面 × 2 対 2（1024 体）、30 秒（初めの 6 秒は数えない）{"。行って待つ・パスなし（全員がゴールを狙う）" if shoot else ""}\n\n| 数えたもの | 値 |\n|---|---|\n" + "\n".join(lines) + "\n"
(out / "summary.md").write_text(text)
print(text)
__import__("shutil").rmtree(ts_train.ROOT / "out" / "train" / "diag_tmp3", ignore_errors=True)
