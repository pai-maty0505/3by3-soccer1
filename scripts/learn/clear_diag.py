"""kc1：キーパーの蹴り出しの場面だけ（kick_kc1.yaml の _clear_scene：自分のゴールの前の止まったボールの後ろ 0.3〜1.0 m から、前 ±60°・6 m 先へ 4〜5 m/s）で、
蹴り出しの後に倒れるかを数える（1024 体 = 512 場面、同じ方策、8 秒ごとに置き直す、60 秒。初めの 8 秒は数えない）。
数えるのは、場面ごとの主役の初めの蹴り（蹴り始め）：0.25 秒後の速さ・前 ±60° に飛んだか・蹴り始めから 3 秒以内に倒れたか・始めてから蹴るまで。
試合の作業 12/21：基準 1.3 の「キーパーが蹴り出した後 3 秒以内に自分だけで倒れた割合 5 % 以下」。
    .venv/bin/python scripts/learn/clear_diag.py out/train/p3e/model_100.pth
kc2（12/22）：0.25 秒後の向き（狙いから 20° 以内・45° 以内・自分のゴールの線の方へ 1 m/s より速い）も数える。
CLEAR_SPOTS=0,1,1,1 で、ボールを置く所の割合（kick_kc2.yaml の clear_spot_prob：今の所・ゴールの線の前・口の横・エリアの横の隅）を変える（名前に _spots が付く）。
"""
import os
import sys, argparse, math, torch, yaml
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ts_train
c0 = yaml.safe_load(open(ts_train.ROOT / "configs/kick_kc1.yaml", encoding="utf-8"))
c0["env"].update(clear_prob=1.0, wall_prob=0.0, passby_prob=0.0, pass2_prob=0.0, scene_end_s=8.0)
SPOTS = os.environ.get("CLEAR_SPOTS", "")
if SPOTS:
    c0["env"]["clear_spot_prob"] = [float(x) for x in SPOTS.split(",")]
CFG = f"out/tmp_clear_{os.getpid()}.yaml"
yaml.safe_dump(c0, open(ts_train.ROOT / CFG, "w", encoding="utf-8"), allow_unicode=True)
ap = argparse.Namespace(name=f"diag_tmp17_{os.getpid()}", cfg=CFG, init=sys.argv[1], iters=0, envs=1024, seed=7,
                        save_every=100, save_minutes=30, lr=None, warmup=0, play=1)
r = ts_train.Runner(ap)
env = r.env
obs, infos = env.reset(); st = infos["stacked_obs"]
N, dev, dt = env.num_envs, env.device, env.dt
SKIP = round(8.0 / dt)
t_scene = torch.zeros(N, device=dev)                       # 主役の場面の始めからの時間
kicked = torch.zeros(N, dtype=torch.bool, device=dev)      # この場面の初めの蹴りをもう数えた
t_kick = torch.full((N,), -1.0, device=dev)                # 初めの蹴り始めからの時間（3 秒見たら -1）
wait = torch.zeros(N, dtype=torch.bool, device=dev)        # 0.25 秒後を待っている
n_scene = n_fall_before = 0
sp, fwd, fell3, tk, cs, back = [], [], [], [], [], []
for t in range(round(float(os.environ.get("CLEAR_SEC", 60)) / dt)):
    on0 = env.kcl_on.clone()                               # 倒れた体は step の中で置き直されて kcl_on が消えるので、step の前で見る
    with torch.no_grad():
        act = r.model(obs, st)
    obs, rew, done, infos = env.step(act); st = infos["stacked_obs"]
    fall = infos["fall"] > 0
    cnt = t >= SKIP
    live = t_kick >= 0                                     # 初めの蹴りの後：3 秒以内に倒れた・3 秒たった
    t_kick = torch.where(live, t_kick + dt, t_kick)
    f3, ok3 = live & fall, live & ~fall & (t_kick >= 3.0)
    if cnt:
        fell3 += [1.0] * int(f3.sum()) + [0.0] * int(ok3.sum())
        n_fall_before += int((on0 & ~kicked & fall).sum())
    t_kick[f3 | ok3] = -1.0
    s = on0 & env.ka_start & ~kicked
    if s.any():
        kicked |= s; wait |= s; t_kick[s] = 0.0
        if cnt:
            tk.append(t_scene[s].clone())
    f = wait & env.ka_fire
    if f.any():
        wait &= ~f
        if cnt:
            v = env.ball_vel_t[f]
            sp.append(v.norm(dim=-1)); fwd.append(torch.atan2(v[:, 1], v[:, 0]).abs() < math.pi / 3)
            cs.append(env.ka_cos[f]); back.append(v[:, 0] < -1.0)
    wait &= ~fall
    t_scene += dt
    new = env.kcl_on & (env.world_length_buf[env.wid] == 0)    # 場面の始め（置き直した後）
    t_scene[new] = 0.0; kicked[new] = False; wait[new] = False; t_kick[new] = -1.0
    if cnt:
        n_scene += int(new.sum())
sp = torch.cat(sp) if sp else torch.zeros(1, device=dev)
fwd = torch.cat(fwd) if fwd else torch.zeros(1, dtype=torch.bool, device=dev)
tk = torch.cat(tk) if tk else torch.zeros(1, device=dev)
cs = torch.cat(cs) if cs else torch.zeros(1, device=dev)
back = torch.cat(back) if back else torch.zeros(1, dtype=torch.bool, device=dev)
mv = sp > 1.0
fell3 = torch.tensor(fell3) if fell3 else torch.zeros(1)
strong = sp > 3.5
lines = [f"| 場面・蹴った（初めの蹴り）・蹴る前に倒れた | {n_scene}・{len(tk)}・{n_fall_before} |",
         f"| 始めてから蹴り始めるまで：中央値・90 % 点 | {tk.median():.2f}・{torch.quantile(tk, 0.9):.2f} 秒 |",
         f"| 0.25 秒後の速さ：中央値・25 %・75 % 点・3.5 m/s より速い割合・5 m/s 以上の割合 | {sp.median():.2f}・{torch.quantile(sp, 0.25):.2f}・{torch.quantile(sp, 0.75):.2f} m/s・{strong.float().mean():.2f}・{(sp >= 5.0).float().mean():.2f} |",
         f"| 前 ±60° に 1 m/s より速く飛んだ割合 | {(fwd & (sp > 1.0)).float().mean():.2f} |",
         f"| 1 m/s より速い蹴り（{int(mv.sum())} 回）のうち：狙いから 20° 以内・45° 以内・自分のゴールの線の方へ 1 m/s より速い割合 | "
         f"{(cs[mv] > math.cos(math.radians(20))).float().mean():.2f}・{(cs[mv] > math.cos(math.radians(45))).float().mean():.2f}・{back[mv].float().mean():.2f} |",
         f"| 蹴り始めから 3 秒以内に倒れた割合（3 秒見られた {len(fell3)} 回のうち） | {fell3.mean():.3f}（{int(fell3.sum())} 回） |"]
w = Path(sys.argv[1])
name = f"clear_{w.parent.name}_{w.stem.split('_')[-1]}" + ("_spots" if SPOTS else "")
out = ts_train.ROOT / "out" / "eval" / name
out.mkdir(parents=True, exist_ok=True)
(out / "summary.md").write_text(f"# {name}\n\n重み：{sys.argv[1]}。キーパーの蹴り出しの場面だけ（kick_kc1.yaml の _clear_scene：自分のゴールの前 1〜3.5 m・横 ±2.5 m の止まったボールの後ろ 0.3〜1.0 m から、"
                                "前 ±60°・6 m 先へ 4〜5 m/s。相手は 6〜10 m。"
                                f"置く所の割合（今の所・ゴールの線の前・口の横・エリアの横の隅）：{c0['env'].get('clear_spot_prob', [1, 0, 0, 0])}）× 512 場面、同じ方策、60 秒（初めの 8 秒は数えない）、8 秒ごとに置き直す。場面ごとの主役の初めの蹴り。目の雑音あり\n\n"
                                "| 数えたもの | 値 |\n|---|---|\n" + "\n".join(lines) + "\n")
print("\n".join(lines))
__import__("shutil").rmtree(ts_train.ROOT / "out" / "train" / f"diag_tmp17_{os.getpid()}", ignore_errors=True)
(ts_train.ROOT / CFG).unlink(missing_ok=True)
