"""パスの正確さ：止まったボールを、3〜6 m 先の点へパスの強さ（2.5〜3.5 m/s）で蹴る時の、0.25 秒後のボールの向きのずれを数える。
1 体で歩いて蹴る場面だけ（kick_p2x.yaml の away：相手はボールから 6〜10 m）にして、場面が始まるたびに各場面の 1 体目の狙いを、
ボールから 3〜6 m・相手のゴールの向き ±1.2 rad の点（_aim_pick の中の点と同じ置き方）にする（1024 体 = 512 場面、8 秒ごとに置き直す、60 秒）。
数えるのは、場面ごとの初めの蹴り（ボールが 0.3 m/s より遅い時に蹴り始めた）だけ。
試合の作業 12/20：最終目標「ボールを奪った選手が前の味方へパス、その選手がシュート」。4.5 m 先で 20° ずれると 1.6 m 外れる。
    .venv/bin/python scripts/learn/passaim_diag.py out/train/p2zb/model_100.pth
"""
import os
import sys, argparse, math, torch, yaml
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ts_train
import scene
c0 = yaml.safe_load(open(ts_train.ROOT / "configs/kick_p2x.yaml", encoding="utf-8"))
c0["env"].update(duel_prob=0.0, away_prob=1.0, goto_prob=0.0, wall_prob=0.0, passby_prob=0.0, scene_end_s=8.0)
CFG = f"out/tmp_passaim_{os.getpid()}.yaml"
yaml.safe_dump(c0, open(ts_train.ROOT / CFG, "w", encoding="utf-8"), allow_unicode=True)
ap = argparse.Namespace(name=f"diag_tmp15_{os.getpid()}", cfg=CFG, init=sys.argv[1], iters=0, envs=1024, seed=7,
                        save_every=100, save_minutes=30, lr=None, warmup=0, play=1)
r = ts_train.Runner(ap)
env = r.env
obs, infos = env.reset(); st = infos["stacked_obs"]
N, dev, dt = env.num_envs, env.device, env.dt
me = torch.arange(N, device=dev) % env.R == 0            # 各場面の 1 体目（相手は遠くに置かれる）
lim = torch.tensor([scene.FIELD_X - 1.0, scene.FIELD_Y - 1.0], device=dev)
done_k = torch.zeros(N, dtype=torch.bool, device=dev)    # この場面の初めの蹴りを数えた（数え始めた）
wait = torch.zeros(N, dtype=torch.bool, device=dev)      # 初めの蹴りの 0.25 秒後を待っている
seen = torch.zeros(N, dtype=torch.bool, device=dev)      # この場面の狙いをもう置いた（world_length_buf が 0・1 の 2 歩で 2 回置かない）
dist0 = torch.zeros(N, device=dev); still0 = torch.zeros(N, dtype=torch.bool, device=dev)
ang, dd, spd, want, asked = [], [], [], [], []
n_scene = 0
for t in range(3000):
    wl = env.world_length_buf[env.wid] <= 1
    seen &= wl
    new = me & wl & ~seen & ~env.goto_mode
    seen |= new
    if new.any():                                         # 場面の始め：狙いを中の点にする（チームの座標）
        k = new.nonzero().flatten()
        n = len(k)
        a = torch.empty(n, device=dev).uniform_(-1.2, 1.2)
        pt = env.ball_t[k] + torch.empty(n, 1, device=dev).uniform_(3.0, 6.0) * torch.stack([torch.cos(a), torch.sin(a)], -1)
        env.pt_aim[k] = torch.maximum(torch.minimum(pt, lim), -lim)
        env.pt_mode[k] = True
        env.kick_v[k] = torch.empty(n, device=dev).uniform_(2.5, 3.5)
        done_k[k] = False; wait[k] = False
        if t > 0:
            n_scene += n
    with torch.no_grad():
        act = r.model(obs, st)
    obs, rew, done, infos = env.step(act); st = infos["stacked_obs"]
    s = me & env.ka_start & ~done_k & env.pt_mode
    if s.any():
        done_k |= s; wait |= s
        dist0[s] = (env.aim_t[s] - env.ball_t[s]).norm(dim=-1)
        still0[s] = env.last_ball_vel_w[env.wid[s]].norm(dim=-1) < 0.3
    f = wait & env.ka_fire
    if f.any():
        wait &= ~f
        g = f & still0
        if g.any():
            ang.append(torch.rad2deg(torch.acos(env.ka_cos[g].clamp(-1, 1))))
            dd.append(dist0[g]); spd.append(env.ka_sp[g]); want.append(env.ka_v[g] - env.cfg["env"].get("soft_decel", 0.643) * 0.25); asked.append(env.ka_v[g])
    wait &= ~(infos["fall"] > 0)
ang, dd, spd, want, asked = torch.cat(ang), torch.cat(dd), torch.cat(spd), torch.cat(want), torch.cat(asked)
lines = []
for lo, hi in [(3.0, 5.0), (5.0, 6.5), (0.0, 99.0)]:
    b = (dd >= lo) & (dd < hi)
    x, d, s = ang[b], dd[b], spd[b]
    lab = f"狙う点まで {lo:g}〜{hi:g} m" if hi < 99 else "全部"
    lat = (d * torch.tan(torch.deg2rad(x.clamp(max=89.0)))).abs()
    lines.append(f"| {lab}（{int(b.sum())} 回）：0.25 秒後に狙いから 10° 以内・20° 以内・45° より外の割合 | "
                 f"{(x < 10).float().mean():.2f}・{(x < 20).float().mean():.2f}・{(x > 45).float().mean():.2f} |")
    lines.append(f"| {lab}：向きのずれの中央値・点での横のずれの中央値（45° 以内の蹴り）・0.25 秒後の速さの中央値・言われた強さ ±0.5 m/s の割合 | "
                 f"{x.median():.1f}°・{lat[x < 45].median() if (x < 45).any() else float('nan'):.2f} m・{s.median():.2f} m/s・{((s - want[b]).abs() < 0.5).float().mean():.2f} |")
# 試合の作業 12/20：試合でパスを弱く言っても、蹴った後の速さの中央値は 3.3〜3.6 m/s のまま。言われた強さごとに、0.25 秒後の速さを見る
for lo, hi in [(2.5, 2.83), (2.83, 3.17), (3.17, 3.5)]:
    b = (asked >= lo) & (asked < hi + 1e-6) & (ang < 45)
    q = torch.quantile(spd[b], torch.tensor([0.25, 0.5, 0.75], device=dev)) if b.sum() > 1 else torch.zeros(3)
    lines.append(f"| 言われた強さ {lo:g}〜{hi:g} m/s（狙いから 45° 以内、{int(b.sum())} 回）：0.25 秒後に望む速さ（言われた強さ − 0.16）の中央値・0.25 秒後の速さの 25・50・75 % 点 | "
                 f"{want[b].median() if b.any() else float('nan'):.2f}・{q[0]:.2f}・{q[1]:.2f}・{q[2]:.2f} m/s |")
lines.append(f"| 場面・数えた初めの蹴り（止まったボールから） | {n_scene}・{len(ang)} |")
w = Path(sys.argv[1])
name = f"passaim_{w.parent.name}_{w.stem.split('_')[-1]}"
out = ts_train.ROOT / "out" / "eval" / name
out.mkdir(parents=True, exist_ok=True)
(out / "summary.md").write_text(f"# {name}\n\n重み：{sys.argv[1]}。1 体で歩いて蹴る場面だけ（kick_p2x.yaml の away：相手はボールから 6〜10 m）× 512 場面、60 秒、8 秒ごとに置き直す。"
                                "場面の始めに 1 体目の狙いを、ボールから 3〜6 m・相手のゴールの向き ±1.2 rad の点、強さ 2.5〜3.5 m/s にする。"
                                "場面ごとの初めの蹴り（止まったボールから）の 0.25 秒後のボールの向きと速さ。目の雑音あり\n\n"
                                "| 数えたもの | 値 |\n|---|---|\n" + "\n".join(lines) + "\n")
print("\n".join(lines))
__import__("shutil").rmtree(ts_train.ROOT / "out" / "train" / f"diag_tmp15_{os.getpid()}", ignore_errors=True)
(ts_train.ROOT / CFG).unlink(missing_ok=True)
