"""p4a：2 対 2 のパスの場面だけにして数える（同じ方策 4 体、1024 体 = 256 場面、60 秒、8 秒ごとに置き直す、初めの 8 秒は数えない）。
止まったボールの後ろに出し手、3〜8 m 前に受け手（行って待つ）、相手 2 体は 2.5〜6 m から取りに来る（ts_env._pass2_scene）。
場面の終わり方（受け手が先に触れた・相手が先・出し手がまた触れた・時間切れ・倒れた・蹴る前に終わった）と、出し手の蹴りの 0.25 秒後の向き・速さ。
    .venv/bin/python scripts/learn/pass2_diag.py out/train/p3e/model_100.pth
"""
import os
import sys, argparse, torch, yaml
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ts_train
c0 = yaml.safe_load(open(ts_train.ROOT / "configs/kick_p4a.yaml", encoding="utf-8"))
c0["env"].update(duel_prob=0.0, away_prob=0.0, goto_prob=0.0, wall_prob=0.0, passby_prob=0.0, pass2_prob=1.0, scene_end_s=8.0)
CFG = f"out/tmp_pass2_{os.getpid()}.yaml"
yaml.safe_dump(c0, open(ts_train.ROOT / CFG, "w", encoding="utf-8"), allow_unicode=True)
ap = argparse.Namespace(name=f"diag_tmp16_{os.getpid()}", cfg=CFG, init=sys.argv[1], iters=0, envs=1024, seed=7,
                        save_every=100, save_minutes=30, lr=None, warmup=0, play=1)
r = ts_train.Runner(ap)
env = r.env
obs, infos = env.reset(); st = infos["stacked_obs"]
N, dev, dt, W = env.num_envs, env.device, env.dt, env.W
SKIP = 400
res = torch.zeros(7, dtype=torch.long)
n_scene = 0
seen_fire = torch.zeros(W, dtype=torch.bool, device=dev)
ang, spd, want, dist = [], [], [], []
falls = torch.zeros(3, device=dev)                         # 出し手・受け手・相手
steps = 0
role = torch.zeros(N, dtype=torch.long, device=dev)        # 0 相手・1 出し手・2 受け手（場面の始めに決める）
for t in range(3000):
    with torch.no_grad():
        act = r.model(obs, st)
    obs, rew, done, infos = env.step(act); st = infos["stacked_obs"]
    nw = (env.p2_on & (env.p2_t == 0)).nonzero().flatten()
    if len(nw) > 0:
        al = (nw.unsqueeze(-1) * env.R + torch.arange(env.R, device=dev)).flatten()
        role[al] = 0
        role[env.p2_P[nw]] = 1
        role[env.p2_Q[nw]] = 2
        seen_fire[nw] = False
    if t < SKIP:
        continue
    steps += 1
    n_scene += len(nw)
    rr = env.p2_res
    for k in range(1, 7):
        res[k] += int((rr == k).sum())
    P = env.p2_P
    f = env.ka_fire[P] & ~seen_fire & (role[P] == 1)
    fw = f.nonzero().flatten()
    if len(fw) > 0:
        seen_fire[fw] = True
        pa = P[fw]
        ang.append(torch.rad2deg(torch.acos(env.ka_cos[pa].clamp(-1, 1))))
        spd.append(env.ka_sp[pa]); want.append(env.ka_v[pa] - env.cfg["env"].get("soft_decel", 0.643) * 0.25)
        dist.append((env.base_t[env.p2_Q[fw]] - env.ball_t[pa]).norm(dim=-1))
    fl = infos["fall"] > 0
    for k in range(3):
        falls[k] += (fl & (role == (1 if k == 0 else 2 if k == 1 else 0))).float().sum()
ang = torch.cat(ang) if ang else torch.zeros(1, device=dev)
spd = torch.cat(spd) if spd else torch.zeros(1, device=dev)
want = torch.cat(want) if want else torch.zeros(1, device=dev)
tot = int(res[1:].sum())
kicked = int(res[1:6].sum())
minutes = steps * dt / 60
frac = [0.25, 0.25, 0.5]
lab = ["", "受け手が先に触れた（届いた）", "相手が先に触れた", "出し手がまた触れた", "蹴ってから 4 秒で誰も触れない", "蹴った後に倒れた・置き直し", "蹴る前に終わった（5 秒・倒れた・置き直し）"]
lines = [f"| 終わった場面・そのうち出し手が蹴った | {tot}・{kicked} |",
         f"| 蹴った場面のうち：届いた・相手が先・出し手がまた・誰も触れない・倒れた | " +
         "・".join(f"{int(res[k]) / max(kicked, 1):.2f}" for k in range(1, 6)) + f"（{int(res[1])}・{int(res[2])}・{int(res[3])}・{int(res[4])}・{int(res[5])} 回） |",
         f"| 終わった場面のうち、蹴る前に終わった | {int(res[6]) / max(tot, 1):.2f}（{int(res[6])} 回） |",
         f"| 出し手の蹴り（{len(ang)} 回）：0.25 秒後に受け手から 10° 以内・20° 以内・45° より外の割合 | {(ang < 10).float().mean():.2f}・{(ang < 20).float().mean():.2f}・{(ang > 45).float().mean():.2f} |",
         f"| 出し手の蹴り：0.25 秒後の速さの中央値・望む速さ（言われた強さ − 0.16）の中央値・望む速さより 0.5 m/s より速い割合 | {spd.median():.2f}・{want.median():.2f} m/s・{((spd - want) > 0.5).float().mean():.2f} |",
         f"| 倒れた（1 体・1 分あたり）：出し手・受け手・相手 | " + "・".join(f"{float(falls[k]) / (N * frac[k]) / minutes:.2f}" for k in range(3)) + " |"]
w = Path(sys.argv[1])
name = f"pass2_{w.parent.name}_{w.stem.split('_')[-1]}"
out = ts_train.ROOT / "out" / "eval" / name
out.mkdir(parents=True, exist_ok=True)
(out / "summary.md").write_text(f"# {name}\n\n重み：{sys.argv[1]}。2 対 2 のパスの場面だけ（kick_p4a.yaml の pass2：止まったボールの後ろに出し手、3〜8 m 前・相手のゴールの向き ±1 rad に受け手（行って待つ）、"
                                "相手 2 体はボールから 2.5〜6 m から取りに来る。出し手の狙いは受け手の足もと、強さは 1 m/s 残して着く強さ 2.5〜3.5 m/s）× 256 場面、同じ方策 4 体、"
                                "60 秒（初めの 8 秒は数えない）、8 秒ごとに置き直す。目の雑音あり\n\n"
                                "| 数えたもの | 値 |\n|---|---|\n" + "\n".join(lines) + "\n")
print("\n".join(lines))
__import__("shutil").rmtree(ts_train.ROOT / "out" / "train" / f"diag_tmp16_{os.getpid()}", ignore_errors=True)
(ts_train.ROOT / CFG).unlink(missing_ok=True)
