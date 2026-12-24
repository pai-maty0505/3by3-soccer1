"""p2：1 対 1（青 1・赤 1、同じ方策）で、相手に当たらずにボールを取れているかを数える（1024 体 = 512 場面、30 秒、初めの 6 秒は数えない）。
場面は学習と同じ（kick_p2.yaml：6 割はボールをはさんで 1〜4 m から、12 秒ごとに置き直す）。p1 の重み（観測 59）は、相手の入力を 0 の重みで足して測れる（相手が見えない時の比べる元）。
    .venv/bin/python scripts/learn/duel_diag.py out/train/p2/model_300.pth
"""
import os
import sys, argparse, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ts_train
CFG = os.environ.get("DUEL_CFG", "configs/kick_p2.yaml")
AWAY = bool(os.environ.get("DUEL_AWAY"))         # p2b：DUEL_AWAY=1 で、全部の場面で相手をボールから 6〜10 m に置く（相手が遠い間の、1 体の歩き・倒れ）。名前の後ろに _away
if AWAY:
    import yaml
    c0 = yaml.safe_load(open(ts_train.ROOT / CFG, encoding="utf-8"))
    c0["env"]["duel_prob"], c0["env"]["away_prob"] = 0.0, 1.0
    c0["env"].setdefault("away_dist", [6.0, 10.0])
    CFG = f"out/tmp_duel_{os.getpid()}.yaml"
    yaml.safe_dump(c0, open(ts_train.ROOT / CFG, "w", encoding="utf-8"), allow_unicode=True)
ap = argparse.Namespace(name=f"diag_tmp8_{os.getpid()}", cfg=CFG, init=sys.argv[1], iters=0, envs=1024, seed=7,
                        save_every=100, save_minutes=30, lr=None, warmup=0, play=1)
r = ts_train.Runner(ap)
env = r.env
env.cfg["env"]["touch_track"] = True
BUMP = bool(os.environ.get("DUEL_BUMP"))   # p3d：DUEL_BUMP=1 で、1 体ずつ平均 4 秒に 1 回、横から 50〜150 N を 0.1〜0.2 秒押す（ぶつかられた代わり）。名前の後ろに _bump
if BUMP:
    env.cfg["randomization"].update(bump_interval_s=4.0, bump_force=[50.0, 150.0], bump_dur=[0.1, 0.2])      # p3a：動いているボールに触れて 0.25 秒後の向きも数える（ほうびがなくても）
obs, infos = env.reset(); st = infos["stacked_obs"]
N, dev = env.num_envs, env.device
opp = env.others_a[:, env.n_mates:]
steps = bump = near = fall_near = fall_alone = kicks = duel = duel_clean = goals = 0
d_prev = torch.full((N,), 1e3, device=dev)
kc, again, contest = [], 0, 0
n_in = n_stop = 0                          # p3b：自分の方へ 1.5 m/s より速く来たボールに触れた・0.25 秒後に 1 m/s より遅く止めた
tc = []                                    # p3a：動いているボール（1 m/s より速い）に触れて 0.25 秒後の、狙いとの cos（1 m/s より遅くなったら 2）              # 蹴って 0.25 秒後（1 m/s より速い）の狙いとの cos・続けて蹴った・ボールを取り合っていた歩
for t in range(1500):
    with torch.no_grad():
        act = r.model(obs, st)
    obs, rew, done, infos = env.step(act); st = infos["stacked_obs"]
    d = (env.base_pos[opp, :2] - env.base_pos[:, None, :2]).norm(dim=-1).min(-1).values
    dp, d_prev = d_prev, d       # 倒れた体は step の中で置き直されるので、倒れる前の 1 歩の距離で分ける
    if t < 300:
        continue
    steps += 1
    od = (env.base_pos[opp, :2] - env.ball_pos[:, None, :2]).norm(dim=-1).min(-1).values
    bump += int(env.bump.sum())
    near += int((d < 0.5).sum())
    fell = infos["fall"] > 0
    fall_near += int((fell & (dp < 0.6)).sum()); fall_alone += int((fell & (dp >= 0.6)).sum())
    k = env.ka_start
    kicks += int(k.sum())
    dk = k & (od < 1.5)
    duel += int(dk.sum()); duel_clean += int((dk & (env.bump_age > 0.5 / env.dt)).sum())
    goals += int(infos["success"].sum())
    f = env.ka_fire & (env.ka_sp > 1.0)
    if f.any():
        kc.append(env.ka_cos[f])
    fi = env.tt_fire & env.tt_in & (env.tt_vin > 1.5)
    n_in += int(fi.sum()); n_stop += int((fi & (env.tt_sp < 1.0)).sum())
    f = env.tt_fire
    if f.any():
        tc.append(torch.where(env.tt_sp[f] < 1.0, 2.0, env.tt_cos[f]))
    again += int(env.ka_again.sum())          # 前の自分の蹴りから 4 秒以内に、狙いから 45° 以内へ 1.5 m/s より速く蹴った
    me = (env.ball_pos[:, :2] - env.base_pos[:, :2]).norm(dim=-1)
    contest += int(((me < 0.5) & (od < 1.5) & (env.ball_vel.norm(dim=-1) < 1.0)).sum())
minutes = steps * env.dt / 60
pm = lambda x: x / N / minutes
lines = [f"| ほかのロボットに触れていた時間の割合・相手の胴が 0.5 m より近かった時間の割合 | {bump / N / steps:.3f}・{near / N / steps:.3f} |",
         f"| 倒れた（1 体・1 分あたり）：相手の 0.6 m 以内で・離れて | {pm(fall_near):.2f}・{pm(fall_alone):.2f} |",
         f"| 蹴り始め（1 体・1 分あたり）・そのうち相手がボールの 1.5 m 以内にいた・さらに 0.5 秒触れていなかった | {pm(kicks):.2f}・{pm(duel):.2f}・{pm(duel_clean):.2f} |",
         f"| ゴール（1 体・1 分あたり。1 対 1 なので、入れられたも同じ数） | {pm(goals):.2f} |"]
kc = torch.cat(kc) if kc else torch.zeros(1, device=dev)
ang = torch.rad2deg(torch.acos(kc.clamp(-1, 1)))
lines += [f"| 蹴って 0.25 秒後（1 m/s より速い、{len(kc)} 回）のボールの向き：狙いから 20° 以内・45° 以内・60° より外・90° より外の割合 | {(ang < 20).float().mean():.2f}・{(ang < 45).float().mean():.2f}・{(ang > 60).float().mean():.2f}・{(ang > 90).float().mean():.2f} |",
          f"| 前の自分の蹴りから 4 秒以内に、狙いから 45° 以内へ 1.5 m/s より速く蹴り直した（1 体・1 分あたり） | {pm(again):.2f} |",
          f"| 自分がボールの 0.5 m 以内・相手がボールの 1.5 m 以内で、ボールが 1 m/s より遅かった時間の割合 | {contest / N / steps:.3f} |"]
tc = torch.cat(tc) if tc else torch.zeros(1, device=dev)
mv = tc < 1.5
ta = torch.rad2deg(torch.acos(tc[mv].clamp(-1, 1)))
lines += [f"| 動いている（1 m/s より速い）ボールに触れて 0.25 秒後（{len(tc)} 回、1 体・1 分あたり {pm(len(tc)):.2f}）：1 m/s より遅く止めた・狙いから 45° 以内・60° より外へ 1 m/s より速い割合 | "
          f"{(~mv).float().mean():.2f}・{(ta < 45).sum() / len(tc):.2f}・{(ta > 60).sum() / len(tc):.2f} |",
          f"| 自分の方へ 1.5 m/s より速く来たボールに触れた（1 体・1 分あたり）・そのうち 0.25 秒後に 1 m/s より遅く止めた割合 | {pm(n_in):.2f}・{n_stop / max(n_in, 1):.2f} |"]
w = Path(sys.argv[1])
name = f"duel_{w.parent.name}_{w.stem.split('_')[-1]}" + ("_away" if AWAY else "") + ("_bump" if BUMP else "") + os.environ.get("DUEL_TAG", "")   # DUEL_TAG：名前の後ろに足す（線を直した後の測り直し _fixed など）
out = ts_train.ROOT / "out" / "eval" / name
out.mkdir(parents=True, exist_ok=True)
(out / "summary.md").write_text(f"# {name}\n\n重み：{sys.argv[1]}。1 対 1 × 512 場面（同じ方策）、30 秒（初めの 6 秒は数えない）。場面は {CFG} と同じ"
                                + ("（全部、相手をボールから 6〜10 m に置く。12 秒ごとに置き直す）。" if AWAY else "（6 割はボールをはさんで 1〜4 m から、12 秒ごとに置き直す）。") + "シュート 4〜5 m/s。目の雑音あり" + ("。1 体ずつ平均 4 秒に 1 回、横から 50〜150 N を 0.1〜0.2 秒押す" if BUMP else "") + "\n\n"
                                "| 数えたもの | 値 |\n|---|---|\n" + "\n".join(lines) + "\n")
print("\n".join(lines))
__import__("shutil").rmtree(ts_train.ROOT / "out" / "train" / f"diag_tmp8_{os.getpid()}", ignore_errors=True)
if AWAY:
    (ts_train.ROOT / CFG).unlink(missing_ok=True)
