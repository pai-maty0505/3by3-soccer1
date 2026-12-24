"""p2w：板のそばのボール（wall）・すぐ近くを通るボール（pass）の場面だけにして、1 対 1（同じ方策）で数える（1024 体 = 512 場面、30 秒、初めの場面が終わるまでは数えない）。
場面は kick_p2w.yaml と同じ置き方（板のそば：3 割は隅、相手の 5 割はボールから 2〜5 m。通る：0.3〜1.2 m・2〜4 m/s、相手は遠く）。行って待つはなし。
    .venv/bin/python scripts/learn/wallpass_diag.py out/train/p2w/model_300.pth wall
    .venv/bin/python scripts/learn/wallpass_diag.py out/train/p2g/model_300.pth pass
"""
import os
import sys, argparse, torch, yaml
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ts_train
KIND = sys.argv[2]
assert KIND in ("wall", "pass", "inc")      # p3e：inc は前の遠くから自分の方へ来るボールの場面だけ
c0 = yaml.safe_load(open(ts_train.ROOT / "configs/kick_p2w.yaml", encoding="utf-8"))
e = c0["env"]
e.update(wall_prob=1.0 if KIND == "wall" else 0.0, passby_prob=0.0 if KIND == "wall" else 1.0, goto_prob=0.0, duel_prob=0.0, away_prob=0.0,
         scene_end_s=6.0 if KIND == "wall" else 3.5 if KIND == "pass" else 5.0)
if KIND == "inc":
    e.update(passby_in_prob=1.0, passby_in_ang=1.05, passby_in_dist=[0.0, 1.5], passby_in_speed=[1.5, 4.0], passby_in_t0=[1.0, 2.5], passby_end_s=4.0)
CFG = f"out/tmp_wallpass_{os.getpid()}.yaml"
yaml.safe_dump(c0, open(ts_train.ROOT / CFG, "w", encoding="utf-8"), allow_unicode=True)
ap = argparse.Namespace(name=f"diag_tmp13_{os.getpid()}", cfg=CFG, init=sys.argv[1], iters=0, envs=1024, seed=7,
                        save_every=100, save_minutes=30, lr=None, warmup=0, play=1)
r = ts_train.Runner(ap)
env = r.env
env.cfg["env"]["touch_track"] = True      # p3a：動いているボールに触れて 0.25 秒後の向きも数える（ほうびがなくても）
obs, infos = env.reset(); st = infos["stacked_obs"]
N, dt = env.num_envs, env.dt
SKIP = 320 if KIND == "wall" else 200 if KIND == "pass" else 260                  # 始めの場面（env.reset で置いた場面は始まりを数えられない）が終わるまで数えない
steps = n = ev = miss = falls = fall_wall = band = 0
t_ev = []
n_in = n_stop = 0                          # p3b：自分の方へ 1.5 m/s より速く来たボールに触れた・0.25 秒後に 1 m/s より遅く止めた
tc = []                                    # p3a：動いているボールに触れて 0.25 秒後の、狙いとの cos（1 m/s より遅くなったら 2）
for t in range(1500):
    bd_prev = env._board_d(env.base_pos[:, :2])          # 倒れた体は step の中で置き直されるので、倒れる前の所で分ける
    with torch.no_grad():
        act = r.model(obs, st)
    obs, rew, done, infos = env.step(act); st = infos["stacked_obs"]
    if t < SKIP:
        continue
    steps += 1
    fi = env.tt_fire & env.tt_in & (env.tt_vin > 1.5)
    n_in += int(fi.sum()); n_stop += int((fi & (env.tt_sp < 1.0)).sum())
    if env.tt_fire.any():
        tc.append(torch.where(env.tt_sp[env.tt_fire] < 1.0, 2.0, env.tt_cos[env.tt_fire]))
    fell = infos["fall"] > 0
    falls += int(fell.sum())
    if KIND == "wall":
        new = env.wall_on & (env.world_length_buf == 0)
        n += int(new.sum())
        k = env.wall_ev
        ev += int(k.sum())
        if k.any():
            t_ev.append(env.world_length_buf[env.wid[k]].float() * dt)   # 置き直す前の歩数（同じ歩で場面が終われば 0 になる）
        bd = env._board_d(env.base_pos[:, :2])
        band += int((bd < 0.4).sum())
        fall_wall += int((fell & (bd_prev < 0.7)).sum())
    else:
        new = env.pby_on & (env.pby_t == 0)
        n += int(new.sum())
        ev += int(env.pby_ev.sum()); miss += int(env.pby_miss.sum())
minutes = steps * dt / 60
if KIND == "wall":
    te = torch.cat(t_ev) if t_ev else torch.zeros(1, device=env.device)
    lines = [f"| 板のそばの場面：始まった・ボールを板から 1 m より中へ出した（割合） | {n}・{ev}（{ev / max(n, 1):.2f}） |",
             f"| 出すまでの時間の中央値（場面の始めから） | {te.median():.1f} 秒 |",
             f"| 胴が板から 0.4 m より近かった時間の割合 | {band / N / steps:.3f} |",
             f"| 倒れた（1 体・1 分あたり）・そのうち板から 0.7 m より近くで | {falls / N / minutes:.2f}・{fall_wall / N / minutes:.2f} |"]
else:
    lines = [f"| {'すぐ近くを通る' if KIND == 'pass' else '前の遠くから来る'}場面：始まった・足が触れた・触れずに 2 m より遠くへ（割合） | {n}・{ev}・{miss}（{ev / max(n, 1):.2f}・{miss / max(n, 1):.2f}） |",
             f"| 倒れた（1 体・1 分あたり） | {falls / N / minutes:.2f} |"]
    tc = torch.cat(tc) if tc else torch.zeros(1, device=env.device)
    mv = tc < 1.5
    ta = torch.rad2deg(torch.acos(tc[mv].clamp(-1, 1)))
    lines += [f"| 動いているボールに触れて 0.25 秒後（{len(tc)} 回）：1 m/s より遅く止めた・狙いから 45° 以内・60° より外へ 1 m/s より速い割合 | "
              f"{(~mv).float().mean():.2f}・{(ta < 45).sum() / len(tc):.2f}・{(ta > 60).sum() / len(tc):.2f} |",
              f"| 自分の方へ 1.5 m/s より速く来たボールに触れた・そのうち 0.25 秒後に 1 m/s より遅く止めた（割合） | {n_in}・{n_stop}（{n_stop / max(n_in, 1):.2f}） |"]
w = Path(sys.argv[1])
name = f"{KIND}_{w.parent.name}_{w.stem.split('_')[-1]}"
out = ts_train.ROOT / "out" / "eval" / name
out.mkdir(parents=True, exist_ok=True)
desc = ("板のそばの場面だけ（ボールを板から 0.15〜0.5 m に止めて置く。3 割は隅。1 体はボールから 1〜3 m、相手の 5 割は 2〜5 m・ほかは遠く。6 秒ごとに置き直す）"
        if KIND == "wall" else "すぐ近くを通る場面だけ（1 体の前・横を、2〜4 m/s のボールがいちばん近い所で 0.3〜1.2 m を通る。相手は遠く。3.5 秒ごとに置き直す）"
        if KIND == "pass" else "前の遠くから来る場面だけ（1 体の向きから ±60° の方、2〜10 m 先から、胴の横 0〜1.5 m を 1〜2.5 秒後に 1.5〜4 m/s で通る。相手は出どころの後ろ。5 秒ごとに置き直す。触れずに 2 m より遠くへ行けば見送り）")
(out / "summary.md").write_text(f"# {name}\n\n重み：{sys.argv[1]}。1 対 1 × 512 場面（同じ方策）、30 秒（初めの場面が終わるまで、wall 6.4 秒・pass 4 秒は数えない）。{desc}。"
                                "狙う所は 5 割が中の点へパスの強さ、ほかは相手のゴールへシュート。目の雑音あり\n\n"
                                "| 数えたもの | 値 |\n|---|---|\n" + "\n".join(lines) + "\n")
print("\n".join(lines))
__import__("shutil").rmtree(ts_train.ROOT / "out" / "train" / f"diag_tmp13_{os.getpid()}", ignore_errors=True)
(ts_train.ROOT / CFG).unlink(missing_ok=True)
