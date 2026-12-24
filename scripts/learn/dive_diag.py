"""k2：セーブだけの場面（keeper_g.yaml：位置取りの点に止まって立ち、線に着く 0.7〜1.1 秒前からのシュートを、倒れてもよいので止める）で、
止めた・入れられた割合を数える（1024 体、30 秒。場面は 1.8 秒以内に終わって置き直される）。
    .venv/bin/python scripts/learn/dive_diag.py out/train/k2/model_300.pth
"""
import os
import sys, argparse, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ts_train
CFG = os.environ.get("DIVE_CFG", "configs/keeper_g.yaml")     # k2b：DIVE_CFG=configs/keeper_h.yaml で、止めた後も 2.5 秒続ける形（名前の後ろに _kh）
import yaml
AFTER = bool(yaml.safe_load(open(ts_train.ROOT / CFG, encoding="utf-8"))["env"].get("dive_after", False))
ap = argparse.Namespace(name=f"diag_tmp12_{os.getpid()}", cfg=CFG, init=sys.argv[1], iters=0, envs=1024, seed=7,
                        save_every=100, save_minutes=30, lr=None, warmup=0, play=1)
r = ts_train.Runner(ap)
env = r.env
obs, infos = env.reset(); st = infos["stacked_obs"]
N = env.num_envs
n = blk = miss = fell = after = 0
clr = []
n2 = blk2 = miss2 = 0
sec_prev = torch.zeros(N, dtype=torch.bool, device=env.device)
hit_prev = torch.zeros(N, dtype=torch.bool, device=env.device)
wide_n = wide_blk = 0
start_y = torch.zeros(N, device=env.device)
for t in range(1500):
    with torch.no_grad():
        act = r.model(obs, st)
    obs, rew, done, infos = env.step(act); st = infos["stacked_obs"]
    if t < 50:
        continue
    new = env.dive_mode & (env.dive_t == 0)                  # 置き直したばかり（次の歩から数える）
    v = env.ball_vel_t
    tl = (-env.goal_x - env.ball_t[:, 0]) / v[:, 0].clamp(max=-1e-3)
    start_y = torch.where(new, (env.ball_t[:, 1] + v[:, 1] * tl).abs(), start_y)   # 線を通る横の位置（ゴールの真ん中から）
    n += int(new.sum())
    b, m = env.dive_blk, env.dive_miss
    blk += int(b.sum()); miss += int(m.sum())
    fell += int((env.dive_down if AFTER else ((infos["fall"] > 0) & env.dive_mode)).sum())
    # 入れられた歩は、同じ歩の終わりに場面が置き直される（dive_hit・sec_shot が消える）ので、1 歩前の値で分ける
    after += int((m & hit_prev & ~sec_prev).sum())
    s2 = env.sec_shot & env.dive_mode
    n2 += int((s2 & ~sec_prev).sum()); blk2 += int((b & s2).sum()); miss2 += int((m & sec_prev).sum())
    sec_prev, hit_prev = s2.clone(), (env.dive_hit & env.dive_mode).clone()
    c = env.dive_clr > 0
    if AFTER and (env.dive_clr > 0).any():
        clr.append(env.dive_clr[c])
    wd = start_y > 0.6
    wide_n += int((new & wd).sum()); wide_blk += int((b & wd & ~s2).sum())
blk1, miss1 = blk - blk2, miss - miss2                       # 1 発目だけ（2 発目のない形では blk・miss と同じ）
lines = [f"| セーブの場面（1 発目）：始まった・止めた・入れられた（止めた・入れられたの割合） | {n}・{blk1}・{miss1}（{blk1 / max(n, 1):.2f}・{miss1 / max(n, 1):.2f}） |",
         f"| そのうちゴールの真ん中から 0.6 m より端へのシュート：始まった・止めた（割合） | {wide_n}・{wide_blk}（{wide_blk / max(wide_n, 1):.2f}） |",
         f"| セーブの場面で倒れた歩（倒れた姿勢の歩の数、1 場面あたり） | {fell / max(n, 1):.1f} |"]
if AFTER:
    cl = torch.cat(clr) if clr else torch.zeros(1, device=env.device)
    lines += [f"| 止めた後に、2 発目なしでゴールへ転がり込んだ（止めた場面のうちの割合） | {after}（{after / max(blk, 1):.2f}） |",
              f"| 止めた後の 2 発目：撃った・止めた・入れられた（割合） | {n2}・{blk2}・{miss2}（{blk2 / max(n2, 1):.2f}・{miss2 / max(n2, 1):.2f}） |",
              f"| 止めた場面の終わり（2.5 秒）に、ボールがゴールの真ん中から 2.5 m より遠かった割合（止めて入れられなかった場面のうち） | {(cl > 0.5).float().mean():.2f}（{len(cl)}） |"]
w = Path(sys.argv[1])
name = f"dive_{w.parent.name}_{w.stem.split('_')[-1]}" + ("_kh" if AFTER else "")
out = ts_train.ROOT / "out" / "eval" / name
out.mkdir(parents=True, exist_ok=True)
(out / "summary.md").write_text(f"# {name}\n\n重み：{sys.argv[1]}。1 体 × 1024、30 秒（初めの 1 秒は数えない）。セーブだけの場面（{CFG}）：位置取りの点に止まって立ち、"
                                "線に着く 0.7〜1.1 秒前（撃った所より遠ければ撃った所）のシュート（3〜7 m から撃った向き、4〜5 m/s、7 割はゴールの端 ±0.6〜1.2 m）を、倒れてもよいので止める。"
                                "止めた＝ゴールへ向かわなくなり、転がり込まず、胴の 1 m 以内に来た" + ("。止めた後も 2.5 秒まで続け、後からゴールへ入れば入れられた。倒れた歩は胴の高さで数える" if AFTER else "") + "\n\n"
                                "| 数えたもの | 値 |\n|---|---|\n" + "\n".join(lines) + "\n")
print("\n".join(lines))
__import__("shutil").rmtree(ts_train.ROOT / "out" / "train" / f"diag_tmp12_{os.getpid()}", ignore_errors=True)
