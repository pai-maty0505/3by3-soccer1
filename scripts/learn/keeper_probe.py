"""キーパーだけの試し（試合の作業の 40 本）を、学習の場で同じ形にして測る。試合と学習の場のどちらに違いがあるかを分けるため。
ボールをチームの座標で (0 か -3, 0 か -2)（ゴールの線から 7 m・4 m）に止めて置き、キーパーは位置取りの点に立ってボールの方を向く。
3 秒たったら 4・5 m/s でゴールの線の y = -1・-0.5・0・0.5・1 m へ撃つ（4 × 5 × 2 = 40 通りを 1024 体にくり返す）。位置取りの形（蹴る強さ 0、
点はボールの通り道と線の 0.5 m 前の線の交わる所）のまま止める（keeper_e.yaml の kpos_block・kpos_hold）。
    .venv/bin/python scripts/learn/keeper_probe.py out/train/k1d/model_100.pth
"""
import os
import sys, argparse, torch, yaml
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ts_train
import numpy as np
CFG = os.environ.get("PROBE_CFG", "configs/keeper_e.yaml")
c0 = yaml.safe_load(open(ts_train.ROOT / CFG, encoding="utf-8"))
e = c0["env"]
e.update(save_prob=1.0, keeper_pos_prob=1.0, keeper_ret_prob=0.0, kpos_far_prob=0.0, kpos_hold_prob=1.0, kpos_block=True,
         save_second_prob=0.0, wrong_side_prob=0.0, roll_prob=0.0, p1_goto_prob=0.0, keeper_pos_wait=[1000.0, 1000.0])
c0["randomization"]["bump_interval_s"] = 0.0
if os.environ.get("PROBE_EXACT"):                  # 調べるためだけ：ボールの雑音なし
    c0["noise"]["exact_ball"] = True
cfg_path = f"out/tmp_probe_{os.getpid()}.yaml"
yaml.safe_dump(c0, open(ts_train.ROOT / cfg_path, "w", encoding="utf-8"), allow_unicode=True)
ap = argparse.Namespace(name=f"diag_tmp9_{os.getpid()}", cfg=cfg_path, init=sys.argv[1], iters=0, envs=1024, seed=7,
                        save_every=100, save_minutes=30, lr=None, warmup=0, play=1)
r = ts_train.Runner(ap)
env = r.env
N, dev = env.num_envs, env.device
gx = env.goal_x
BX = torch.tensor([0.0, -3.0, 0.0, -3.0], device=dev)
BY = torch.tensor([0.0, 0.0, -2.0, -2.0], device=dev)
TY = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0], device=dev)
SP = torch.tensor([4.0, 5.0], device=dev)
ar = torch.arange(N, device=dev)
ib, it, isp = (ar // 10) % 4, (ar // 2) % 5, ar % 2
ball = torch.stack([BX[ib], BY[ib]], -1)
obs, infos = env.reset(); st = infos["stacked_obs"]
assert bool((env.goto_mode & env.keeper_mode).all()), "全員が位置取りから始まっていない"
ids = ar
s = env.team
w = env.wid
sx = torch.stack([s, torch.ones_like(s)], -1)
env.qpos[w, env.bq:env.bq + 2] = ball * sx
env.qvel[w, env.bv:env.bv + 6] = 0.0
env.last_ball_vel_w[w] = 0.0
pt = env._kpos_pt(ball)
env.qpos[w.unsqueeze(-1), env.tq_a.unsqueeze(-1) + torch.arange(2, device=dev)] = pt * sx
to = ball - pt
env._set_yaw(ids, torch.atan2(to[:, 1], to[:, 0]) + (s < 0).float() * np.pi)
env.goto_pt[:] = pt
WAIT = int(round(3.0 / env.dt))
fired = torch.zeros(N, dtype=torch.bool, device=dev)
res = torch.zeros(N, dtype=torch.long, device=dev)            # 0 まだ・1 止めた・2 入れられた・3 倒れた・置き直された
dpt = torch.zeros(N, device=dev)
dmin = torch.full((N,), 1e3, device=dev)
for t in range(WAIT + int(round(3.0 / env.dt))):
    if t == WAIT:
        live = (res == 0)
        dpt = (env.goto_pt - env.base_t).norm(dim=-1)
        b = env.ball_t.clone()
        v = torch.stack([-gx - b[:, 0], TY[it] - b[:, 1]], -1)
        v = v / v.norm(dim=-1, keepdim=True) * SP[isp].unsqueeze(-1)
        env.qpos[w, env.bq:env.bq + 2] = b * sx
        env.qvel[w, env.bv:env.bv + 6] = 0.0
        env.qvel[w, env.bv:env.bv + 2] = v * sx
        env.last_ball_vel_w[w] = v * sx
        env.save_mode[:] = True; env.save_start[:] = True; env.save_dmin[:] = 1e3
        env.kpos_fired[:] = True; env.kpos_new[:] = True; env.kpos_hold[:] = True; env.kpos_cnt[:] = 1e9
        fired = live
    with torch.no_grad():
        act = r.model(obs, st)
    obs, rew, done, infos = env.step(act); st = infos["stacked_obs"]
    if t == WAIT:
        v0 = env.ball_vel_t.norm(dim=-1).clone()
    if t < WAIT:
        res[(infos["fall"] > 0) | done.bool()] = 3
        continue
    dmin = torch.minimum(dmin, (env.ball_t - env.base_t).norm(dim=-1))
    open_ = fired & (res == 0)
    res[open_ & env.save_miss] = 2
    res[open_ & env.save_blk] = 1
    res[open_ & (res == 0) & ((infos["fall"] > 0) | done.bool())] = 3
f = fired & (res != 3)
n = int(f.sum())
u = f & (res == 0)
if os.environ.get("PROBE_DEBUG") and u.any():
    print("決まらない：save_mode", env.save_mode[u].float().mean().item(), "ボールの x の中央値", env.ball_t[u, 0].median().item(),
          "ボールの速さの中央値", env.ball_vel_t[u].norm(dim=-1).median().item(), "胴から 1 m 以内に来た", (dmin[u] < 1.0).float().mean().item(),
          "ボールの y の中央値（絶対値）", env.ball_t[u, 1].abs().median().item())
    print("決まらない数（ボールの所ごと）", [int((u & (ib == k)).sum()) for k in range(4)], "（速さごと）", [int((u & (isp == k)).sum()) for k in range(2)],
          "（y ごと）", [int((u & (it == k)).sum()) for k in range(5)], "撃った直後のボールの速さ", v0[u].median().item(), v0[f & (res == 1)].median().item())
lines = [f"| 撃った（倒れずに撃つまで待てた） | {n}/{N} |",
         f"| 止めた・入れられた・3 秒で決まらない・撃った後に倒れた | {int((f & (res == 1)).sum())}・{int((f & (res == 2)).sum())}・{int((f & (res == 0)).sum())}・{int((fired & (res == 3)).sum())} |",
         f"| 撃った時の点までの距離の中央値 | {dpt[f].median():.2f} m |",
         "| ボールの所ごとの入れられた割合（線から 7 m 真ん中・4 m 真ん中・7 m 横 2 m・4 m 横 2 m） | " + "・".join(f"{((res == 2) & f & (ib == k)).sum() / max(int((f & (ib == k)).sum()), 1):.2f}" for k in range(4)) + " |",
         "| 狙った y ごとの入れられた割合（-1・-0.5・0・0.5・1 m） | " + "・".join(f"{((res == 2) & f & (it == k)).sum() / max(int((f & (it == k)).sum()), 1):.2f}" for k in range(5)) + " |",
         "| 速さごとの入れられた割合（4・5 m/s） | " + "・".join(f"{((res == 2) & f & (isp == k)).sum() / max(int((f & (isp == k)).sum()), 1):.2f}" for k in range(2)) + " |"]
wpath = Path(sys.argv[1])
name = f"kprobe_{wpath.parent.name}_{wpath.stem.split('_')[-1]}" + ("_exact" if os.environ.get("PROBE_EXACT") else "")
out = ts_train.ROOT / "out" / "eval" / name
out.mkdir(parents=True, exist_ok=True)
(out / "summary.md").write_text(f"# {name}\n\n重み：{sys.argv[1]}。キーパーだけの試し（試合の作業の 40 本と同じ形）を学習の場で：ボールを止めて置き、位置取りの点で 3 秒立ってから、"
                                f"4・5 m/s でゴールの線の y = -1〜1 m へ撃つ。位置取りの形のまま止める（{CFG}）。1024 体（40 通りのくり返し）\n\n"
                                "| 数えたもの | 値 |\n|---|---|\n" + "\n".join(lines) + "\n")
print("\n".join(lines))
__import__("shutil").rmtree(ts_train.ROOT / "out" / "train" / f"diag_tmp9_{os.getpid()}", ignore_errors=True); (ts_train.ROOT / cfg_path).unlink(missing_ok=True)
