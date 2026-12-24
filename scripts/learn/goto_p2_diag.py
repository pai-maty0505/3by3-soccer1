"""p2g：1 対 1（青 1・赤 1、同じ方策）で、2 体とも「点へ歩いて止まり、ボールの方を向いて立つ」をしている時に、ほかのロボットをよけて
点に着けているかを数える（1024 体 = 512 場面、40 秒、初めの 4 秒は数えない）。点は今いる所から 1〜4 m（前・横・後ろ）。GOTO_BLOCK（1.0）の
割合で、片方の点までの線の上にもう片方を置く（半分はその場で止まって立つ）。12 秒ごとに置き直す。点で止まったら、置き直すまで止まったまま。
    .venv/bin/python scripts/learn/goto_p2_diag.py out/train/p2g/model_300.pth
GOTO_BACK=1：点を、置き直した時の胴の真後ろ 1〜2 m にする（相手は道をふさがない）。後ろ歩きで下がれるか・弧を描いて回り込むかを、
胴の向きの変わり方と、まっすぐの線からのずれで数える。名前の後ろに _back
GOTO_FAR=1：点を、置き直した時の胴から 2〜4 m にする（半分はボールと反対の向き ±60°、ほかは向きを問わない）。ボールは動かさない。
点とボールの距離（置き直した時）ごとに、5 秒で着いた割合を数える（試合の受ける所は、ボールから 3〜8 m がふつう。試合の作業 12/20）。名前の後ろに _far
"""
import os
import sys, math, argparse, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ts_train, yaml, scene
CFG = os.environ.get("GOTO_CFG", "configs/kick_p2g.yaml")
BACK = bool(os.environ.get("GOTO_BACK"))
FAR = bool(os.environ.get("GOTO_FAR"))
BLOCK = 0.0 if BACK or FAR else float(os.environ.get("GOTO_BLOCK", "1.0"))
c0 = yaml.safe_load(open(ts_train.ROOT / CFG, encoding="utf-8"))
e = c0["env"]
e.update(duel_prob=0.0, away_prob=0.0, wrong_side_prob=0.0, roll_prob=0.0, goto_prob=1.0, goto_near_prob=1.0, goto_near_dist=[1.0, 4.0],
         goto_block_prob=BLOCK, goto_block_dist=[0.5, 1.5], goto_close_prob=0.0, goto_hold=1000.0)
c0["randomization"]["bump_interval_s"] = 0.0
cfg_path = f"out/tmp_goto_p2_{os.getpid()}.yaml"
yaml.safe_dump(c0, open(ts_train.ROOT / cfg_path, "w", encoding="utf-8"), allow_unicode=True)
ap = argparse.Namespace(name=f"diag_tmp13_{os.getpid()}", cfg=cfg_path, init=sys.argv[1], iters=0, envs=1024, seed=7,
                        save_every=100, save_minutes=30, lr=None, warmup=0, play=1)
r = ts_train.Runner(ap)
env = r.env
obs, infos = env.reset(); st = infos["stacked_obs"]
N, dev = env.num_envs, env.device
H = int(round(5.0 / env.dt))
leg_t = torch.full((N,), -1, device=dev, dtype=torch.long)
prev_pt = env.goto_pt.clone(); prev_mode = torch.zeros_like(env.goto_mode)
d5 = []
steps = goto_steps = bump = near = fall_near = fall_alone = 0
look = []
yaw0, p0, turn, dev_max, t_in = (torch.zeros(N, device=dev) for _ in range(5))
p0 = torch.zeros(N, 2, device=dev); ok = torch.zeros(N, dtype=torch.bool, device=dev)
bd0 = torch.zeros(N, device=dev)                           # GOTO_FAR：置き直した時の点とボールの距離
fr = []                                                    # GOTO_FAR：5 秒たった回ごとに（点とボールの距離・5 秒後の点までの距離・0.5 m に着いた秒）
bk = []                                                    # GOTO_BACK：5 秒たった回ごとに（向きの変わりの最大・線からのずれの最大・0.5 m に着いた秒、着かなければ -1）
wrap = lambda a: torch.atan2(torch.sin(a), torch.cos(a))
d_prev = torch.full((N,), 1e3, device=dev)
for t in range(2000):
    with torch.no_grad():
        act = r.model(obs, st)
    obs, rew, done, infos = env.step(act); st = infos["stacked_obs"]
    new = env.goto_mode & (~prev_mode | (env.goto_pt - prev_pt).norm(dim=-1).gt(1e-4))
    leg_t[new] = 0
    if BACK and new.any():
        hd = torch.stack([torch.cos(env.base_yaw), torch.sin(env.base_yaw)], -1) * env.team.unsqueeze(-1)   # 胴の前（チームの座標）
        pt = env.base_t - torch.empty(N, 1, device=dev).uniform_(1.0, 2.0) * hd
        lim = torch.tensor([scene.FIELD_X - 0.5, scene.FIELD_Y - 0.5], device=dev)
        pc = torch.maximum(torch.minimum(pt, lim), -lim)
        env.goto_pt[new] = pc[new]
        ok[new] = ((pc - pt).norm(dim=-1) < 0.05)[new] & (t >= 200)   # 板で切った点・数え始める前に始まった回は数えない
        yaw0[new], p0[new], turn[new], dev_max[new], t_in[new] = env.base_yaw[new], env.base_t[new], 0.0, 0.0, -1.0
    if FAR and new.any():
        bt = env.ball_pos[:, :2] * env.team.unsqueeze(-1)                       # ボール（チームの座標）
        aw = env.base_t - bt
        a_aw = torch.atan2(aw[:, 1], aw[:, 0]) + torch.empty(N, device=dev).uniform_(-math.pi / 3, math.pi / 3)
        a_any = torch.rand(N, device=dev) * (2 * math.pi)
        a = torch.where(torch.rand(N, device=dev) < 0.5, a_aw, a_any)
        pt = env.base_t + torch.empty(N, 1, device=dev).uniform_(2.0, 4.0) * torch.stack([torch.cos(a), torch.sin(a)], -1)
        lim = torch.tensor([scene.FIELD_X - 0.5, scene.FIELD_Y - 0.5], device=dev)
        pc = torch.maximum(torch.minimum(pt, lim), -lim)
        env.goto_pt[new] = pc[new]
        ok[new] = ((pc - pt).norm(dim=-1) < 0.05)[new] & (t >= 200)
        bd0[new] = (pc - bt).norm(dim=-1)[new]
        t_in[new] = -1.0
    prev_pt, prev_mode = env.goto_pt.clone(), env.goto_mode.clone()
    fell = infos["fall"] > 0
    leg_t[fell | ~env.goto_mode] = -1
    od = (env.base_pos[env.others_a, :2] - env.base_pos[:, None, :2]).norm(dim=-1).min(-1).values
    dp, d_prev = d_prev, od
    if t >= 200:
        g = env.goto_mode
        steps += 1; goto_steps += int(g.sum())
        bump += int((env.bump & g).sum()); near += int(((od < 0.5) & g).sum())
        fall_near += int((fell & prev_mode & (dp < 0.6)).sum()); fall_alone += int((fell & prev_mode & (dp >= 0.6)).sum())
        d = (env.goto_pt - env.base_t).norm(dim=-1)
        at = g & (d < 0.5)
        to = env.ball_pos[:, :2] - env.base_pos[:, :2]
        look.append(torch.cos(torch.atan2(to[:, 1], to[:, 0]) - env.base_yaw)[at])
        if FAR:
            on = (leg_t >= 0) & (leg_t < H)
            t_in = torch.where(on & (t_in < 0) & (d < 0.5), leg_t.float() * env.dt, t_in)
        if BACK:
            on = (leg_t >= 0) & (leg_t < H)
            turn = torch.where(on, torch.maximum(turn, wrap(env.base_yaw - yaw0).abs()), turn)
            u = env.goto_pt - p0; L = u.norm(dim=-1).clamp(min=1e-3); q = env.base_t - p0
            lat = (u[:, 0] * q[:, 1] - u[:, 1] * q[:, 0]).abs() / L
            dev_max = torch.where(on & (t_in < 0), torch.maximum(dev_max, lat), dev_max)
            t_in = torch.where(on & (t_in < 0) & (d < 0.5), leg_t.float() * env.dt, t_in)
        hit = leg_t == H
        if BACK and (hit & ok).any():
            h = hit & ok
            bk.append(torch.stack([turn[h], dev_max[h], t_in[h]], -1))
        if FAR and (hit & ok).any():
            h = hit & ok
            fr.append(torch.stack([bd0[h], d[h], t_in[h]], -1))
        if hit.any():
            d5.append(d[hit])
    leg_t[leg_t >= 0] += 1
d5, look = torch.cat(d5), torch.cat(look)
minutes = goto_steps * env.dt / 60
lines = [f"| 数えた点（倒れずに 5 秒たった回数） | {len(d5)} |",
         f"| 5 秒後に点から 0.3 m 以内・0.5 m 以内・1 m より遠い割合 | {(d5 < 0.3).float().mean():.3f}・{(d5 < 0.5).float().mean():.3f}・{(d5 > 1.0).float().mean():.3f} |",
         f"| 5 秒後の点までの距離の中央値 | {d5.median():.2f} m |",
         f"| 行って待つの間、ほかのロボットに触れていた時間の割合・胴が 0.5 m より近かった時間の割合 | {bump / max(goto_steps, 1):.3f}・{near / max(goto_steps, 1):.3f} |",
         f"| 行って待つの間に倒れた（1 体・1 分あたり）：ほかのロボットの 0.6 m 以内で・離れて | {fall_near / max(minutes, 1e-6):.2f}・{fall_alone / max(minutes, 1e-6):.2f} |",
         f"| 点の 0.5 m 以内で、胴がボールの方を向いている（ずれ 30° 以内）割合 | {(look > math.cos(math.pi / 6)).float().mean():.3f} |"]
if BACK:
    b = torch.cat(bk) if bk else torch.zeros(1, 3, device=dev)
    arr = b[:, 2] >= 0
    lines += [f"| 真後ろの点（板で切らなかった回）：胴の向きが 5 秒の間に一度も 45° より変わらなかった・90° より変わった割合 | {(b[:, 0] < math.pi / 4).float().mean():.3f}・{(b[:, 0] > math.pi / 2).float().mean():.3f} |",
              f"| 着くまでの、まっすぐの線からのずれの最大（中央値）・0.5 m より外れた割合 | {b[:, 1].median():.2f} m・{(b[:, 1] > 0.5).float().mean():.3f} |",
              f"| 0.5 m 以内に着いた割合・着くまでの秒（中央値） | {arr.float().mean():.3f}・{(b[arr, 2].median() if arr.any() else float('nan')):.1f} 秒 |"]
if FAR:
    f = torch.cat(fr) if fr else torch.zeros(1, 3, device=dev)
    for lo, hi in ((0.0, 2.5), (2.5, 4.0), (4.0, 8.0), (8.0, 99.0)):
        k = (f[:, 0] >= lo) & (f[:, 0] < hi)
        x = f[k]
        lines.append(f"| 点とボールが {lo:g}〜{hi:g} m（置き直した時、板で切らなかった回）：回数・5 秒で 0.5 m 以内に着いた割合・5 秒後の点までの距離の中央値 | "
                     f"{int(k.sum())}・{(x[:, 2] >= 0).float().mean() if len(x) else float('nan'):.3f}・{x[:, 1].median() if len(x) else float('nan'):.2f} m |")
w = Path(sys.argv[1])
name = f"goto_p2_{w.parent.name}_{w.stem.split('_')[-1]}" + ("_back" if BACK else "") + ("_far" if FAR else "") + os.environ.get("GOTO_TAG", "")
out = ts_train.ROOT / "out" / "eval" / name
out.mkdir(parents=True, exist_ok=True)
desc = ("点は置き直した時の胴から 2〜4 m（半分はボールと反対の向き ±60°、ほかは向きを問わない。板から 0.5 m より外に出る点は数えない）。ボールは場面の置き方のまま動かさない。相手も同じ。12 秒ごとに置き直す。" if FAR else
        "点は置き直した時の胴の真後ろ 1〜2 m（板から 0.5 m より外に出る点は数えない）。相手も同じく自分の真後ろへ下がる。12 秒ごとに置き直す。" if BACK else
        f"点は今いる所から 1〜4 m（前・横・後ろ）。{BLOCK:.0%} の場面で、片方の点までの線の上 0.5〜1.5 m にもう片方を置く（半分はその場で止まって立つ）。12 秒ごとに置き直す。")
(out / "summary.md").write_text(f"# {name}\n\n重み：{sys.argv[1]}。1 対 1 × 512 場面（同じ方策）、40 秒（初めの 4 秒は数えない）。2 体とも行って待つ（{CFG}）：" + desc +
                                "p1 系の重み（観測 59）は相手の欄が 0 の重みで、相手が見えない\n\n"
                                "| 数えたもの | 値 |\n|---|---|\n" + "\n".join(lines) + "\n")
print("\n".join(lines))
__import__("shutil").rmtree(ts_train.ROOT / "out" / "train" / f"diag_tmp13_{os.getpid()}", ignore_errors=True); (ts_train.ROOT / cfg_path).unlink(missing_ok=True)
