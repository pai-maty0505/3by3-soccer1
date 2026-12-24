"""p1c：1 体が、点へ言われた強さ（kick_v）で蹴れているかを数える（1024 体、30 秒、初めの 6 秒は数えない。全員が点へ蹴る場面）。
蹴り：足のそばでボールが 1 歩で 0.5 m/s より速くなった時。0.25 秒後のボールの速さと向きを、蹴った時の kick_v・狙う所と比べる。
    .venv/bin/python scripts/learn/soft_diag.py out/train/p1c/model_300.pth
p1a（観測 58）も、蹴る強さの観測を 0 の重みで足して測れる（強さを知らない時の比べる元）。
"""
import os
import sys, math, argparse, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ts_train, yaml
CFG = os.environ.get("SOFT_CFG", "configs/kick_c.yaml")   # p1d の場面で測る時は SOFT_CFG=configs/kick_d.yaml（名前の後ろに _d）
c0 = yaml.safe_load(open(ts_train.ROOT / CFG, encoding="utf-8"))
SHOT = bool(os.environ.get("SOFT_SHOT"))          # SOFT_SHOT=1：全員がゴールへシュートする場面（shot_speed）で、シュートの蹴りを数える（名前の後ろに _shot）
c0["env"]["soft_prob"] = 0.0 if SHOT else 1.0
SCENE = os.environ.get("SOFT_SCENE", "")          # p1f：wrong（全部ボールの向こう側から）・roll（全部ボールが転がってくる）・plain（どちらもなし）。名前の後ろに _wrong など
if SCENE:
    c0["env"]["wrong_side_prob"] = 1.0 if SCENE == "wrong" else 0.0
    c0["env"]["roll_prob"] = 1.0 if SCENE == "roll" else 0.0
    KP = SCENE in ("kpos", "kret", "kfar", "khold")
    c0["env"]["save_prob"] = 1.0 if SCENE == "save" or KP else 0.0   # k1：save（全部キーパーのセーブの場面から）
    c0["env"]["keeper_pos_prob"] = 1.0 if KP else 0.0                # k1：kpos（全部シュートの前の位置取りから）
    c0["env"]["keeper_ret_prob"] = 1.0 if SCENE == "kret" else 0.0   # k1b：kret（全部持ち場から 2〜5 m 離れた所から戻る）
    c0["env"]["kpos_far_prob"] = 1.0 if SCENE == "kfar" else 0.0   # k1b：kfar（全部ボールが遠い。撃たない）
    if KP:
        c0["env"]["kpos_hold_prob"] = 1.0 if SCENE == "khold" else 0.0   # k1d：khold（全部、シュートが来ても位置取りの形のまま止める。点はボールの通り道の上）
        c0["env"]["kpos_block"] = c0["env"].get("kpos_block", False) or SCENE == "khold"
    c0["env"]["p1_clear_prob"] = 1.0 if SCENE == "clear" else 0.0   # clear（全部キーパーの蹴り出し：ゴールの前 0.5〜2 m のボールを前 ±60°・3〜7 m の点へ。初めの点への蹴りだけ数える）
    c0["env"]["p1_goto_prob"] = 0.0                              # p1g：行って待つの場面は goto_p1_diag.py で測る
cfg_path = f"out/tmp_soft_diag_{os.getpid()}.yaml"
yaml.safe_dump(c0, open(ts_train.ROOT / cfg_path, "w", encoding="utf-8"), allow_unicode=True)
ap = argparse.Namespace(name=f"diag_tmp6_{os.getpid()}", cfg=cfg_path, init=sys.argv[1], iters=0, envs=1024, seed=7,
                        save_every=100, save_minutes=30, lr=None, warmup=0, play=1)
r = ts_train.Runner(ap)
env = r.env
obs, infos = env.reset(); st = infos["stacked_obs"]
N, dev = env.num_envs, env.device
cd = torch.full((N,), -1, device=dev)
aim = torch.zeros(N, 2, device=dev); kv = torch.zeros(N, device=dev); own = torch.zeros(N, 2, device=dev)
sp_all, kv_all, cos_all, own_all = [], [], [], []
reach = falls = steps = goals = 0
sv_n = sv_blk = sv_miss = 0
s2_n = s2_blk = s2_miss = 0
kp_d, kp_f = [], []
for t in range(1500):
    with torch.no_grad():
        act = r.model(obs, st)
    obs, rew, done, infos = env.step(act); st = infos["stacked_obs"]
    if t >= 300:
        steps += 1
        reach += int((env.soft_new & env.soft_mode & ((env.ball_t - env.soft_pt).norm(dim=-1) < 1.0)).sum())   # 点に届いた（次の点はまだ選んでいない）
        falls += int((infos["fall"] > 0).sum())
        goals += int((env.goal_cnt == 1).sum())
        if SCENE in ("kpos", "kret", "kfar", "khold"):
            kp = env.goto_mode & env.keeper_mode
            kp_d.append((env.goto_pt - env.base_t).norm(dim=-1)[kp])
            kp_f.append((env.goto_pt - env.base_t).norm(dim=-1)[env.kpos_new])   # シュートを撃った歩の、点までの距離
        if SCENE in ("save", "kpos", "kret", "khold"):
            sv_n += int(env.save_start.sum()); sv_blk += int(env.save_blk.sum()); sv_miss += int(env.save_miss.sum())
            s2 = env.sec_shot                           # k1c：止めた後の 2 発目
            s2_n += int((env.save_start & s2).sum()); s2_blk += int((env.save_blk & s2).sum()); s2_miss += int((env.save_miss & s2).sum())
    cd[done.bool()] = -1
    cd[cd > 0] -= 1
    m = cd == 0
    if t >= 300 and m.any():
        v = env.ball_vel_w[env.wid[m], :2]
        sp = v.norm(dim=-1)
        sp_all.append(sp); kv_all.append(kv[m]); cos_all.append((v * aim[m]).sum(-1) / sp.clamp(min=1e-6)); own_all.append((v * own[m]).sum(-1) / sp.clamp(min=1e-6))
    cd[m] = -1
    e2b = (env.feet_edge_pos[..., 0:2] - env.ball_pos[:, None, None, 0:2]).norm(dim=-1).min(-1).values.min(-1).values
    dv = env.ball_vel_w.norm(dim=-1) - env.last_ball_vel_w.norm(dim=-1)
    kicked = (e2b < 0.25) & (dv[env.wid] > 0.5) & (~env.soft_mode if SHOT else env.soft_mode) & (cd < 0)
    if SCENE == "clear":
        kicked &= env.clear_mode
    g = env.aim_t - env.ball_t
    u = g / g.norm(dim=-1, keepdim=True).clamp(min=1e-6) * env.team.unsqueeze(-1)
    o = torch.stack([-env.goal_x - env.ball_t[:, 0], -env.ball_t[:, 1]], -1)
    o = o / o.norm(dim=-1, keepdim=True).clamp(min=1e-6) * env.team.unsqueeze(-1)   # 自分のゴールの真ん中への向き（部屋の座標）
    cd[kicked] = 12; aim[kicked] = u[kicked]; kv[kicked] = env.kick_v[kicked]; own[kicked] = o[kicked]
sp, kvv, cos, cown = torch.cat(sp_all), torch.cat(kv_all), torch.cat(cos_all), torch.cat(own_all)
minutes = steps * env.dt / 60
big = sp >= 1.0
lines = [f"| 数えた蹴り（0.25 秒後に 1 m/s 以上） | {int(big.sum())} |",
         f"| 1 体・1 分あたりの蹴り | {int(big.sum()) / N / minutes:.2f} |",
         f"| 0.25 秒後の速さの中央値・言われた強さの中央値 | {sp[big].median():.2f}・{kvv[big].median():.2f} m/s |",
         f"| 言われた強さ ±1 m/s に入った・1 m/s より速すぎた・遅すぎた | {((sp - kvv).abs() <= 1)[big].float().mean():.2f}・{(sp > kvv + 1)[big].float().mean():.2f}・{(sp < kvv - 1)[big].float().mean():.2f} |",
         f"| 狙いから 20° 以内・45° 以上ずれた | {(cos > math.cos(math.pi / 9))[big].float().mean():.2f}・{(cos < math.cos(math.pi / 4))[big].float().mean():.2f} |",
         f"| 0.25 秒後に 1.5 m/s より遅かった蹴り（すべての蹴りのうち、すべての蹴りの数） | {(sp < 1.5).float().mean():.2f}（{len(sp)}） |",
         f"| 狙いから 45° 以上ずれ、自分のゴールの真ん中から 45° 以内へ蹴った | {((cos < math.cos(math.pi / 4)) & (cown > math.cos(math.pi / 4)))[big].float().mean():.3f} |"]
for lo, hi in [(2.5, 3.5), (3.5, 5), (5, 8)]:
    b = big & (kvv >= lo) & (kvv < hi)
    lines.append(f"| 言われた強さ {lo}〜{hi} m/s：速さの中央値・±1 m/s・20° 以内（数えた蹴り） | {sp[b].median() if b.any() else float('nan'):.2f}・"
                 f"{((sp - kvv).abs() <= 1)[b].float().mean():.2f}・{(cos > math.cos(math.pi / 9))[b].float().mean():.2f}（{int(b.sum())}） |")
lines += [f"| ボールが点の 1 m 以内に来た（1 体・1 分あたり） | {reach / N / minutes:.2f} |" if not SHOT else f"| ゴール（1 体・1 分あたり） | {goals / N / minutes:.2f} |",
          f"| 倒れた（1 体・1 分あたり） | {falls / N / minutes:.2f} |"]
if SCENE in ("kpos", "kret", "kfar", "khold"):
    kd = torch.cat(kp_d)
    lines += [f"| 位置取りの間：点までの距離の中央値・0.3 m 以内・0.6 m より遠い割合 | {kd.median():.2f} m・{(kd < 0.3).float().mean():.2f}・{(kd > 0.6).float().mean():.2f} |"]
if SCENE in ("kpos", "kret", "khold"):
    kf = torch.cat(kp_f)
    lines += [f"| シュートを撃った時：点までの距離の中央値・0.5 m 以内・1 m より遠い割合（回数） | {kf.median() if len(kf) else float('nan'):.2f} m・{(kf < 0.5).float().mean():.2f}・{(kf > 1.0).float().mean():.2f}（{len(kf)}） |"]
if SCENE in ("save", "kpos", "kret", "khold"):
    lines += [f"| セーブの場面：始まった・止めた・入れられた（止めた・入れられたの割合） | {sv_n}・{sv_blk}・{sv_miss}（{sv_blk / max(sv_n, 1):.2f}・{sv_miss / max(sv_n, 1):.2f}） |"]
    if s2_n:
        lines += [f"| そのうち止めた後の 2 発目：始まった・止めた・入れられた（割合） | {s2_n}・{s2_blk}・{s2_miss}（{s2_blk / s2_n:.2f}・{s2_miss / s2_n:.2f}） |"]
w = Path(sys.argv[1])
name = f"soft_{w.parent.name}_{w.stem.split('_')[-1]}" + ("_d" if "kick_d" in CFG else "_e" if "kick_e" in CFG else "_f" if "kick_f" in CFG else "_g" if "kick_g" in CFG else "_k" if "keeper_a" in CFG else "_kb" if "keeper_b" in CFG else "_kc" if "keeper_c" in CFG else "_kd" if "keeper_d" in CFG else "_ke" if "keeper_e" in CFG else "_kf" if "keeper_f" in CFG else "_h" if "kick_h" in CFG else "") + ("_shot" if SHOT else "") + (f"_{SCENE}" if SCENE else "")
out = ts_train.ROOT / "out" / "eval" / name
out.mkdir(parents=True, exist_ok=True)
(out / "summary.md").write_text(f"# {name}\n\n重み：{sys.argv[1]}。1 体 × 1024、30 秒（初めの 6 秒は数えない）。" + ("全員が、ゴールへシュートする場面で、" if SHOT else "全員が、ボールの前の点へ、") + \
                                {"wrong": "ボールの向こう側から回り込んで、", "roll": "転がってくるボールを、", "plain": "回り込み・転がってくる場面なしで、", "save": "キーパーのセーブの場面（4〜5 m/s のシュートを止めて）から、", "kpos": "キーパーの位置取り（1〜4 秒）の後のシュートを止めて、", "kret": "キーパーが持ち場から 2〜5 m 離れた所から戻り（3〜6 秒）、その後のシュートを止めて、", "kfar": "キーパーの位置取りで、ボールが遠い（撃たない）間に点から動かずに、", "clear": "キーパーの蹴り出し（ゴールの前 0.5〜2 m のボールを、横・前・ゴールの側から寄って、前 ±60°・3〜7 m の点へ 2.5〜4 m/s）で、", "khold": "キーパーの位置取り（1〜4 秒）の後のシュートを、位置取りの形（蹴る強さ 0、点はボールの通り道の上）のまま止めて、"}.get(SCENE, "") + \
                                f"言われた強さで蹴る（{CFG}）。蹴り：足のそばでボールが 1 歩で 0.5 m/s より速くなった時\n\n"
                                "| 数えたもの | 値 |\n|---|---|\n" + "\n".join(lines) + "\n")
print("\n".join(lines))
__import__("shutil").rmtree(ts_train.ROOT / "out" / "train" / f"diag_tmp6_{os.getpid()}", ignore_errors=True); (ts_train.ROOT / cfg_path).unlink(missing_ok=True)
