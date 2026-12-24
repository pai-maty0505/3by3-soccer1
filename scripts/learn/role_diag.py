"""S1 の役ごとの練習を数える（256 場面 × 4 体（1024 体））。ユーザー 12/15 の戦術の指示（#4）。
  recv：受けてシュート。全場面で、ゴール前の 1 体へボールが 2〜6 m 手前から転がってくる。受ける 1 体が 4 秒以内に触れた・点を入れた・倒れた割合
  front：全員が相手のゴール前（x 3.0・横 ±1.2 m）で待つ。30 秒で、点から 0.3 m 以内にいた割合・倒れた回数・体が回った量（回転/分）
  keeper：各チームの 1 体目がキーパーの練習（ゴールの前の点が 0.7〜2 秒ごとに 0.3〜2 m 動く）。30 秒で、点が動いてから 0.3 m 以内に着くまで・
          点から 0.3 m 以内にいた割合・倒れた回数・体が回った量
  wait：試合に近い待ち方。学習の設定（configs/team_p3.yaml：遠くのボールが飛ぶ・相手がくっつく・味方の見たボールなど）のまま、半分の体が
        行って待つ（点は戻らずそこで待ち続ける）、残りはボールを追う。30 秒で、待っている間の倒れた回数（待っていた時間 1 分あたり）。
        試合では s1y3c・s2b が 150〜300 回の間に、待つ間に 1 人で倒れるのが 41 → 351・216 回に増えたが、front では差が小さかった
  kclear：キーパーのパス。全場面で、自分のエリアの中・そばに止まったボールを、5〜8 m 前の味方へ 4〜6 m/s で蹴る（kclear_prob 1）。
          5 秒で、蹴った割合・初めの蹴りの 0.25 秒後の速さと狙いからのずれ・味方の 1 m 以内に届いた割合・自分のゴールに入った割合・倒れた割合
  reach：行って待つの着き方。半分の体が行って待つ。5 秒ごとに、行く点を今いる所から 1〜3 m の所に置き直し、5 秒後に点から 0.5 m 以内にいた割合
    .venv/bin/python scripts/learn/role_diag.py out/train/s1u/model_600.pth keeper
"""
import sys, os, argparse, math, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ts_train, yaml
mode = sys.argv[2]
c0 = yaml.safe_load(open(ts_train.ROOT / ("configs/team_p3.yaml" if mode in ("wait", "kclear") else "configs/team.yaml"), encoding="utf-8"))
e = c0["env"]
e.update(pass_prob=0.0, goto_prob=0.0)
if mode == "recv":
    e.update(recv_prob=1.0)
    if os.environ.get("ROLE_RECVFAST"):          # ROLE_RECVFAST=1：パスを 3〜6 m/s・受け手のそば ±0.8 m に（名前の後ろに _fast）
        e.update(recv_speed=[3.0, 6.0], recv_off=0.8)
elif mode == "front":
    e.update(goto_prob=1.0, goto_front_prob=1.0, goto_hold=1e9)
elif mode == "keeper":
    e.update(keeper_prob=1.0)
elif mode == "kclear":
    e.update(kclear_prob=1.0, recv_prob=0.0, ball_fly_prob=0.0)
elif mode == "wait":
    e.update(goto_prob=0.5, goto_hold=1e9, keeper_prob=0.0, recv_prob=0.0)
elif mode == "reach":                            # 試合で、点の 1〜2.5 m 手前で立ち止まった（試合の作業 12/18：行って待つの 86 % が点から 1 m より遠かった）
    e.update(goto_prob=0.5, goto_hold=1e9, keeper_prob=0.0, recv_prob=0.0, kclear_prob=0.0, ball_fly_prob=0.0, goto_close_prob=0.0, goto_front_prob=0.0)
kfar = os.environ.get("ROLE_KFAR")              # キーパーを全部ゴールから 3〜5 m 前に置いて戻らせる（名前の後ろに _far がつく）
if mode == "keeper" and kfar:
    e.update(keeper_far_prob=1.0, keeper_far=[3.0, 5.0])
    if kfar == "walk":                          # ROLE_KFAR=walk：ゴールから離れる向きに 0.8〜1.2 m/s で歩いている所から（名前の後ろに _farwalk）
        e.update(keeper_far_walk=[0.8, 1.2])
fov = os.environ.get("ROLE_FOV")                 # 横の視野を変えて測る（例：ROLE_FOV=180。名前の後ろに _fov180 がつく）
if fov:
    c0["asset"]["camera_fov"][0] = float(fov)
mate = os.environ.get("ROLE_MATE")             # ROLE_MATE=1：視野の外のボールを、味方が見ていれば必ず渡す（_mate1）。ROLE_MATE=all：味方が見ていなくても渡す（_mateall）
if mate:
    e.update(mate_ball_prob=1.0, mate_ball_all=(mate == "all"))
exact = os.environ.get("ROLE_EXACT")             # ROLE_EXACT=1：行く点・狙う所の観測の揺らぎ（noise.goal_pos、0.5 m）をなくす（_exact）
if exact:
    c0["noise"]["goal_pos"]["range"] = [0.0, 0.0]
cfg_path = f"out/tmp_role_{mode}_{os.getpid()}.yaml"   # 同時に動かしても重ならないように
yaml.safe_dump(c0, open(ts_train.ROOT / cfg_path, "w", encoding="utf-8"), allow_unicode=True)
ap = argparse.Namespace(name=f"diag_tmp6_{os.getpid()}", cfg=cfg_path, init=sys.argv[1], iters=0, envs=1024, seed=7,
                        save_every=100, save_minutes=30, lr=None, warmup=0, play=1)
r = ts_train.Runner(ap)
env = r.env
obs, infos = env.reset(); st = infos["stacked_obs"]
N, dev, dt = env.num_envs, env.device, env.dt
lines = []
if mode == "recv":
    who = env.recv_mark.clone()
    touch = torch.zeros(N, dtype=torch.bool, device=dev); goal = touch.clone(); fell = touch.clone(); out = touch.clone(); into = touch.clone()
    for t in range(200):
        with torch.no_grad():
            act = r.model(obs, st)
        obs, rew, done, infos = env.step(act); st = infos["stacked_obs"]
        alive = ~out
        e2b = (env.feet_edge_pos[..., 0:2] - env.ball_pos[:, None, None, 0:2]).norm(dim=-1).min(-1).values.min(-1).values
        touch |= alive & (e2b < 0.25)
        goal |= alive & (infos["success"] > 0)
        into |= alive & env._in_goal(env.ball_t)              # ボールがゴールに入った（点は 1 秒入ったままで数えるので、4 秒では少ない）
        fell |= alive & (infos["fall"] > 0)
        out |= env.reset_buf                               # 置き直された後は数えない
    n = int(who.sum())
    lines += [f"| 受ける 1 体の数 | {n} |",
              f"| 4 秒以内にボールに触れた割合 | {touch[who].float().mean():.3f} |",
              f"| 4 秒以内に点を入れた割合 | {goal[who].float().mean():.3f} |",
              f"| 4 秒以内にボールがゴールに入った割合 | {into[who].float().mean():.3f} |",
              f"| 4 秒以内に倒れた割合 | {fell[who].float().mean():.3f} |"]
elif mode == "kclear":
    who = env.kclear_mode.clone()
    mt = env.others_a[:, 0]
    kick = torch.zeros(N, dtype=torch.bool, device=dev); cnt = torch.full((N,), -1, device=dev); u0 = torch.zeros(N, 2, device=dev)
    sp = torch.full((N,), float("nan"), device=dev); cs = sp.clone()
    reach = torch.zeros(N, dtype=torch.bool, device=dev); own = reach.clone(); fell = reach.clone(); out = reach.clone()
    for t in range(250):
        with torch.no_grad():
            act = r.model(obs, st)
        obs, rew, done, infos = env.step(act); st = infos["stacked_obs"]
        alive = who & ~out
        k = alive & ~kick & env._kicked()
        g = env.base_pos[mt, :2] * env.team.unsqueeze(-1) - env.ball_t           # 味方へ（チームの座標）
        u0 = torch.where(k.unsqueeze(-1), g / g.norm(dim=-1, keepdim=True).clamp(min=1e-6), u0)
        cnt = torch.where(k, torch.full_like(cnt, 12), cnt - 1)
        kick |= k
        m = alive & (cnt == 0)                                                        # 蹴ってから 0.25 秒
        v = env.ball_vel_t
        sp = torch.where(m, v.norm(dim=-1), sp); cs = torch.where(m, (v * u0).sum(-1) / v.norm(dim=-1).clamp(min=1e-6), cs)
        reach |= alive & ((env.ball_pos[:, :2] - env.base_pos[mt, :2]).norm(dim=-1) < 1.0)
        own |= alive & env._in_goal(-env.ball_t)
        fell |= alive & (infos["fall"] > 0)
        out |= env.reset_buf
    n = int(who.sum()); ok = who & ~sp.isnan()
    lines += [f"| 蹴り出す 1 体の数 | {n} |",
              f"| 5 秒以内に蹴った割合 | {kick[who].float().mean():.3f} |",
              f"| 初めの蹴りの 0.25 秒後：速さの中央値・4〜6 m/s の割合 | {sp[ok].median():.2f} m/s・{((sp[ok] > 4) & (sp[ok] < 6)).float().mean():.2f} |",
              f"| 初めの蹴りの 0.25 秒後：味方から 20° 以内・45° 以上ずれた割合 | {(cs[ok] > math.cos(math.pi / 9)).float().mean():.2f}・{(cs[ok] < math.cos(math.pi / 4)).float().mean():.2f} |",
              f"| 5 秒以内にボールが味方の 1 m 以内に来た割合 | {reach[who].float().mean():.3f} |",
              f"| 5 秒以内に自分のゴールに入った割合 | {own[who].float().mean():.3f} |",
              f"| 5 秒以内に倒れた割合 | {fell[who].float().mean():.3f} |"]
elif mode == "wait":
    wt = torch.zeros(N, device=dev); wf = torch.zeros(N, device=dev); wb = torch.zeros(N, device=dev); ws = torch.zeros(N, device=dev)
    ct = torch.zeros(N, device=dev); cf = torch.zeros(N, device=dev)   # 追っている間
    far = torch.full((N,), 999.0, device=dev)
    for t in range(1500):
        dmin = (env.base_pos[env.others_a, 0:2] - env.base_pos[:, None, 0:2]).norm(dim=-1).min(-1).values
        far = torch.where(dmin < 0.7, torch.zeros_like(far), far + 1)
        m = env.goto_mode & ~env.keeper_mode                # この歩の前に待っていた
        with torch.no_grad():
            act = r.model(obs, st)
        obs, rew, done, infos = env.step(act); st = infos["stacked_obs"]
        if t < 300:
            continue
        f = infos["fall"] > 0
        wt += m.float(); wf += (m & f).float(); wb += (m & f & (far * dt < 0.5)).float(); ws += m.float() * env.base_ang_vel[:, 2].abs() * dt
        ct += (~m).float(); cf += (~m & f).float()
    wm = wt.sum() * dt / 60; cm = ct.sum() * dt / 60
    lines += [f"| 待っていた時間・追っていた時間（体×分） | {wm:.0f}・{cm:.0f} |",
              f"| 待つ間に倒れた（待っていた時間 1 分あたり） | {wf.sum() / wm:.2f} |",
              f"| うち、倒れる前 0.5 秒にほかの体から 0.7 m 以内だった | {wb.sum() / wm:.2f} |",
              f"| 待つ間に体が回った量（回転/分） | {ws.sum() / (2 * math.pi) / wm:.2f} |",
              f"| 追う間に倒れた（追っていた時間 1 分あたり） | {cf.sum() / cm:.2f} |"]
elif mode == "reach":
    import scene
    who = env.goto_mode & ~env.keeper_mode
    lim = torch.tensor([scene.FIELD_X - 0.8, scene.FIELD_Y - 0.8], device=dev)
    d3, d5, stop, stopn, fell = [], [], 0.0, 0.0, torch.zeros(N, dtype=torch.bool, device=dev)
    k5 = []                                          # 点の向き：0 前（胴の向きから 60° 以内）・1 横・2 後ろ（120° 以上）
    for w5 in range(4):
        env.goto_mode[who] = True
        a = torch.rand(N, device=dev) * 2 * math.pi
        pt = env.base_t + torch.empty(N, 1, device=dev).uniform_(1.0, 3.0) * torch.stack([torch.cos(a), torch.sin(a)], -1)
        env.goto_pt[who] = torch.maximum(torch.minimum(pt, lim), -lim)[who]
        to = env.goto_pt - env.base_t
        cs = (torch.cos(env.base_yaw_t) * to[:, 0] + torch.sin(env.base_yaw_t) * to[:, 1]) / to.norm(dim=-1).clamp(min=1e-3)
        kind = torch.where(cs > 0.5, 0, torch.where(cs < -0.5, 2, 1))
        fell[:] = False
        for t in range(250):
            with torch.no_grad():
                act = r.model(obs, st)
            obs, rew, done, infos = env.step(act); st = infos["stacked_obs"]
            fell |= infos["fall"] > 0
            dist = (env.goto_pt - env.base_t).norm(dim=-1)
            m = who & env.goto_mode & ~fell & (dist > 1.0)
            stop += (m & (env.root_lin_vel[:, :2].norm(dim=-1) < 0.15)).sum().item(); stopn += m.sum().item()
            if t == 149:
                d3.append(dist[who & ~fell])
        d5.append(dist[who & ~fell & env.goto_mode]); k5.append(kind[who & ~fell & env.goto_mode])
    d3 = torch.cat(d3); d5 = torch.cat(d5); k5 = torch.cat(k5)
    by = "・".join(f"{(d5[k5 == k] < 0.5).float().mean():.3f}（{int((k5 == k).sum())}）" for k in range(3))
    lines += [f"| 数えた体・倒れずに 5 秒たった回数 | {int(who.sum())}・{len(d5)} |",
              f"| 3 秒後に点から 0.5 m 以内・1 m より遠い割合 | {(d3 < 0.5).float().mean():.3f}・{(d3 > 1.0).float().mean():.3f} |",
              f"| 5 秒後に点から 0.3 m 以内・0.5 m 以内・1 m より遠い割合 | {(d5 < 0.3).float().mean():.3f}・{(d5 < 0.5).float().mean():.3f}・{(d5 > 1.0).float().mean():.3f} |",
              f"| 5 秒後の点までの距離の中央値 | {d5.median():.2f} m |",
              f"| 点が前・横・後ろにあった時、5 秒後に 0.5 m 以内の割合（回数） | {by} |",
              f"| 点から 1 m より遠い間に立ち止まっていた割合（0.15 m/s より遅い） | {stop / max(stopn, 1):.3f} |"]
else:
    who = env.keeper_mode.clone() if mode == "keeper" else env.goto_mode.clone()
    near = torch.zeros(N, device=dev); falls = torch.zeros(N, device=dev); spin = torch.zeros(N, device=dev)
    since = torch.zeros(N, device=dev); arrive = []
    pt0 = env.goto_pt.clone(); waiting = torch.zeros(N, dtype=torch.bool, device=dev)
    tch = torch.zeros(N, device=dev); was = torch.zeros(N, dtype=torch.bool, device=dev)   # 行って待つ役がボールに触れ始めた回数
    bumpf = torch.zeros(N, device=dev); far = torch.full((N,), 999.0, device=dev)   # ほかの体から 0.7 m 以内だった時から何歩たったか
    steps = 0; fwd = torch.zeros(N, device=dev); bwd = fwd.clone(); mv = fwd.clone()   # 点から 1.2 m より遠くを 0.2 m/s より速く歩いた時の向き
    first = torch.full((N,), -1.0, device=dev)
    for t in range(1500):
        dmin = (env.base_pos[env.others_a, 0:2] - env.base_pos[:, None, 0:2]).norm(dim=-1).min(-1).values
        far = torch.where(dmin < 0.7, torch.zeros_like(far), far + 1)
        with torch.no_grad():
            act = r.model(obs, st)
        obs, rew, done, infos = env.step(act); st = infos["stacked_obs"]
        moved = (env.goto_pt - pt0).norm(dim=-1) > 1e-6
        pt0 = env.goto_pt.clone()
        since = torch.where(moved, torch.zeros_like(since), since + 1)
        waiting |= moved
        at = (env.goto_pt - env.base_t).norm(dim=-1) < 0.3
        hit = waiting & at & who & (since > 0)              # 箱の端で 0.3 m より短く動いた点は数えない
        arrive += (since[hit] * dt).tolist()
        waiting &= ~at
        first = torch.where((first < 0) & at, torch.full_like(first, (t + 1) * dt), first)
        v2 = env.root_lin_vel[:, :2] * env.team.unsqueeze(-1)
        sp = v2.norm(dim=-1)
        go = who & ((env.goto_pt - env.base_t).norm(dim=-1) > 1.2) & (sp > 0.2)
        cs = (torch.cos(env.base_yaw_t) * v2[:, 0] + torch.sin(env.base_yaw_t) * v2[:, 1]) / sp.clamp(min=1e-3)
        mv += go.float(); fwd += (go & (cs > 0.5)).float(); bwd += (go & (cs < -0.5)).float()
        if t < 300:
            continue
        steps += 1
        e2b = (env.feet_edge_pos[..., 0:2] - env.ball_pos[:, None, None, 0:2]).norm(dim=-1).min(-1).values.min(-1).values
        tnow = e2b < 0.25
        tch += (tnow & ~was).float(); was = tnow
        near += at.float(); falls += (infos["fall"] > 0).float(); bumpf += ((infos["fall"] > 0) & (far * dt < 0.5)).float(); spin += env.base_ang_vel[:, 2].abs() * dt
    mins = steps * dt / 60
    lines += [f"| 数えた体 | {int(who.sum())} |",
              f"| 点から 0.3 m 以内にいた割合 | {(near[who] / steps).mean():.3f} |",
              f"| 倒れた回数（1 体・1 分あたり） | {falls[who].sum() / (int(who.sum()) * mins):.2f} |",
              f"| うち、倒れる前 0.5 秒にほかの体から 0.7 m 以内だった（ぶつかったかもしれない） | {bumpf[who].sum() / (int(who.sum()) * mins):.2f} |",
              f"| ボールに触れ始めた回数（1 体・1 分あたり。足の端が 0.25 m 以内） | {tch[who].sum() / (int(who.sum()) * mins):.2f} |",
              f"| 体が回った量（回転/分、1 体あたり） | {spin[who].sum() / (2 * math.pi) / (int(who.sum()) * mins):.2f} |"]
    if mode == "keeper":
        a = torch.tensor(arrive) if arrive else torch.zeros(1)
        lines.append(f"| 点が動いてから 0.3 m 以内に着くまで（中央値・着いた回数） | {a.median():.2f} 秒・{len(arrive)} |")
        m = mv[who].sum().clamp(min=1)
        lines.append(f"| 点から 1.2 m より遠くを歩いた時：前向き（60° 以内）・後ろ向き（120° 以上）の割合 | {fwd[who].sum() / m:.2f}・{bwd[who].sum() / m:.2f}（{int(mv[who].sum())} 歩） |")
        f = first[who]
        lines.append(f"| 始めから点の 0.3 m 以内に初めて着くまで（中央値・30 秒で着いた割合） | {f[f >= 0].median() if (f >= 0).any() else float('nan'):.2f} 秒・{(f >= 0).float().mean():.2f} |")
w = Path(sys.argv[1])
name = f"role_{mode}_{w.parent.name}_{w.stem.split('_')[-1]}" + (f"_fov{fov}" if fov else "") + (f"_mate{mate}" if mate else "") + ("_exact" if exact else "") + ("_fast" if mode == "recv" and os.environ.get("ROLE_RECVFAST") else "") + (("_farwalk" if kfar == "walk" else "_far") if mode == "keeper" and kfar else "")
outd = ts_train.ROOT / "out" / "eval" / name
outd.mkdir(parents=True, exist_ok=True)
(outd / "summary.md").write_text(f"# {name}\n\n重み：{sys.argv[1]}。256 場面 × 4 体（1024 体）。{__doc__.splitlines()[[ 'recv', 'front', 'keeper', '', 'wait', '', '', 'kclear', '', 'reach'].index(mode) + 1].strip()}\n\n| 数えたもの | 値 |\n|---|---|\n" + "\n".join(lines) + "\n")
print("\n".join(lines))
__import__("shutil").rmtree(ts_train.ROOT / "out" / "train" / f"diag_tmp6_{os.getpid()}", ignore_errors=True); (ts_train.ROOT / cfg_path).unlink(missing_ok=True)
