"""キーパー単体の試験（README 1.3）：青のキッカー 1 体が、赤のゴールから 3〜6 m の色々な所に置いたボールを、枠の中の色々な所（隅も）を狙って蹴り、
赤のキーパーが止める。試合（match3v3.py）の仕組みをそのまま使い、ほかのキッカー 3 体は、試験の始めに遠く（青の側の奥）へ置く。

  ../.venv/bin/python keeper_test.py --seeds 1 48 --name kt_p2zb_100 --weights out/train/p2zb/model_100.pth --kicker_weights out/train/s2c/model_50.pth
  ../.venv/bin/python keeper_test.py --name kt_p2zb_100 --merge

数えるもの：蹴ったシュート（青のキッカーの足が触れて 0.25 秒後に 2 m/s より速い、初めの 1 本）のうち、枠へ向かったもの（まっすぐ進むとゴールの口に入る向き）を、
キーパーが止めた割合（蹴ってから WATCH 秒の間にゴールに入らなかった）。2-by-2-soccer の試験の shoot_fast1 の代わりに、試合で使うキッカーの方策で蹴る。
ボールとロボットを置くのは試験の始めの 1 回だけ（その後は触らない）。
"""
import argparse
import json
from pathlib import Path

import numpy as np

import match3v3 as M
import scene
import tsinghua

WATCH, T_MAX = 4.0, 25.0          # 蹴ってから見る秒数・蹴らないまま終える秒数
PARK = {"kicker2": (-4.5, 2.2), "opp1": (-5.5, -3.6), "opp2": (-5.5, 3.6)}   # ほかのキッカーを置く所（青の側の奥。ボールまで 8 m より遠い）


def trial(seed, model, kmodel, ball_mode):
    rng = np.random.default_rng(1000 + seed)
    x0, y0 = M.FX - float(rng.uniform(3.0, 6.0)), float(rng.uniform(-2.5, 2.5))
    yt = float(rng.uniform(-(M.GY - 0.2), M.GY - 0.2))
    M.SECONDS = T_MAX
    mt = M.Match(seed, model, ball_mode, kmodel, None, None)
    st = dict(setup=False, shot=None, n_k=0)
    blue_k = [b for b in mt.bots.values() if b.team == M.BLUE and b.role == "kicker"]
    red_k = [b for b in mt.bots.values() if b.team == M.RED and b.role == "kicker"]

    def put(b, xy):
        q = mt.m.jnt_qposadr[mt.m.body_jntadr[b.body.trunk]]
        mt.d.qpos[q:q + 2] = xy

    def cb(mt):
        d, t = mt.d, float(mt.d.time)
        if not st["setup"]:                                     # 試験の始めの 1 回だけ：ボールと、蹴らない 3 体を置く
            st["setup"] = True
            d.qpos[mt.bq:mt.bq + 2] = [x0, y0]
            d.qvel[mt.bv:mt.bv + 2] = 0.0
            put(blue_k[1], PARK["kicker2"]); put(red_k[0], PARK["opp1"]); put(red_k[1], PARK["opp2"])
            mt.ref.kickoff, mt.ref.kick_touched = None, True
        mt.teams[M.BLUE].aim_y = yt                             # 狙う所（枠の中の横の位置）
        if st["shot"] is None:
            for k in mt.kicks[st["n_k"]:]:
                if k["role"] == "kicker" and mt.bots[k["who"]].team == M.BLUE and k["foot"] and k["v"] > 2.0:
                    v = d.qvel[mt.bv:mt.bv + 2].copy()
                    b0 = np.array(k["b0"])
                    on = False
                    if v[0] > 0.3:
                        yg = b0[1] + v[1] / v[0] * (M.FX - b0[0])
                        on = abs(yg) < M.GY
                    st["shot"] = dict(t=k["t"], v=k["v"], b0=k["b0"], on=bool(on), err=k.get("err_deg"))
                    M.SECONDS = min(T_MAX + WATCH, k["t"] + WATCH)
            st["n_k"] = len(mt.kicks)
        if mt.goals:
            M.SECONDS = t                                        # 入った：ここで終える

    r = mt.run(cb)
    kp = next(b for b in mt.bots.values() if b.team == M.RED and b.role == "keeper")
    out = dict(seed=seed, x0=round(x0, 2), y0=round(y0, 2), yt=round(yt, 2), shot=st["shot"],
               goal=bool(r["goals"]) and r["goals"][0]["team"] == M.BLUE, goal_kind=r["goals"][0]["kind"] if r["goals"] else None,
               keeper_fell=sum(1 for f in r["falls"] if f["role"] == "keeper" and f["team"] == M.RED), saves=len(r.get("saves", [])),
               keeper_touch=any(tc[1] == next(p for p, b in mt.bots.items() if b is kp) for tc in mt.touches))
    return out


def merge(name):
    d = scene.ROOT / "out" / "eval" / name
    rs = [r for f in sorted(d.glob("kt_*.json")) for r in json.load(open(f))]
    shots = [r for r in rs if r["shot"] is not None]
    on = [r for r in shots if r["shot"]["on"]]
    saved = [r for r in on if not r["goal"]]
    lines = [f"# {name}", "", f"キーパー単体の試験（keeper_test.py）。{len(rs)} 回。蹴るのは試合のキッカーの方策、ボールはゴールから 3〜6 m・横 ±2.5 m、狙いは枠の中の横 ±{M.GY - 0.2:.1f} m", "",
             "| 数えたもの | 値 | 基準 |", "|---|---|---|",
             f"| 蹴った（0.25 秒後に 2 m/s より速い） | {len(shots)}/{len(rs)} | — |",
             f"| そのうち枠へ向かった | {len(on)} | — |",
             f"| **枠へ向かったシュートのうち、キーパーが止めた** | **{len(saved)}/{len(on)}（{100 * len(saved) / max(len(on), 1):.0f} %）** | 40〜70 % |",
             f"| 枠へ向かったシュートの速さ（0.25 秒後）：中央値 | {np.median([r['shot']['v'] for r in on]) if on else float('nan'):.2f} m/s | — |",
             f"| 止めた時にキーパーがボールに触れていた | {sum(r['keeper_touch'] for r in saved)}/{len(saved)} | — |",
             f"| 枠の外へ向かったのに入った | {sum(r['goal'] for r in shots if not r['shot']['on'])} | — |",
             f"| キーパーが倒れた（回） | {sum(r['keeper_fell'] for r in rs)} | — |"]
    (d / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs=2, type=int, default=[1, 1])
    ap.add_argument("--name", default="kt")
    ap.add_argument("--weights", default="out/train/p2zb/model_100.pth")
    ap.add_argument("--kicker_weights", default="out/train/s2c/model_50.pth")
    ap.add_argument("--ball", default="eyes", choices=["eyes", "truth"])
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    if a.merge:
        return merge(a.name)
    d = scene.ROOT / "out" / "eval" / a.name
    d.mkdir(parents=True, exist_ok=True)
    model, km = tsinghua.load_model(a.weights), tsinghua.load_model(a.kicker_weights) if a.kicker_weights else None
    out = []
    for s in range(a.seeds[0], a.seeds[1] + 1):
        out.append(trial(s, model, km, a.ball))
        print(json.dumps(out[-1], ensure_ascii=False), flush=True)
    json.dump(out, open(d / f"kt_{a.seeds[0]}_{a.seeds[1]}.json", "w"), ensure_ascii=False)


if __name__ == "__main__":
    main()
