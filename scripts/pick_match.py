"""動画にする試合を選ぶ（2026-12-24 ユーザーの条件）：倒れは 7 回まで・重なりあっての倒れ（2 体が 1.5 秒・1 m の中で倒れた、倒れた時に触れていた相手も
倒れていた）はなし・キックオフでボールが蹴られる前に受け手がセンターラインを越えていない。その中で、試合の途中（キックオフではない）のパス → シュート → 点、
キックオフのパス → シュート → 点、もつれていた秒数の少なさ、の順に並べる。
    ../.venv/bin/python pick_match.py <out/eval の名前>"""
import glob
import json
import sys

import numpy as np

import scene

name = sys.argv[1]
rows = []
for f in sorted(glob.glob(str(scene.ROOT / "out" / "eval" / name / "runs_*.json"))):
    for r in json.load(open(f)):
        F = r["falls"]
        pile = sum(1 for i, a in enumerate(F) for b in F[i + 1:] if abs(a["t"] - b["t"]) < 1.5 and np.hypot(*(np.array(a["xy"]) - np.array(b["xy"]))) < 1.0)
        pile += sum(1 for a in F if a.get("other") and a["other"].get("down"))
        P = r.get("pps", [])
        hit = lambda p: bool(p.get("t_rec") and p.get("rec_foot") and any(q["team"] == p["team"] and 0 < q["t"] - p["t_rec"] < 2.5 for q in r["goals"]))  # noqa: E731
        ko = [p for p in P if p.get("kind", "ko") == "ko"]
        over = sum(1 for p in ko if p.get("rec_x_pass") is not None and p["rec_x_pass"] > -0.15)
        ko_g = [round(p["t"], 1) for p in ko if hit(p)]
        mid_g = [(p["kind"], round(p["t"], 1)) for p in P if p.get("kind") in ("gk", "open", "shot") and hit(p)]
        dp = []                                                       # 試合の頭脳（清華大学の方策）のパスが、板に当たらず受け手に届き、受け手が蹴って入れた点
        for q in r.get("passlog", []):
            if q.get("wall") or q.get("end") != "touch" or not q.get("got"):
                continue
            te, tm_ = q["t"] + q.get("dt", 3.0), ("blue" if q["who"] in ("", "c_", "e_") else "red")
            if any(g["team"] == tm_ and 0 < g["t"] - te < 4.0 for g in r["goals"]):
                dp.append(round(q.get("t", 0), 1))
        ok = len(F) <= 7 and pile == 0 and over == 0
        rows.append(dict(seed=r["seed"], ok=ok, score=r["score"], falls=len(F), pile=pile, over=over, clump=r["clump_s"], idle=r["idle_s"], ko_g=ko_g, mid_g=mid_g, dp=dp))
rows.sort(key=lambda x: (not x["ok"], -(len(x["mid_g"]) + len(x["dp"])), -len(x["ko_g"]), x["clump"]))
print(f"# {name}：動画にする試合の候補（条件に合うものが先。{sum(x['ok'] for x in rows)}/{len(rows)} 試合が条件に合う）\n")
print("| 種 | 条件 | 得点 | 倒れ | 重なりの倒れ | 線を越えた | もつれ（秒） | キックオフのパス → 点（始めた秒） | 途中のパス → 点（前の作品の形） | 途中のパス → 点（試合の頭脳のパス） |")
print("|---|---|---|---|---|---|---|---|---|---|")
for x in rows:
    print(f"| {x['seed']} | {'○' if x['ok'] else '×'} | {x['score']['blue']}-{x['score']['red']} | {x['falls']} | {x['pile']} | {x['over']} | {x['clump']} | {x['ko_g']} | {x['mid_g']} | {x['dp']} |")
