#!/usr/bin/env python3
"""学習の区切りを見張り、新しい区切りができたら自動で試験して、状況の表（out/status.md）を書き直す。

- 見張る学習：out/train/<名前>/model_<回数>.pth（--runs で名前を並べる。なければ out/train の全部）
- 試験：区切りごとに gpu_solo.py（GPU、種 1〜48、ボールは正解を視野の中だけ）。--eyes_every 回ごとに、目で測る 1 体の試験（CPU、solo.sh eyes）と、
  助走なしの蹴りの試験（solo.sh eyes --stand）も動かす
- 結果：out/eval/<名前>_<回数>/summary.md と、out/train/<名前>/eval.csv（1 行 1 区切り）
- 数字が悪くなっても学習は止めない（選ぶのは人）
    .venv/bin/python scripts/auto/watch_eval.py --every_min 10 --eyes_every 200
"""
import argparse
import csv
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
# このフォルダの queue.py が、torch の読む標準の queue を隠してしまうので、探す場所から外す
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]
PY = str(ROOT / ".venv" / "bin" / "python")


def summary_value(path, label):
    """summary.md の表から、label で始まる行の値を取り出す。"""
    if not path.exists():
        return ""
    for line in path.read_text().splitlines():
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) >= 2 and cells[0].startswith(label):
            return cells[1]
    return ""


def evaluate(run, it, eyes):
    w = f"out/train/{run}/model_{it}.pth"
    name = f"{run}_{it}"
    row = {"it": it}
    subprocess.run([PY, "scripts/gpu_solo.py", "--seeds", "1", "48", "--name", f"{name}_gpu", "--weights", w],
                   cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    s = ROOT / "out" / "eval" / f"{name}_gpu" / "summary.md"
    row.update(gpu_goal=summary_value(s, "ゴール"), gpu_fall=summary_value(s, "倒れた"), gpu_time=summary_value(s, "ゴールまでの時間"))
    if eyes:
        subprocess.run(["bash", "scripts/solo.sh", "eyes", f"{name}_eyes", f"--weights {w}"], cwd=ROOT,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        s = ROOT / "out" / "eval" / f"{name}_eyes" / "summary.md"
        row.update(eyes_goal=summary_value(s, "ゴール"), eyes_fall=summary_value(s, "倒れた"))
        subprocess.run(["bash", "scripts/solo.sh", "eyes", f"{name}_stand", f"--weights {w} --stand"], cwd=ROOT,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        s = ROOT / "out" / "eval" / f"{name}_stand" / "summary.md"
        row.update(stand_v=summary_value(s, "当てた 0.25 秒後"), stand_t=summary_value(s, "始めてから当てるまで"),
                   stand_fall=summary_value(s, "倒れた"))
    return row


def kick_cfg(path):
    """区切りの学習の設定が configs/kick.yaml・kick_b.yaml など（1 体・観測 58 個）か。"""
    import torch
    return str(torch.load(path, map_location="cpu", weights_only=False).get("cfg", "configs/kick.yaml")).startswith("configs/kick")


COLS = ["it", "gpu_goal", "gpu_fall", "gpu_time", "eyes_goal", "eyes_fall", "stand_v", "stand_t", "stand_fall"]


def write_status(runs):
    """out/status.md：学習の進み・試験の数字・動いている仕事を 1 つの表にまとめる。"""
    lines = [f"# 状況（{time.strftime('%Y-%m-%d %H:%M')}）", ""]
    units = subprocess.run(["systemctl", "--user", "list-units", "t3-*", "--no-legend", "--plain"], capture_output=True, text=True).stdout
    lines += ["## 動いている仕事", "", "```", units.strip() or "（なし）", "```", ""]
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    lines += [f"GPU：{gpu}", ""]
    for run in runs:
        d = ROOT / "out" / "train" / run
        lines += [f"## {run}", ""]
        log = d / "log.csv"
        if log.exists():
            rows = list(csv.DictReader(open(log)))
            if rows:
                r = rows[-1]
                tail = rows[-20:]
                avg = lambda k: sum(float(x[k]) for x in tail) / len(tail)
                lines.append(f"- 学習：{r['it']} 回（{r['time']}）・1 回 {r['sec_per_it']} 秒・直近 20 回の平均：ゴールで終わった割合 {avg('success'):.2f}、"
                             f"倒れて終わった割合 {avg('fall'):.2f}、学習率 {r['lr']}")
        ev = d / "eval.csv"
        if ev.exists():
            rows = list(csv.DictReader(open(ev)))
            lines += ["", "| " + " | ".join(["回数", "GPU ゴール", "GPU 倒れた", "GPU ゴールまで", "目 ゴール", "目 倒れた",
                                            "助走なし 速さ", "助走なし 当てるまで", "助走なし 倒れた"]) + " |",
                      "|" + "---|" * len(COLS)]
            for r in rows[-15:]:
                lines.append("| " + " | ".join(r.get(c, "") for c in COLS) + " |")
        lines.append("")
    q = ROOT / "out" / "queue" / "state.json"
    if q.exists():
        st = json.loads(q.read_text())
        lines += ["## 順番待ち", ""] + [f"- {k}：{v}" for k, v in st.items()] + [""]
    (ROOT / "out" / "status.md").write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=None)
    ap.add_argument("--every_min", type=float, default=10)
    ap.add_argument("--eyes_every", type=int, default=200, help="この回数ごとの区切りで、目で測る試験もする（0：しない）")
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    while True:
        runs = a.runs or sorted(p.name for p in (ROOT / "out" / "train").iterdir() if p.is_dir())
        for run in runs:
            d = ROOT / "out" / "train" / run
            ev = d / "eval.csv"
            done = {int(r["it"]) for r in csv.DictReader(open(ev))} if ev.exists() else set()
            its = sorted(int(m.group(1)) for p in d.glob("model_*.pth") if (m := re.match(r"model_(\d+)\.pth$", p.name)))
            if its and not kick_cfg(d / f"model_{its[0]}.pth"):
                continue                                    # S1 からの方策（観測が多い）は、1 体の試験がまだ動かせない
            for it in its:
                if it in done:
                    continue
                eyes = a.eyes_every > 0 and it % a.eyes_every == 0
                row = evaluate(run, it, eyes)
                new = not ev.exists()
                with open(ev, "a", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=COLS)
                    if new:
                        w.writeheader()
                    w.writerow(row)
                print(run, row, flush=True)
                write_status(runs)
        write_status(runs)
        if a.once:
            break
        time.sleep(a.every_min * 60)


if __name__ == "__main__":
    sys.exit(main())
