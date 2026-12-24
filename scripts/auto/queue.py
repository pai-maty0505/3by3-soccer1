#!/usr/bin/env python3
"""順番待ちの表（out/queue/jobs.txt）の仕事を、上から 1 つずつ動かす。人がいない間も学習 → 試験 → 次の学習と進めるため。

jobs.txt は 1 行 1 つ：「名前 | コマンド」（# で始まる行と空の行は飛ばす）。動かしている間に行を足してよい（毎回読み直す）。
- 終わった仕事・あきらめた仕事は out/queue/state.json に書き、2 度は動かさない
- 失敗したら（終わりの数が 0 でない）、1 分待って 3 回までやり直す。学習（ts_train.py）は最後の区切りから続ける
- 出力は out/queue/<名前>.log
    systemd-run --user --unit=t3-queue -p Restart=always .venv/bin/python scripts/auto/queue.py
"""
import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
Q = ROOT / "out" / "queue"
RETRY = 3


def load_state():
    p = Q / "state.json"
    return json.loads(p.read_text()) if p.exists() else {}


def save_state(st):
    tmp = Q / "state.json.tmp"
    tmp.write_text(json.dumps(st, ensure_ascii=False, indent=1))
    tmp.replace(Q / "state.json")


def jobs():
    p = Q / "jobs.txt"
    if not p.exists():
        return []
    out = []
    for line in p.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "|" in line:
            name, cmd = (x.strip() for x in line.split("|", 1))
            out.append((name, cmd))
    return out


def main():
    Q.mkdir(parents=True, exist_ok=True)
    while True:
        st = load_state()
        todo = [(n, c) for n, c in jobs() if not st.get(n, "").startswith(("終わった", "あきらめた"))]
        if not todo:
            time.sleep(60)
            continue
        name, cmd = todo[0]
        for k in range(1, RETRY + 2):
            st[name] = f"動いている（{k} 回目、{time.strftime('%m-%d %H:%M')} から）"
            save_state(st)
            with open(Q / f"{name}.log", "a") as log:
                log.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} {k} 回目：{cmd}\n")
                log.flush()
                rc = subprocess.run(cmd, shell=True, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
            if rc == 0:
                st[name] = f"終わった（{time.strftime('%m-%d %H:%M')}）"
                break
            st[name] = f"失敗した（終わりの数 {rc}、{k} 回目）"
            save_state(st)
            if k <= RETRY:
                time.sleep(60)
        else:
            st[name] = f"あきらめた（{RETRY + 1} 回失敗、{time.strftime('%m-%d %H:%M')}）"
        save_state(st)


if __name__ == "__main__":
    main()
