#!/bin/bash
# 人がいない間も動く仕事を、systemd のユーザーの仕事として始める（止まったら自動で動かし直す）。ログアウトすると止まる。
#   bash scripts/auto/start.sh          順番待ち（t3-queue）と見張り（t3-watch）を始める
#   systemctl --user stop t3-queue t3-watch   止める
cd "$(dirname "$0")/../.."
R=$(pwd)
mkdir -p out/logs out/queue
for U in t3-queue t3-watch; do systemctl --user reset-failed $U 2>/dev/null; done
systemctl --user is-active --quiet t3-queue || systemd-run --user --unit=t3-queue --working-directory=$R -p Restart=always -p RestartSec=60 \
  --setenv=PYTHONUNBUFFERED=1 -p StandardOutput=append:$R/out/logs/queue.log -p StandardError=append:$R/out/logs/queue.log \
  $R/.venv/bin/python scripts/auto/queue.py
systemctl --user is-active --quiet t3-watch || systemd-run --user --unit=t3-watch --working-directory=$R -p Restart=always -p RestartSec=60 \
  --setenv=PYTHONUNBUFFERED=1 -p StandardOutput=append:$R/out/logs/watch.log -p StandardError=append:$R/out/logs/watch.log \
  $R/.venv/bin/python scripts/auto/watch_eval.py --every_min 10 --eyes_every 200
systemctl --user list-units 't3-*' --no-legend --plain
