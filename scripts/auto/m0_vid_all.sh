#!/bin/bash
# 目で測る試合を、種 A〜B の全部について動画つきで J 本ずつ動かす（撮り直すと途中から変わることがあるので、初めから全部を動画にする）。
#   systemd-run --user --unit=t3-vid -E M0_FIX_ADD=... -E J=22 bash scripts/auto/m0_vid_all.sh <名前> 1 100
name=$1; a=$2; b=$3; shift 3; X="$*"; J=${J:-20}
cd "$(dirname "$0")/../../scripts"
mkdir -p ../out/eval/$name ../out/video/$name
for s in $(seq $a $b); do [ -f ../out/eval/$name/runs_${s}_${s}.json ] || echo $s; done | \
  xargs -P $J -I{} sh -c "../.venv/bin/python match3v3.py --seeds {} {} --name $name $X --video ../out/video/$name/seed{}.mp4 > ../out/eval/$name/log.{} 2>&1"
../.venv/bin/python match3v3.py --name $name --merge > /dev/null
../.venv/bin/python pick_match.py $name > ../out/eval/$name/pick.md 2>&1
echo done
