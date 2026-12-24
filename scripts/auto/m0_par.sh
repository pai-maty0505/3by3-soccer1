#!/bin/bash
# 仮の試合を、種 A〜B（終わっていない種だけ）を J 本ずつ動かしてまとめる。残りの引数は match3v3.py へ（--ball truth など）。M0_FIX は環境変数で。
#   systemd-run --user --unit=t3-cmp -E M0_FIX=... -E J=8 bash scripts/auto/m0_par.sh <名前> 1 48 --ball truth --kicker_weights ...
name=$1; a=$2; b=$3; shift 3; X="$*"; J=${J:-8}
cd "$(dirname "$0")/../../scripts"
mkdir -p ../out/eval/$name
for s in $(seq $a $b); do [ -f ../out/eval/$name/runs_${s}_${s}.json ] || echo $s; done | \
  xargs -P $J -I{} sh -c "../.venv/bin/python match3v3.py --seeds {} {} --name $name $X > ../out/eval/$name/log.{} 2>&1"
../.venv/bin/python match3v3.py --name $name --merge > /dev/null
