#!/bin/bash
# M0：仮の試合を、目で測る形で種 A〜B（終わっていない種だけ）を J 本ずつ動かしてまとめ、種 V の試合を動画にする。残りの引数は match3v3.py へ
#   systemd-run --user --unit=t3-m0 bash scripts/auto/m0_eval.sh m0_v1 1 48 1 [--kicker_weights out/train/s1k/model_600.pth]
name=$1; a=$2; b=$3; v=$4; shift 4; X="$*"; J=${J:-8}
cd "$(dirname "$0")/../../scripts"
mkdir -p ../out/eval/$name ../out/video
for s in $(seq $a $b); do [ -f ../out/eval/$name/runs_${s}_${s}.json ] || echo $s; done | \
  xargs -P $J -I{} sh -c "../.venv/bin/python match3v3.py --seeds {} {} --name $name $X > ../out/eval/$name/log.{} 2>&1"
../.venv/bin/python match3v3.py --name $name --merge
[ -n "$v" ] && [ ! -f ../out/video/${name}_seed$v.mp4 ] && \
  ../.venv/bin/python match3v3.py --seeds $v $v --name ${name}_video $X --video ../out/video/${name}_seed$v.mp4 > ../out/eval/$name/log.video 2>&1
echo done
