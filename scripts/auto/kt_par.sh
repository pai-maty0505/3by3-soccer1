#!/bin/bash
# キーパー単体の試験（keeper_test.py）を、種 A〜B を J 本に分けて動かしてまとめる。残りの引数は keeper_test.py へ
#   systemd-run --user --unit=t3-kt bash scripts/auto/kt_par.sh kt_p2zb_100 1 48 --weights out/train/p2zb/model_100.pth
name=$1; a=$2; b=$3; shift 3; X="$*"; J=${J:-12}
cd "$(dirname "$0")/../../scripts"
mkdir -p ../out/eval/$name
for s in $(seq $a $b); do [ -f ../out/eval/$name/kt_${s}_${s}.json ] || echo $s; done | \
  xargs -P $J -I{} sh -c "../.venv/bin/python keeper_test.py --seeds {} {} --name $name $X > ../out/eval/$name/log.{} 2>&1"
../.venv/bin/python keeper_test.py --name $name --merge
