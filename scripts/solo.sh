#!/bin/bash
# 1 体の試験を種 1〜48 で動かす（4 つずつ 12 本を同時に）。  bash scripts/solo.sh eyes solo_eyes
# 基準（1.3）を見る時は種 201〜300：S0=201 S1=300 bash scripts/solo.sh eyes p2zb_100_stand201 "--weights ... --stand"
BALL=${1:-eyes}; NAME=${2:-solo_$BALL}; EXTRA=${3:-}; S0=${S0:-1}; S1=${S1:-48}
cd "$(dirname "$0")/.."
rm -f out/eval/$NAME/runs_*.json
seq $S0 4 $((S1 - 3)) | xargs -P 12 -I{} bash -c 'OMP_NUM_THREADS=1 .venv/bin/python scripts/solo.py --ball '"$BALL"' --name '"$NAME"' '"$EXTRA"' --seeds {} $(({}+3)) > /dev/null 2>&1'
.venv/bin/python scripts/solo.py --merge --name $NAME
