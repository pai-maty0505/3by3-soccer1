#!/bin/bash
# 狙う所を変える試験を種 1〜48 で動かす（4 つずつ 12 本を同時に）。  bash scripts/aim.sh kick aim_kick
FRAME=${1:-kick}; NAME=${2:-aim_$FRAME}; BALL=${3:-eyes}
cd "$(dirname "$0")/.."
rm -f out/eval/$NAME/runs_*.json
seq 1 4 45 | xargs -P 12 -I{} bash -c 'OMP_NUM_THREADS=1 .venv/bin/python scripts/aim.py --frame '"$FRAME"' --ball '"$BALL"' --name '"$NAME"' --seeds {} $(({}+3)) > /dev/null 2>&1'
.venv/bin/python scripts/aim.py --merge --name $NAME
