#!/bin/bash
# 1 対 1 の試験を種 1〜48 で動かす（4 つずつ 12 本を同時に）。  bash scripts/duel.sh duel
NAME=${1:-duel}
cd "$(dirname "$0")/.."
rm -f out/eval/$NAME/runs_*.json
seq 1 4 45 | xargs -P 12 -I{} bash -c 'OMP_NUM_THREADS=1 .venv/bin/python scripts/duel.py --name '"$NAME"' --seeds {} $(({}+3)) > /dev/null 2>&1'
.venv/bin/python scripts/duel.py --merge --name $NAME
