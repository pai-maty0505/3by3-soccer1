#!/bin/bash
# M3：最終の確かめ（README 1.3）。**1 回だけ動かす**。ユーザーが「動かしてよい」と言ってから動かすこと。
#   systemd-run --user --unit=t3-m3 --working-directory=$PWD bash scripts/auto/m3.sh m3
# 1. 3 対 3 の試合：種 101〜196 の 96 試合（目で測る）。out/eval/<名前>/summary.md
# 2. キーパー単体の試験：種 201〜300（目で測る）。out/eval/<名前>_keeper/summary.md
# 助走なしの蹴りの試験（種 201〜300）は scripts/solo.sh（S0=201 S1=300）で別に動かす。
# 重み・頭脳は match3v3.py のふつうの値（引数なし）。24 個の CPU で、試合は 10 時間ほど、キーパーの試験は 3 時間ほどかかる見込み。
name=${1:?名前（例：m3）}; J=${J:-20}
cd "$(dirname "$0")/../.."
[ -e out/eval/$name ] && { echo "out/eval/$name がもうある。最終の確かめは 1 回だけ"; exit 1; }
git rev-parse HEAD > /tmp/m3_commit.txt
J=$J bash scripts/auto/m0_eval.sh $name 101 196 ""
cp /tmp/m3_commit.txt out/eval/$name/commit.txt
J=$J bash scripts/auto/kt_par.sh ${name}_keeper 201 300
echo done
