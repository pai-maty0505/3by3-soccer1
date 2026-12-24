#!/bin/bash
# S1 のキッカーの重みができるのを待って、6 体の試合（種 1〜48、truth）で測る。名前は m0s1_<学習の名前>_<回数>
#   bash scripts/auto/m0s1_eval.sh s1p/model_600 s1q/model_600
#   M0_FIX=band,areawait,mix,prestand SUFFIX=_v4 bash scripts/auto/m0s1_eval.sh s1w/model_600
cd "$(dirname "$0")/../.."
R=$(pwd)
for w in "$@"; do
  while [ ! -f out/train/$w.pth ]; do sleep 60; done
  sleep 30
  n=m0s1_$(echo $w | tr / _)${SUFFIX:-}   # SUFFIX：頭脳の設定（M0_FIX）を変えて測る時に、名前に足す
  [ -f out/eval/$n/summary.md ] && continue
  mkdir -p out/eval/$n
  ( cd scripts && seq 1 48 | xargs -P ${J:-10} -I{} sh -c "../.venv/bin/python match3v3.py --seeds {} {} --name $n --ball truth --kicker_weights out/train/$w.pth > ../out/eval/$n/log.{} 2>&1"
    ../.venv/bin/python match3v3.py --name $n --merge )
done
