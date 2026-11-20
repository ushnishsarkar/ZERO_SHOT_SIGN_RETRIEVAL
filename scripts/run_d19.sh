#!/bin/bash
# Plan deviation D19 (training-source swap).  Starts after the D18 queue.
cd "$(dirname "$0")/.."
until grep -q "D18 complete" runs/run_d18.log 2>/dev/null; do sleep 60; done
go() {  # tag, then train.py args
  tag=$1; shift
  if [ -f "runs/$tag/results.json" ]; then echo "skip runs/$tag"; return; fi
  echo "$(date '+%F %T') start runs/$tag"
  python -u train.py "$@" --out runs/$tag --resume > "runs/$tag.log" 2> "runs/$tag.err" || echo "$(date '+%F %T') FAILED runs/$tag"
  echo "$(date '+%F %T') end runs/$tag"
}
for seed in 0 1 2; do
  go S-G_u0_SRCautsl_s$seed --arm S-G --source autsl --seed $seed
  go H-G_u0_Linfonce_X_SRCautsl_s$seed --arm H-G --loss infonce --part_sep --source autsl --seed $seed
done
echo "$(date '+%F %T') D19 complete"
