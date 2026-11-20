#!/bin/bash
# Plan deviation D9: S-G and E-G with a plain cross-entropy classifier, seeds 0-2, then the AUTSL one-shot protocol.
cd "$(dirname "$0")/.."
for arm in S-G E-G; do for seed in 0 1 2; do
  tag="${arm}_u0_Lce_s${seed}"
  if [ -f "runs/$tag/results.json" ]; then echo "skip runs/$tag"; continue; fi
  echo "$(date '+%F %T') start runs/$tag"
  python -u train.py --arm $arm --loss ce --seed $seed --resume > "runs/$tag.log" 2> "runs/$tag.err" || echo "$(date '+%F %T') FAILED runs/$tag"
  echo "$(date '+%F %T') end runs/$tag"
done; done
python -u eval_oneshot_vdd.py --runs runs/S-G_u0_Lce_s{0,1,2} runs/E-G_u0_Lce_s{0,1,2} > runs/d9_vdd.log 2>&1 || echo "FAILED vdd"
echo "$(date '+%F %T') D9 complete"
