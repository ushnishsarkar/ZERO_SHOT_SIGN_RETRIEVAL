#!/bin/bash
# Plan deviation D5: H-F ProxyNCA++ with proxy lr multiplier 1 (vs 10), 3 seeds.
cd "$(dirname "$0")/.."
for seed in 0 1 2; do
  tag="H-F_u0_Lproxynca_PL1_s${seed}"
  if [ -f "runs/$tag/results.json" ]; then echo "skip runs/$tag"; continue; fi
  echo "$(date '+%F %T') start runs/$tag"
  python -u train.py --arm H-F --loss proxynca --proxy_lr_mult 1 --seed $seed --resume --out "runs/$tag" \
    > "runs/$tag.log" 2> "runs/$tag.err" || echo "$(date '+%F %T') FAILED runs/$tag"
  echo "$(date '+%F %T') end runs/$tag"
done
echo "$(date '+%F %T') D5 complete"
