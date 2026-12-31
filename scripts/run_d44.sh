#!/bin/bash
# D44: within-part attention in layers 1-3, joint attention in layer 4 (LF4).
cd "$(dirname "$0")/.."
go() {  # tag, then train.py args
  tag=$1; shift
  if [ -f "runs/$tag/results.json" ]; then echo "skip runs/$tag"; return; fi
  echo "$(date '+%F %T') start runs/$tag"
  python -u train.py "$@" --out runs/$tag --resume > "runs/$tag.log" 2> "runs/$tag.err" || echo "$(date '+%F %T') FAILED runs/$tag"
  echo "$(date '+%F %T') end runs/$tag"
}
for seed in 0 1 2; do
  go H-G_u0_Linfonce_X_LF4_s$seed --arm H-G --loss infonce --part_sep --late_joint_last --seed $seed
done
echo "$(date '+%F %T') D44 complete"
