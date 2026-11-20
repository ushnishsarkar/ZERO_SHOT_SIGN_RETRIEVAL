#!/bin/bash
# Plan deviation D16 (curvature versus norm bound, second pass). 
cd "$(dirname "$0")/.."
go() {  # tag, then train.py args
  tag=$1; shift
  if [ -f "runs/$tag/results.json" ]; then echo "skip runs/$tag"; return; fi
  echo "$(date '+%F %T') start runs/$tag"
  python -u train.py "$@" --resume > "runs/$tag.log" 2> "runs/$tag.err" || echo "$(date '+%F %T') FAILED runs/$tag"
  echo "$(date '+%F %T') end runs/$tag"
}
for seed in 0 1 2; do
  # D16b: relaxed Euclidean bound (InfoNCE)
  go E-G_u0_Linfonce_X_R4.6_s$seed --arm E-G --loss infonce --part_sep --clip_r 4.6 --seed $seed
  go E-G_u0_Linfonce_X_R1e+06_s$seed --arm E-G --loss infonce --part_sep --clip_r 1e6 --seed $seed
  go E-G_u0_Linfonce_R1e+06_s$seed --arm E-G --loss infonce --clip_r 1e6 --seed $seed
  # D16a: SupCon hyperbolic heads with c fixed at 1
  for arm in H-G H-P H-F H-T; do go ${arm}_u0_C1_s$seed --arm $arm --fix_c --seed $seed; done
done
echo "$(date '+%F %T') D16 complete"
