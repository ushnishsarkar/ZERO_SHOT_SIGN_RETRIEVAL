#!/bin/bash
# Plan deviations D11-D13 (controls). 
cd "$(dirname "$0")/.."
go() {  # tag, then train.py args
  tag=$1; shift
  if [ -f "runs/$tag/results.json" ]; then echo "skip runs/$tag"; return; fi
  echo "$(date '+%F %T') start runs/$tag"
  python -u train.py "$@" --resume > "runs/$tag.log" 2> "runs/$tag.err" || echo "$(date '+%F %T') FAILED runs/$tag"
  echo "$(date '+%F %T') end runs/$tag"
}
for seed in 0 1 2; do
  # D11: hyperbolic heads with c fixed at 1 (E's clipping bound)
  for arm in H-G H-P H-T; do go ${arm}_u0_Linfonce_C1_s$seed --arm $arm --loss infonce --fix_c --seed $seed; done
  go H-G_u0_Linfonce_X_C1_s$seed --arm H-G --loss infonce --part_sep --fix_c --seed $seed
  # D13: retrained part models (S-G SupCon)
  go S-G_u0_NOhands_s$seed --arm S-G --drop hands --seed $seed
  go S-G_u0_NObody_s$seed --arm S-G --drop body --seed $seed
  # D12: positives per anchor at a fixed batch of 128 clips
  go S-G_u0_K2_s$seed --arm S-G --K 2 --P 64 --seed $seed
  go S-G_u0_K8_s$seed --arm S-G --K 8 --P 16 --seed $seed
  go S-G_u0_Linfonce_K8_s$seed --arm S-G --loss infonce --K 8 --P 16 --seed $seed
done
go S-G_u0_Linfonce_K2_s0 --arm S-G --loss infonce --K 2 --P 64 --seed 0
echo "$(date '+%F %T') revision controls complete"
