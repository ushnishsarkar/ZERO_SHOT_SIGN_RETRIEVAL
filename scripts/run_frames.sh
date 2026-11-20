#!/bin/bash
# Plan deviation D10: clip-length ablation (32 and 128 frames; 64 is the main grid).
cd "$(dirname "$0")/.."
for frames in 32 128; do
  for seed in 0 1 2; do
    for cfg in "S-G supcon" "S-G infonce"; do
      set -- $cfg; arm=$1; loss=$2
      tag="${arm}_u0$([ $loss != supcon ] && echo _L$loss)_F${frames}_s${seed}"
      if [ -f "runs/$tag/results.json" ]; then echo "skip runs/$tag"; continue; fi
      echo "$(date '+%F %T') start runs/$tag"
      python -u train.py --arm $arm --loss $loss --frames $frames --seed $seed --resume \
        > "runs/$tag.log" 2> "runs/$tag.err" || echo "$(date '+%F %T') FAILED runs/$tag"
      echo "$(date '+%F %T') end runs/$tag"
    done
  done
done
for frames in 32 128; do
  for seed in 0 1 2; do
    tag="H-G_u0_Linfonce_F${frames}_X_s${seed}"
    if [ -f "runs/$tag/results.json" ]; then echo "skip runs/$tag"; continue; fi
    echo "$(date '+%F %T') start runs/$tag"
    python -u train.py --arm H-G --loss infonce --frames $frames --part_sep --seed $seed --resume \
      > "runs/$tag.log" 2> "runs/$tag.err" || echo "$(date '+%F %T') FAILED runs/$tag"
    echo "$(date '+%F %T') end runs/$tag"
  done
done
echo "$(date '+%F %T') clip-length ablation complete"
