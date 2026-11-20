#!/bin/bash
# Plan deviation D3: temperature-initialisation sensitivity of the loss result (S-G, SupCon vs InfoNCE).
cd "$(dirname "$0")/.."
for seed in 0 1 2; do
  for tau in 0.05 0.2; do
    for loss in supcon infonce; do
      tag="S-G_u0$([ $loss != supcon ] && echo _L$loss)_T${tau}_s${seed}"
      if [ -f "runs/$tag/results.json" ]; then echo "skip runs/$tag"; continue; fi
      echo "$(date '+%F %T') start runs/$tag"
      python -u train.py --arm S-G --loss $loss --init_tau $tau --seed $seed --resume \
        > "runs/$tag.log" 2> "runs/$tag.err" || echo "$(date '+%F %T') FAILED runs/$tag"
      echo "$(date '+%F %T') end runs/$tag"
    done
  done
done
echo "$(date '+%F %T') tau sweep complete"
