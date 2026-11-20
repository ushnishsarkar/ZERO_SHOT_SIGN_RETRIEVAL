#!/bin/bash
# Plan deviations D6 (part-separated encoder, seeds 0-2) and D7 (seeds 3-7), both losses.
# Order: D6 SupCon, D7 SupCon, D6 InfoNCE, D7 InfoNCE. Re-running skips finished runs.
cd "$(dirname "$0")/.."
ARMS="S-G E-G H-G S-P E-P H-P S-F E-F H-F S-T E-T H-T"
one() {  # loss sep seed arm
  local loss=$1 sep=$2 seed=$3 arm=$4
  local tag="${arm}_u0" args="--arm $arm --seed $seed --resume"
  [ "$loss" != supcon ] && { tag+="_L${loss}"; args+=" --loss $loss"; }
  [ "$sep" = 1 ] && { tag+="_X"; args+=" --part_sep"; }
  tag+="_s${seed}"
  if [ -f "runs/$tag/results.json" ]; then echo "skip runs/$tag"; return; fi
  echo "$(date '+%F %T') start runs/$tag"
  python -u train.py $args > "runs/$tag.log" 2> "runs/$tag.err" || echo "$(date '+%F %T') FAILED runs/$tag"
  echo "$(date '+%F %T') end runs/$tag"
}
for loss in supcon infonce; do
  for seed in 0 1 2; do for arm in $ARMS; do one $loss 1 $seed $arm; done; done
  for seed in 3 4 5 6 7; do for arm in $ARMS; do one $loss 0 $seed $arm; done; done
done
echo "$(date '+%F %T') D6/D7 complete"
