#!/bin/bash
# Plan deviation D27 (completing the factorial grid), two parallel queues. 
#   scripts/run_d27.sh a   (forward order)      scripts/run_d27.sh b   (reverse order)
# A run is claimed with an atomic mkdir in runs/.grid_lock, so the queues never train the same run.
# The second queue to finish appends "D27 complete" to runs/grid_queue.log.
cd "$(dirname "$0")/.."
Q=$1; mkdir -p runs/.grid_lock
tags=(); argv=()
block() {  # source mask loss
  src=$1; mask=$2; loss=$3
  for arm in S-G S-P S-F S-T E-G E-P E-F E-T H-G H-P H-F H-T; do
    for seed in 0 1 2; do
      tag="${arm}_u0"; args="--arm $arm --seed $seed"
      [ "$loss" != supcon ] && { tag+="_L$loss"; args+=" --loss $loss"; }
      [ "$mask" = separated ] && { tag+="_X"; args+=" --part_sep"; }
      [ "$mask" = hand-link ] && { tag+="_XH"; args+=" --part_sep --hand_link"; }
      [ "$src" = autsl ] && { tag+="_SRCautsl"; args+=" --source autsl"; }
      tags+=("${tag}_s$seed"); argv+=("$args")
    done
  done
}
block asl separated proxynca
for loss in supcon infonce proxynca; do block asl hand-link $loss; done
for mask in joint separated hand-link; do for loss in supcon infonce proxynca; do block autsl $mask $loss; done; done
n=${#tags[@]}
for ((k = 0; k < n; k++)); do
  i=$k; [ "$Q" = b ] && i=$((n - 1 - k))
  tag=${tags[$i]}
  if [ -f "runs/$tag/results.json" ]; then continue; fi
  mkdir "runs/.grid_lock/$tag" 2>/dev/null || continue
  echo "$(date '+%F %T') [$Q] start runs/$tag"
  python -u train.py ${argv[$i]} --out runs/$tag --resume > "runs/$tag.log" 2> "runs/$tag.err" || echo "$(date '+%F %T') [$Q] FAILED runs/$tag"
  echo "$(date '+%F %T') [$Q] end runs/$tag"
done
touch "runs/.grid_lock/done_$Q"
if [ -e runs/.grid_lock/done_a ] && [ -e runs/.grid_lock/done_b ]; then
  grep -q "D27 complete" runs/grid_queue.log || echo "$(date '+%F %T') D27 complete" >> runs/grid_queue.log
fi
echo "$(date '+%F %T') [$Q] queue finished"
