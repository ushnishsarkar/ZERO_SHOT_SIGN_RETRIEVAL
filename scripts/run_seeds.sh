#!/bin/bash
# Seed replication of the pilot's leading arms (no uniformity): seeds 1 and 2
# join the existing seed-0 runs so the geometry contrasts can be tested
# across seeds. Seed-major order, so a full extra seed lands first.
cd "$(dirname "$0")/.."
for seed in 1 2; do
  for spec in "S-G 0" "S-P 0" "E-P 0" "H-P 0" "H-F 0" "H-T 0.3"; do
    set -- $spec; arm=$1; margin=$2
    tag="${arm}_u0"; [ "$margin" != 0 ] && tag="${tag}_m${margin}"
    run="runs/${tag}_s${seed}"
    if [ -f "$run/results.json" ]; then echo "skip $run"; continue; fi
    echo "$(date '+%F %T') start $run"
    python -u train.py --arm "$arm" --unif 0 --margin "$margin" --seed "$seed" --resume > /dev/null 2> "$run.err" \
      || echo "$(date '+%F %T') FAILED $run (see $run.err)"
    echo "$(date '+%F %T') end $run"
  done
done
echo "$(date '+%F %T') seeds complete"
