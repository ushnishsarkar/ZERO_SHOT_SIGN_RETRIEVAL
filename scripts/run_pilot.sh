#!/bin/bash
# Pilot: all 7 arms x uniformity {0, 0.1}, seed 0, run sequentially.
# Re-running resumes unfinished runs and skips finished ones.
cd "$(dirname "$0")/.."
for unif in 0 0.1; do
  for arm in S-G E-G H-G S-P E-P H-P H-F; do
    run="runs/${arm}_u${unif}_s0"
    if [ -f "$run/results.json" ]; then echo "skip $run"; continue; fi
    echo "$(date '+%F %T') start $run"
    python -u train.py --arm "$arm" --unif "$unif" --seed 0 --resume > /dev/null 2> "runs/${arm}_u${unif}_s0.err" \
      || echo "$(date '+%F %T') FAILED $run (see $run.err)"
    echo "$(date '+%F %T') end $run"
  done
done
echo "$(date '+%F %T') pilot complete"
