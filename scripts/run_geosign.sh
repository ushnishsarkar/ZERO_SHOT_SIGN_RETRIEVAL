#!/bin/bash
# Geo-Sign-faithful arms (token attention H-T, regulariser G-R), both with
# Geo-Sign's learnable negative margin, seed 0. Waits for the pilot queue.
cd "$(dirname "$0")/.."
until grep -q "pilot complete" runs/pilot_queue.log 2>/dev/null; do sleep 60; done
for unif in 0 0.1; do
  for arm in H-T G-R; do
    run="runs/${arm}_u${unif}_m0.3_s0"
    if [ -f "$run/results.json" ]; then echo "skip $run"; continue; fi
    echo "$(date '+%F %T') start $run"
    python -u train.py --arm "$arm" --unif "$unif" --margin 0.3 --seed 0 --resume > /dev/null 2> "$run.err" \
      || echo "$(date '+%F %T') FAILED $run (see $run.err)"
    echo "$(date '+%F %T') end $run"
  done
done
echo "$(date '+%F %T') geosign complete"
