#!/bin/bash
# Learning-free DTW baselines on the six target populations (trial protocols only).
cd "$(dirname "$0")/.."
for k in ndtw isa; do
  echo "$(date '+%F %T') start $k"
  python -u dtw_baseline.py --kind $k || echo "$(date '+%F %T') FAILED $k"
  echo "$(date '+%F %T') end $k"
done
echo "$(date '+%F %T') dtw baselines complete"
