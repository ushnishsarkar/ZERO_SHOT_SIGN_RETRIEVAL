#!/bin/bash
# Keep finished runs current with the evaluation while the study queue runs.
cd "$(dirname "$0")/.."
until grep -q "study complete" runs/study_queue.log 2>/dev/null; do
  python backfill_targets.py
  sleep 1200
done
python backfill_targets.py
echo "$(date '+%F %T') backfill complete"
