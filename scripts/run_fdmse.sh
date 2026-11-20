#!/bin/bash
# FDMSE-ISL300 as a seventh target: index + cache, then the transfer-table models first, the DTW
# references, and finally every other run. Each step skips work already done, so it can be rerun.
cd "$(dirname "$0")/.."
E=${EXTRACT_PYTHON:-python}
D=${FDMSE_DIR:?set FDMSE_DIR to the FDMSE-ISL300 working directory}
set -e
echo "$(date '+%F %T') index + cache"
$E extract_fdmse.py --data-dir $D --index
[ -f cache/fdmse_meta.json ] || python -u prep.py --datasets fdmse --workers 16
echo "$(date '+%F %T') references + transfer-table encoders"
python -u eval_fdmse.py --references --runs runs/untrained_S-G_s0 \
  runs/S-G_u0_s{0,1,2} runs/S-G_u0_Linfonce_s{0,1,2} runs/H-G_u0_Linfonce_X_s{0,1,2}
for k in isa ndtw; do
  echo "$(date '+%F %T') dtw $k"
  python -u dtw_baseline.py --kind $k --populations fdmse
done
echo "$(date '+%F %T') all runs"
python -u eval_fdmse.py --all
echo "$(date '+%F %T') fdmse complete"
