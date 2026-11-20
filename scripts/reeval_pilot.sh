#!/bin/bash
# Re-score every pilot checkpoint (and an untrained-encoder baseline) with the
# v2 protocols: whole / 4+1 / 1+1, each also cross-signer, plus native splits.
cd "$(dirname "$0")/.."
until grep -q "pilot complete" runs/pilot_queue.log 2>/dev/null; do sleep 60; done
if [ ! -f runs/untrained_S-G_s0/best.pt ]; then
  mkdir -p runs/untrained_S-G_s0
  python - <<'PY'
import torch
from model import RetrievalModel
torch.manual_seed(0)
m = RetrievalModel("S-G")
cfg = {"arm": "S-G", "init_c": 1.0, "seed": 0, "untrained": True}
torch.save({"model": m.state_dict(), "epoch": -1, "config": cfg}, "runs/untrained_S-G_s0/best.pt")
PY
fi
for run in runs/untrained_S-G_s0 runs/{S-G,E-G,H-G,S-P,E-P,H-P,H-F}_u{0,0.1}_s0; do
  [ -f "$run/best.pt" ] || continue
  [ -f "$run/results_v2.json" ] && { echo "skip $run"; continue; }
  echo "$(date '+%F %T') eval $run"
  python -u evaluate.py --run "$run" > "$run/eval_v2.log" 2>&1 || echo "FAILED $run"
done
echo "$(date '+%F %T') reeval complete"
