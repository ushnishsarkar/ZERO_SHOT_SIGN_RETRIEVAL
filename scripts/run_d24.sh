#!/bin/bash
# Plan deviation D24 (hand-hand attention kept, body isolated).
cd "$(dirname "$0")/.."
go() {  # tag, then train.py args
  tag=$1; shift
  if [ -f "runs/$tag/results.json" ]; then echo "skip runs/$tag"; return; fi
  echo "$(date '+%F %T') start runs/$tag"
  python -u train.py "$@" --out runs/$tag --resume > "runs/$tag.log" 2> "runs/$tag.err" || echo "$(date '+%F %T') FAILED runs/$tag"
  echo "$(date '+%F %T') end runs/$tag"
}
for seed in 0 1 2; do
  go S-G_u0_XH_s$seed --arm S-G --part_sep --hand_link --seed $seed
  go H-G_u0_Linfonce_XH_s$seed --arm H-G --loss infonce --part_sep --hand_link --seed $seed
done
echo "$(date '+%F %T') D24 complete"
