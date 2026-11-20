#!/bin/bash
# Plan deviation D18 (clips per sign versus signs per batch). 
cd "$(dirname "$0")/.."
go() {  # tag, then train.py args
  tag=$1; shift
  if [ -f "runs/$tag/results.json" ]; then echo "skip runs/$tag"; return; fi
  echo "$(date '+%F %T') start runs/$tag"
  python -u train.py "$@" --out runs/$tag --resume > "runs/$tag.log" 2> "runs/$tag.err" || echo "$(date '+%F %T') FAILED runs/$tag"
  echo "$(date '+%F %T') end runs/$tag"
}
for seed in 0 1 2; do
  go S-G_u0_K4_P16_s$seed --arm S-G --K 4 --P 16 --seed $seed
  go S-G_u0_K8_P32_s$seed --arm S-G --K 8 --P 32 --seed $seed
  go S-G_u0_Linfonce_K8_P32_s$seed --arm S-G --loss infonce --K 8 --P 32 --seed $seed
done
echo "$(date '+%F %T') D18 complete"
