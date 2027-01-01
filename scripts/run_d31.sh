#!/bin/bash
# D31-D33: H-G, InfoNCE, separated attention, trained on the ASL-Citizen train and test splits; D32 continues D31
# (needs its last.pt, which training writes and the release does not include); D33 trains 80 epochs from scratch.
cd "$(dirname "$0")/.."
go() {  # tag, then train.py args
  tag=$1; shift
  if [ -f "runs/$tag/results.json" ]; then echo "skip runs/$tag"; return; fi
  echo "$(date '+%F %T') start runs/$tag"
  python -u train.py "$@" --out runs/$tag --resume > "runs/$tag.log" 2> "runs/$tag.err" || echo "$(date '+%F %T') FAILED runs/$tag"
  echo "$(date '+%F %T') end runs/$tag"
}
T=H-G_u0_Linfonce_X_TRtrain+test
A="--arm H-G --loss infonce --part_sep --train_splits train,test"
for seed in 0 1 2; do
  go ${T}_s$seed $A --seed $seed
  go ${T}_CONT_ES5_s$seed $A --seed $seed --init_from runs/${T}_s$seed --epochs 80 --lr 1e-4 --warmup 300 --es_patience 5 --es_delta 0.03
  go ${T}_E80_s$seed $A --seed $seed --epochs 80
done
