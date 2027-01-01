#!/bin/bash
# D40, D42: the H-G recipe (InfoNCE, separated attention) with one change each.
cd "$(dirname "$0")/.."
go() {  # tag, then train.py args
  tag=$1; shift
  if [ -f "runs/$tag/results.json" ]; then echo "skip runs/$tag"; return; fi
  echo "$(date '+%F %T') start runs/$tag"
  python -u train.py "$@" --out runs/$tag --resume > "runs/$tag.log" 2> "runs/$tag.err" || echo "$(date '+%F %T') FAILED runs/$tag"
  echo "$(date '+%F %T') end runs/$tag"
}
B=H-G_u0_Linfonce
A="--arm H-G --loss infonce --part_sep"
for seed in 0 1 2; do
  for v in rel vel valid; do go ${B}_X_FD${v}_s$seed $A --feat_drop $v --seed $seed; done
  for v in temporal spatial all; do go ${B}_X_NA${v}_s$seed $A --no_aug $v --seed $seed; done
  for v in 64 256; do go ${B}_D${v}_X_s$seed $A --dim $v --seed $seed; done
  for v in 16 64; do go ${B}_X_P${v}_s$seed $A --P $v --seed $seed; done
  go ${B}_X_BBstgcn_s$seed $A --backbone stgcn --seed $seed
  go ${B}_X_BBslgcn_s$seed $A --backbone slgcn --log_extra --seed $seed
done
