#!/bin/bash
# Plan entry D29 (AUTSL repeats of the CE, clips-per-sign, batch-composition and temperature controls), two queues.
#   scripts/run_d29.sh a   (forward order)      scripts/run_d29.sh b   (reverse order)
# A run is claimed with an atomic mkdir in runs/.d29_lock. The second queue to finish appends "D29 complete".
cd "$(dirname "$0")/.."
Q=$1; mkdir -p runs/.d29_lock
tags=(); argv=()
add() { tags+=("$1"); shift; argv+=("$* --source autsl"); }
for seed in 0 1 2; do
  add S-G_u0_Lce_SRCautsl_s$seed --arm S-G --loss ce --seed $seed
  add E-G_u0_Lce_SRCautsl_s$seed --arm E-G --loss ce --seed $seed
  add S-G_u0_K2_P64_SRCautsl_s$seed --arm S-G --K 2 --P 64 --seed $seed
  add S-G_u0_K8_P16_SRCautsl_s$seed --arm S-G --K 8 --P 16 --seed $seed
  add S-G_u0_Linfonce_K8_P16_SRCautsl_s$seed --arm S-G --loss infonce --K 8 --P 16 --seed $seed
  add S-G_u0_K4_P16_SRCautsl_s$seed --arm S-G --K 4 --P 16 --seed $seed
  add S-G_u0_K8_P32_SRCautsl_s$seed --arm S-G --K 8 --P 32 --seed $seed
  add S-G_u0_Linfonce_K8_P32_SRCautsl_s$seed --arm S-G --loss infonce --K 8 --P 32 --seed $seed
  for tau in 0.05 0.2; do
    add S-G_u0_T${tau}_SRCautsl_s$seed --arm S-G --init_tau $tau --seed $seed
    add S-G_u0_Linfonce_T${tau}_SRCautsl_s$seed --arm S-G --loss infonce --init_tau $tau --seed $seed
  done
done
add S-G_u0_Linfonce_K2_P64_SRCautsl_s0 --arm S-G --loss infonce --K 2 --P 64 --seed 0
n=${#tags[@]}
for ((k = 0; k < n; k++)); do
  i=$k; [ "$Q" = b ] && i=$((n - 1 - k))
  tag=${tags[$i]}
  if [ -f "runs/$tag/results.json" ]; then continue; fi
  mkdir "runs/.d29_lock/$tag" 2>/dev/null || continue
  echo "$(date '+%F %T') [$Q] start runs/$tag"
  python -u train.py ${argv[$i]} --out runs/$tag --resume > "runs/$tag.log" 2> "runs/$tag.err" || echo "$(date '+%F %T') [$Q] FAILED runs/$tag"
  echo "$(date '+%F %T') [$Q] end runs/$tag"
done
touch "runs/.d29_lock/done_$Q"
if [ -e runs/.d29_lock/done_a ] && [ -e runs/.d29_lock/done_b ]; then
  grep -q "D29 complete" runs/d29_queue.log 2>/dev/null || echo "$(date '+%F %T') D29 complete" >> runs/d29_queue.log
fi
echo "$(date '+%F %T') [$Q] queue finished"
