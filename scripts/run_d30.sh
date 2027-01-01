#!/bin/bash
# Plan entry D30 (matched training subsets; ProxyNCA++ clips per sign), two queues.
#   scripts/run_d30.sh a   (forward order)      scripts/run_d30.sh b   (reverse order)
# A run is claimed with an atomic mkdir in runs/.d30_lock. The second queue to finish appends "D30 complete".
cd "$(dirname "$0")/.."
Q=$1; mkdir -p runs/.d30_lock
tags=(); argv=()
add() { tags+=("$1"); shift; argv+=("$*"); }
for seed in 0 1 2; do
  for L in supcon infonce proxynca ce; do
    sfx=""; [ $L != supcon ] && sfx="_L$L"
    add S-G_u0${sfx}_V226_s$seed --arm S-G --loss $L --n_signs 226 --seed $seed
    add S-G_u0${sfx}_SRCautsl_M15_s$seed --arm S-G --loss $L --source autsl --max_per_sign 15 --seed $seed
  done
  for src in asl autsl; do
    ssfx=""; [ $src = autsl ] && ssfx="_SRCautsl"
    add S-G_u0_Lproxynca_K2_P64${ssfx}_s$seed --arm S-G --loss proxynca --K 2 --P 64 --source $src --seed $seed
    add S-G_u0_Lproxynca_K8_P16${ssfx}_s$seed --arm S-G --loss proxynca --K 8 --P 16 --source $src --seed $seed
  done
done
n=${#tags[@]}
for ((k = 0; k < n; k++)); do
  i=$k; [ "$Q" = b ] && i=$((n - 1 - k))
  tag=${tags[$i]}
  if [ -f "runs/$tag/results.json" ]; then continue; fi
  mkdir "runs/.d30_lock/$tag" 2>/dev/null || continue
  echo "$(date '+%F %T') [$Q] start runs/$tag"
  python -u train.py ${argv[$i]} --out runs/$tag --resume > "runs/$tag.log" 2> "runs/$tag.err" || echo "$(date '+%F %T') [$Q] FAILED runs/$tag"
  echo "$(date '+%F %T') [$Q] end runs/$tag"
done
touch "runs/.d30_lock/done_$Q"
if [ -e runs/.d30_lock/done_a ] && [ -e runs/.d30_lock/done_b ]; then
  grep -q "D30 complete" runs/d30_queue.log 2>/dev/null || echo "$(date '+%F %T') D30 complete" >> runs/d30_queue.log
fi
echo "$(date '+%F %T') [$Q] queue finished"
