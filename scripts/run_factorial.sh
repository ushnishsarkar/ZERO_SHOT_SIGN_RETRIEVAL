#!/bin/bash
# Full factorial: geometry {S, E, H} x aggregation {G, P, F, T}, 3 seeds.
#   phase A  no uniformity, no margin (the main comparison)
#   phase B  uniformity 0.1 (ablation)
#   phase C  Geo-Sign-faithful extras with margin 0.3: H-T and G-R
# Seed-major within each phase so complete seeds land first. Finished runs
# (results.json) are skipped. Waits for any hypret training already running.
cd "$(dirname "$0")/.."
while pgrep -f "python -u train.py --arm" > /dev/null; do sleep 60; done
ARMS="S-G E-G H-G S-P E-P H-P S-F E-F H-F S-T E-T H-T"
run_one() {  # arm unif margin seed
  local tag="${1}_u${2}"; [ "$3" != 0 ] && tag="${tag}_m${3}"
  local run="runs/${tag}_s${4}"
  if [ -f "$run/results.json" ]; then echo "skip $run"; return; fi
  echo "$(date '+%F %T') start $run"
  python -u train.py --arm "$1" --unif "$2" --margin "$3" --seed "$4" --resume > /dev/null 2> "$run.err" \
    || echo "$(date '+%F %T') FAILED $run (see $run.err)"
  echo "$(date '+%F %T') end $run"
}
for unif in 0 0.1; do
  for seed in 0 1 2; do
    for arm in $ARMS; do run_one "$arm" "$unif" 0 "$seed"; done
  done
  echo "$(date '+%F %T') phase unif=$unif complete"
done
for seed in 0 1 2; do
  for arm in H-T G-R; do run_one "$arm" 0 0.3 "$seed"; done
done
echo "$(date '+%F %T') factorial complete"
