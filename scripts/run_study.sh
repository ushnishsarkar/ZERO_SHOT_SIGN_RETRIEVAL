#!/bin/bash
# Full study: loss {supcon, infonce, proxynca} x geometry {S, E, H} x
# aggregation {G, P, F, T} x 3 seeds, evaluated on all 7 target populations,
# plus an embedding-dimension sweep. Ordered so the central comparisons land
# first:
#   1   supcon, all 12 arms                         (main geometry x aggregation)
#   1b  dimension sweep, supcon: S/E/H-P at D in {8, 32, 256} and S/E/H-G at
#       D in {24, 96, 384}, so global and part heads are also compared at equal
#       total size (G at 3D vs P at D per part; 128 exists from phase 1)
#   2   infonce / proxynca on G and P arms          (loss x geometry, global vs parts)
#   3   infonce / proxynca on F and T arms          (completes the loss factorial)
#   4   uniformity 0.1 ablation, supcon, all arms
#   5   Geo-Sign margin 0.3: H-T and G-R
# Finished runs (results.json) are skipped; target populations missing from
# runs trained before they were added are back-filled at the start and end.
cd "$(dirname "$0")/.."
while pgrep -f "python -u train.py --arm" > /dev/null; do sleep 60; done
run_one() {  # arm unif margin loss seed [dim]
  local dim=${6:-128}
  local tag="${1}_u${2}"; [ "$3" != 0 ] && tag="${tag}_m${3}"; [ "$4" != supcon ] && tag="${tag}_L${4}"
  [ "$dim" != 128 ] && tag="${tag}_D${dim}"
  local run="runs/${tag}_s${5}"
  if [ -f "$run/results.json" ]; then echo "skip $run"; return; fi
  echo "$(date '+%F %T') start $run"
  python -u train.py --arm "$1" --unif "$2" --margin "$3" --loss "$4" --seed "$5" --dim "$dim" --resume \
    > /dev/null 2> "$run.err" || echo "$(date '+%F %T') FAILED $run (see $run.err)"
  echo "$(date '+%F %T') end $run"
}
GP="S-G E-G H-G S-P E-P H-P"; FT="S-F E-F H-F S-T E-T H-T"
for seed in 0 1 2; do for arm in $GP $FT; do run_one $arm 0 0 supcon $seed; done; done
echo "$(date '+%F %T') phase 1 complete"
for seed in 0 1 2; do
  for pair in "8 24" "32 96" "256 384"; do
    set -- $pair
    for g in S E H; do run_one $g-P 0 0 supcon $seed $1; run_one $g-G 0 0 supcon $seed $2; done
  done
done
echo "$(date '+%F %T') phase 1b complete"
for seed in 0 1 2; do for loss in infonce proxynca; do for arm in $GP; do run_one $arm 0 0 $loss $seed; done; done; done
echo "$(date '+%F %T') phase 2 complete"
for seed in 0 1 2; do for loss in infonce proxynca; do for arm in $FT; do run_one $arm 0 0 $loss $seed; done; done; done
echo "$(date '+%F %T') phase 3 complete"
for seed in 0 1 2; do for arm in $GP $FT; do run_one $arm 0.1 0 supcon $seed; done; done
echo "$(date '+%F %T') phase 4 complete"
for seed in 0 1 2; do for arm in H-T G-R; do run_one $arm 0 0.3 supcon $seed; done; done
python backfill_targets.py
echo "$(date '+%F %T') study complete"
