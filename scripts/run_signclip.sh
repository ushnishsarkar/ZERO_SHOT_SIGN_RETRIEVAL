#!/bin/bash
# D15 (the analysis plan): SignCLIP's ASL-Citizen recipe on our archives, seeds 0-2.
# Per seed: train (fairseq), SignCLIP's own ASL-Citizen test (fidelity check), embed every dataset, score with our
# protocols. Log: runs/run_signclip.log
cd "$(dirname "$0")/.."
SC=${SIGNCLIP_ENV_BIN:?set SIGNCLIP_ENV_BIN to the bin directory of the SignCLIP environment}
MMPT=third_party/signclip-fairseq/examples/MMPT
export TF_CPP_MIN_LOG_LEVEL=3
for s in 0 1 2; do
  run=runs/SignCLIP_noface_s$s
  mkdir -p $run
  if [ ! -f $MMPT/runs/hypret/asl_citizen_scratch_noface_s$s/train.done ]; then
    echo "$(date '+%F %T') train s$s"
    (cd $MMPT && PATH=$SC:$PATH python locallaunch.py projects/retri/hypret/asl_citizen_scratch_noface_s$s.yaml \
        --jobtype local_single > runs/hypret/train_s$s.log 2>&1) \
      && grep -q "done training" $MMPT/runs/hypret/train_s$s.log \
      && touch $MMPT/runs/hypret/asl_citizen_scratch_noface_s$s/train.done || { echo "FAILED train s$s"; continue; }
  fi
  echo "$(date '+%F %T') fidelity test s$s"
  (cd $MMPT && PATH=$SC:$PATH python locallaunch.py projects/retri/hypret/test_asl_citizen_scratch_noface_s$s.yaml \
      --jobtype local_predict > runs/hypret/test_s$s.log 2>&1) || echo "FAILED test s$s"
  cp $MMPT/runs/hypret/train_s$s.log $MMPT/runs/hypret/test_s$s.log $run/ 2>/dev/null
  echo "$(date '+%F %T') embed s$s"
  $SC/python signclip/embed_signclip.py --seed $s > $run/embed.log 2>&1 || { echo "FAILED embed s$s"; continue; }
  echo "$(date '+%F %T') score s$s"
  python signclip/score_signclip.py --seed $s > $run/score.log 2>&1 || echo "FAILED score s$s"
done
echo "$(date '+%F %T') signclip complete"
