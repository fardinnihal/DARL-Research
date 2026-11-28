#!/bin/zsh
# Starts after the H2/H4/H5 re-tests finish. RL primary analysis (fixed a priori): per game, final
# return normalised by the ReLU mean of that game; paired Wilcoxon over all (game, seed) pairs; IQM + CI.
cd ~/DARL-Research; source .venv/bin/activate
until grep -q "phase 2" results/tier_a_anneal.log && grep -q QUEUE_DONE results/hypotheses.log; do sleep 60; done
python scripts/tier_run.py --tier c --tasks randlabel_hard cifar_randlabel randlabel permuted cifar_labelperm \
  --arms ReLU-CBP --seeds 0-9 --workers 4 > results/tier_c_cbp.log 2>&1 &
python scripts/tier_run.py --tier rl --name tier_rl --tasks breakout space_invaders asterix freeway seaquest \
  --arms ReLU ReLU-ReDo LReLU-0.3 DARL-B DARL-B-tuned --seeds 0-4 --workers 7 > results/tier_rl.log 2>&1
wait
echo QUEUE_DONE
