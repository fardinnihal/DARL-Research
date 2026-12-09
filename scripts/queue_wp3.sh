#!/bin/zsh
# Runs after queue_wp1_wp2.sh. (1) exploratory WP2 diagnostics under LayerNorm; (2) WP3 (PREREG_WP3.md)
cd ~/DARL-Research; source .venv/bin/activate
until grep -q QUEUE_DONE results/wp1_wp2.log; do sleep 60; done
python scripts/tier_run.py --tier c --seeds 0-9 --workers 10 --name tier_c_wp2_ln --tasks randlabel_hard cifar_randlabel \
  --override '{"diag":true,"norm":"layer"}' --arms ReLU ReLU-ReDo LReLU-0.3 DARL-B-tuned DARL-S-tuned
python scripts/tier_run.py --tier rlc --seeds 0-4 --workers 10 --name tier_rlc --tasks continual \
  --arms ReLU ReLU-ReDo LReLU-0.3 DARL-B-tuned
echo QUEUE_DONE
