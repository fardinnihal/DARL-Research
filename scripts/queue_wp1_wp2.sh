#!/bin/zsh
# WP1 + WP2, pre-registered in proposal/PREREG_WP1_WP2.md
cd ~/DARL-Research; source .venv/bin/activate
R="python scripts/tier_run.py --tier c --seeds 0-9 --workers 10"
# WP1 with LayerNorm (paired with results/tier_c_h5)
$=R --name tier_c_h5 --tasks randlabel_hard cifar_randlabel --override '{"norm":"layer"}' \
  --arms DARL-S-tuned DARL-S DARL-ReDo-tuned
# WP1 without normalisation (paired with results/tier_c)
$=R --tasks randlabel_hard cifar_randlabel --arms DARL-S-tuned DARL-S DARL-ReDo-tuned
# WP2 diagnostics
$=R --name tier_c_wp2 --tasks randlabel_hard cifar_randlabel --override '{"diag":true}' \
  --arms ReLU LReLU-0.3 RReLU ReLU-ReDo DARL-B DARL-B-tuned DARL-N-tuned Shuffle-tuned Inverse
echo QUEUE_DONE
