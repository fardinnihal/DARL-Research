#!/bin/zsh
# Held-out tuning of the CBP replacement rate (seeds 100-102, never used for evaluation).
cd ~/DARL-Research; source .venv/bin/activate
for r in 1e-4 1e-3 3e-3 1e-2; do
  python scripts/tier_run.py --tier c --name tier_c_cbp_tune_$r --tasks randlabel_hard cifar_randlabel --arms ReLU-CBP \
    --seeds 100-102 --workers 3 --override "{\"cbp_rate\": $r}"
done
echo QUEUE_DONE
