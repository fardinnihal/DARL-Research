#!/bin/zsh
# Tier D (Transformer, MPS). H4: DARL-anneal over the last 10% of iterations (fixed a priori).
cd ~/DARL-Research; source .venv/bin/activate
python scripts/tier_run.py --tier d --name tier_d --tasks shakespeare_small --seeds 0-5 --workers 2 \
  --arms ReLU GELU DARL-B DARL-B-tuned
python scripts/tier_run.py --tier d --name tier_d_anneal --tasks shakespeare_small --seeds 0-5 --workers 2 \
  --arms DARL-B DARL-B-tuned --override '{"anneal_frac": 0.1}'
echo QUEUE_DONE
