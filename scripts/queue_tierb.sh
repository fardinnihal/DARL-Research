#!/bin/zsh
# proposal/PREREG_BASELINES.md B3: Tier B completion on MPS
cd ~/DARL-Research; source .venv/bin/activate
python scripts/tier_run.py --tier b --tasks plain --arms ReLU DARL-B-tuned ReLU-ReDo DARL-B LReLU-0.01 PReLU --seeds 0-9 --workers 2
python scripts/tier_run.py --tier b --tasks bn --arms ReLU DARL-B-tuned PReLU LReLU-0.01 --seeds 0-4 --workers 2
python scripts/tier_run.py --tier b --tasks plain --arms GELU RReLU Shuffle Random-iid --seeds 0-4 --workers 2
echo QUEUE_DONE
