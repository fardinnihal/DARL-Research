#!/bin/zsh
cd ~/DARL-Research; source .venv/bin/activate
python scripts/tier_run.py --tier b --tasks plain --arms ReLU DARL-B-tuned ReLU-ReDo DARL-B LReLU-0.01 PReLU --seeds 0-9 --workers 2 --name tier_b_final
python scripts/tier_run.py --tier b --tasks plain --arms GELU RReLU Shuffle Random-iid --seeds 0-4 --workers 2 --name tier_b_final
python scripts/tier_run.py --tier b --tasks bn --arms ReLU DARL-B-tuned PReLU LReLU-0.01 ReLU-ReDo --seeds 0-4 --workers 2 --name tier_b_final
echo QUEUE_DONE
