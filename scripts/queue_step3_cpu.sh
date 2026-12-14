#!/bin/zsh
# Step 3, F2 DQN on fresh seeds 16-23 (proposal/PREREG_STEP3.md). CPU.
cd ~/DARL-Research; source .venv/bin/activate
W=6; G=(--tasks breakout space_invaders)
C=$(python -c "import json;print(json.load(open('results/step2_tuned.json'))['rl']['l2init'])")
python scripts/tier_run.py --tier rl $G --arms DARL-L2Init --seeds 16-23 --workers $W --name step3_rl16 --override "{\"replay_ratio\": 16, \"l2init\": $C}"
python scripts/tier_run.py --tier rl $G --arms DARL-B-tuned ReLU ReLU-ReDo --seeds 16-23 --workers $W --name step3_rl16 --override '{"replay_ratio": 16}'
python scripts/tier_run.py --tier rl $G --arms ReLU --seeds 16-23 --workers $W --name step3_rl4 --override '{"replay_ratio": 4}'
echo QUEUE_DONE
