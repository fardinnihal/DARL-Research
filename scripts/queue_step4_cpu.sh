#!/bin/zsh
# Step 4, G1 (proposal/PREREG_STEP4.md): DQN rr16 on asterix, freeway, seaquest. CPU.
cd ~/DARL-Research; source .venv/bin/activate
W=6; G=(--tasks asterix freeway seaquest)
C=$(python -c "import json;print(json.load(open('results/step2_tuned.json'))['rl']['l2init'])")
python scripts/tier_run.py --tier rl $G --arms ReLU --seeds 10-19 --workers $W --name step4_rl4 --override '{"replay_ratio": 4}'
python scripts/tier_run.py --tier rl $G --arms DARL-L2Init --seeds 10-19 --workers $W --name step4_rl16 --override "{\"replay_ratio\": 16, \"l2init\": $C}"
python scripts/tier_run.py --tier rl $G --arms DARL-B-tuned ReLU ReLU-ReDo --seeds 10-19 --workers $W --name step4_rl16 --override '{"replay_ratio": 16}'
echo QUEUE_DONE
