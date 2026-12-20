#!/bin/zsh
# Step 5, C3 (proposal/PREREG_STEP5.md): LReLU-0.3 and LReLU-0.3-L2Init, DQN rr16, 5 games, seeds 10-19. CPU.
cd ~/DARL-Research; source .venv/bin/activate
W=6; G=(--tasks breakout space_invaders asterix freeway seaquest)
C=$(python -c "import json;print(json.load(open('results/step2_tuned.json'))['rl']['l2init'])")
python scripts/tier_run.py --tier rl $G --arms LReLU-0.3-L2Init --seeds 10-19 --workers $W --name step5_rl16 --override "{\"replay_ratio\": 16, \"l2init\": $C}"
python scripts/tier_run.py --tier rl $G --arms LReLU-0.3 --seeds 10-19 --workers $W --name step5_rl16 --override '{"replay_ratio": 16}'
echo QUEUE_DONE
