#!/bin/zsh
# S2 high replay-ratio DQN (proposal/PREREG_SCOPE.md). CPU, 4 workers. Run under duty_cycle.sh.
cd ~/DARL-Research; source .venv/bin/activate
W=4; G=(--tasks breakout space_invaders)
python scripts/tier_run.py --tier rl $G --arms ReLU DARL-B-tuned --seeds 0-5 --workers $W --name tier_rl_rr4 --override '{"replay_ratio":4}'
python scripts/tier_run.py --tier rl $G --arms ReLU DARL-B-tuned ReLU-ReDo --seeds 0-5 --workers $W --name tier_rl_rr16 --override '{"replay_ratio":16}'
echo QUEUE_DONE
