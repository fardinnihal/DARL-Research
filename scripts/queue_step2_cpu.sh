#!/bin/zsh
# Step 2, E2 MLP width 1024 then E3 DQN (proposal/PREREG_STEP2.md). CPU.
cd ~/DARL-Research; source .venv/bin/activate
W=6; T=(--tasks randlabel_hard cifar_randlabel); G=(--tasks breakout space_invaders)
for c in 1e-05 0.0001 0.001; do
  python scripts/tier_run.py --tier c $T --arms DARL-L2Init --seeds 100-102 --workers $W --name step2_tune_mlp_$c --override "{\"width\": 1024, \"l2init\": $c}"
done
python scripts/step2_select.py mlp || { echo SELECT_FAILED; exit 1; }
C=$(python -c "import json;print(json.load(open('results/step2_tuned.json'))['mlp']['l2init'])")
python scripts/tier_run.py --tier c $T --arms DARL-L2Init --seeds 10-19 --workers $W --name step2_mlp --override "{\"width\": 1024, \"l2init\": $C}"
python scripts/tier_run.py --tier c $T --arms DARL-B-tuned ReLU --seeds 10-19 --workers $W --name step2_mlp --override '{"width": 1024}'
for a in ReLU-ReDo-tuned-w ReLU-SnP-w ReLU-L2Init-w ReLU-CBP-w; do
  python scripts/tier_run.py --tier c $T --arms $a --seeds 10-19 --workers $W --name step2_mlp \
    --override "$(python -c "import json;print(json.dumps(json.load(open('results/baseline_tuned_w1024.json'))['$a']))")"
done
echo MLP_DONE
for c in 1e-05 0.0001 0.001; do
  python scripts/tier_run.py --tier rl $G --arms DARL-L2Init --seeds 100-100 --workers 2 --name step2_tune_rl_$c --override "{\"replay_ratio\": 16, \"l2init\": $c}" &
done
wait
python scripts/step2_select.py rl || { echo SELECT_FAILED; exit 1; }
C=$(python -c "import json;print(json.load(open('results/step2_tuned.json'))['rl']['l2init'])")
python scripts/tier_run.py --tier rl $G --arms DARL-L2Init --seeds 10-15 --workers $W --name step2_rl16 --override "{\"replay_ratio\": 16, \"l2init\": $C}"
python scripts/tier_run.py --tier rl $G --arms DARL-B-tuned ReLU ReLU-ReDo --seeds 10-15 --workers $W --name step2_rl16 --override '{"replay_ratio": 16}'
python scripts/tier_run.py --tier rl $G --arms ReLU --seeds 10-15 --workers $W --name step2_rl4 --override '{"replay_ratio": 4}'
echo QUEUE_DONE
