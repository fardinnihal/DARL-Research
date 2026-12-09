#!/bin/zsh
cd ~/DARL-Research; source .venv/bin/activate
W=6; T=(--tasks randlabel_hard cifar_randlabel)
# two tuning configs at a time (6 runs each -> 12 processes on 12 cores)
jobs_=()
for v in "0.025,100" "0.025,625" "0.1,100" "0.1,625" "0.2,100" "0.2,625"; do jobs_+=("ReLU-ReDo-tuned-w|${v/,/_}|{\"width\":1024,\"redo_tuned\":[$v]}"); done
for v in "0.7,0.1" "0.7,0.3" "0.7,1.0" "0.9,0.3"; do jobs_+=("ReLU-SnP-w|${v/,/_}|{\"width\":1024,\"snp\":[$v]}"); done
for v in 0.0001 0.001 0.01; do jobs_+=("ReLU-L2Init-w|$v|{\"width\":1024,\"l2init\":$v}"); done
for v in 0.0001 0.001 0.003 0.01; do jobs_+=("ReLU-CBP-w|$v|{\"width\":1024,\"cbp_rate\":$v}"); done
i=0
for j in $jobs_; do
  a=${j%%|*}; rest=${j#*|}; tg=${rest%%|*}; ov=${rest#*|}
  python scripts/tier_run.py --tier c $T --arms $a --seeds 100-102 --workers 6 --name tier_c_tune_w1024_${a}_$tg --override "$ov" &
  (( ++i % 2 == 0 )) && wait
done
wait
python scripts/b4_select.py || { echo SELECT_FAILED; exit 1; }
echo TUNE_DONE
for a in ReLU-ReDo-tuned-w ReLU-SnP-w ReLU-L2Init-w ReLU-CBP-w; do
  python scripts/tier_run.py --tier c $T --arms $a --seeds 0-9 --workers $W --name tier_c_w1024 \
    --override "$(python -c "import json;print(json.dumps(json.load(open('results/baseline_tuned_w1024.json'))['$a']))")"
done
echo QUEUE_DONE
