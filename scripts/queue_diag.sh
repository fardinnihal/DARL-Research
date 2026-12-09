#!/bin/zsh
# Step 1 diagnosis (proposal/PREREG_DIAG.md). 7 arms x seeds 0-1 on Continual ImageNet with diag on.
# GPU (MPS), 3 runs at a time. Run under duty_cycle.sh (no caffeinate here).
cd ~/DARL-Research; source .venv/bin/activate
BASE='{"opt": "adam", "lr": 0.001, "n_tasks": 400, "epochs": 50, "device": "mps", "diag": true}'
job() {  # arm seed
  local x=$(python -c "import json,sys;t=json.load(open('results/ci_tuned.json'));print(json.dumps({**json.loads(sys.argv[1]),**t.get(sys.argv[2],{})}))" "$BASE" "$1")
  python scripts/tier_run.py --tier ci --tasks cimg --arms $1 --seeds $2-$2 --workers 1 --name tier_ci_diag --override "$x"
}
i=0
for s in 0 1; do for a in DARL-B-tuned ReLU LReLU-0.3 ReLU-ReDo-tuned ReLU-CBP-tuned ReLU-SnP ReLU-L2Init; do
  job $a $s &
  (( ++i % 3 == 0 )) && wait
done; done
wait
echo QUEUE_DONE
