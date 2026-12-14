#!/bin/zsh
# Step 3, F1 Continual ImageNet on fresh seeds 16-23 (proposal/PREREG_STEP3.md). GPU (MPS), 3 processes.
cd ~/DARL-Research; source .venv/bin/activate
BASE='{"opt": "adam", "lr": 0.001, "n_tasks": 400, "epochs": 50, "device": "mps"}'
ov() { python -c "import json,sys;print(json.dumps({**json.loads(sys.argv[1]),**json.loads(sys.argv[2])}))" "$BASE" "$1"; }
C=$(python -c "import json;print(json.load(open('results/step2_tuned.json'))['ci']['l2init'])")
run() { python scripts/tier_run.py --tier ci --tasks cimg --arms $1 --seeds 16-23 --workers 3 --name step3_ci --override "$(ov "$2")"; }
run DARL-L2Init "{\"l2init\": $C, \"diag\": true}"
run DARL-B-tuned '{"diag": true}'
run ReLU '{}'
run LReLU-0.3 '{}'
for a in ReLU-ReDo-tuned ReLU-CBP-tuned ReLU-SnP ReLU-L2Init; do
  run $a "$(python -c "import json;print(json.dumps(json.load(open('results/ci_tuned.json'))['$a']))")"
done
echo QUEUE_DONE
