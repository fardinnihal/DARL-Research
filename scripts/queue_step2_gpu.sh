#!/bin/zsh
# Step 2, E1 Continual ImageNet (proposal/PREREG_STEP2.md). GPU (MPS), 3 processes.
cd ~/DARL-Research; source .venv/bin/activate
BASE='{"opt": "adam", "lr": 0.001, "n_tasks": 400, "epochs": 50, "device": "mps"}'
ov() { python -c "import json,sys;print(json.dumps({**json.loads(sys.argv[1]),**json.loads(sys.argv[2])}))" "$BASE" "$1"; }
for c in 1e-05 0.0001 0.001; do
  python scripts/tier_run.py --tier ci --tasks cimg --arms DARL-L2Init --seeds 100-100 --workers 1 --name step2_tune_ci_$c --override "$(ov "{\"l2init\": $c}")" &
done
wait
python scripts/step2_select.py ci || { echo SELECT_FAILED; exit 1; }
echo TUNE_DONE
C=$(python -c "import json;print(json.load(open('results/step2_tuned.json'))['ci']['l2init'])")
run() { python scripts/tier_run.py --tier ci --tasks cimg --arms $1 --seeds 10-15 --workers 3 --name step2_ci --override "$(ov "$2")"; }
run DARL-L2Init "{\"l2init\": $C, \"diag\": true}"
run DARL-B-tuned '{"diag": true}'
run ReLU '{}'
run LReLU-0.3 '{}'
for a in ReLU-ReDo-tuned ReLU-CBP-tuned ReLU-SnP ReLU-L2Init; do
  run $a "$(python -c "import json;print(json.dumps(json.load(open('results/ci_tuned.json'))['$a']))")"
done
echo QUEUE_DONE
