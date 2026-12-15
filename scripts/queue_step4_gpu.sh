#!/bin/zsh
# Step 4 (proposal/PREREG_STEP4.md), GPU (MPS), 3 processes: N1 tuning, I1 MVTec, N1 evaluation.
cd ~/DARL-Research; source .venv/bin/activate
CI='{"opt": "adam", "lr": 0.001, "n_tasks": 400, "epochs": 50, "device": "mps"}'
ov() { python -c "import json,sys;d={}
for a in sys.argv[1:]: d.update(json.loads(a))
print(json.dumps(d))" "$@"; }
redo=$(python -c "import json;print(json.dumps(json.load(open('results/ci_tuned.json'))['ReLU-ReDo-tuned']))")
# N1 tuning: 2 arms x 3 values on held-out seed 100
for c in 1e-05 0.0001 0.001; do
  python scripts/tier_run.py --tier ci --tasks cimg --arms ReLU-ReDo-L2Init --seeds 100-100 --workers 1 --name step4_tune_ReLU-ReDo-L2Init_$c --override "$(ov "$CI" "$redo" "{\"l2init\": $c}")" &
done
wait
for c in 1e-05 0.0001 0.001; do
  python scripts/tier_run.py --tier ci --tasks cimg --arms LReLU-0.3-L2Init --seeds 100-100 --workers 1 --name step4_tune_LReLU-0.3-L2Init_$c --override "$(ov "$CI" "{\"l2init\": $c}")" &
done
wait
python scripts/step4_select.py || { echo SELECT_FAILED; exit 1; }
echo TUNE_DONE
# I1: MVTec continual inspection, all settings transferred from Continual ImageNet
until [ -f data/mvtec/mvtec64.npz ]; do /bin/sleep 60; done
MV='{"device": "mps"}'
C=$(python -c "import json;print(json.load(open('results/step2_tuned.json'))['ci']['l2init'])")
mv() { python scripts/tier_run.py --tier ci --tasks mvtec --arms $1 --seeds 10-19 --workers 3 --name step4_mvtec --override "$(ov "$MV" "$2")"; }
mv DARL-L2Init "{\"l2init\": $C}"
mv DARL-B-tuned '{}'
mv ReLU '{}'
mv LReLU-0.3 '{}'
for a in ReLU-ReDo-tuned ReLU-CBP-tuned ReLU-SnP ReLU-L2Init; do
  mv $a "$(python -c "import json;print(json.dumps(json.load(open('results/ci_tuned.json'))['$a']))")"
done
echo MVTEC_DONE
# N1 evaluation on seeds 10-23
for a in ReLU-ReDo-L2Init LReLU-0.3-L2Init; do
  c=$(python -c "import json;print(json.load(open('results/step4_tuned.json'))['$a']['l2init'])")
  extra='{}'; [ $a = ReLU-ReDo-L2Init ] && extra=$redo
  python scripts/tier_run.py --tier ci --tasks cimg --arms $a --seeds 10-23 --workers 3 --name step4_ci --override "$(ov "$CI" "$extra" "{\"l2init\": $c}")"
done
echo QUEUE_DONE
