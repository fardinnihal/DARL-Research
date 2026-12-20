#!/bin/zsh
# Step 5 (proposal/PREREG_STEP5.md), GPU (MPS), 3 processes: C1 MVTec seeds 20-29, C2 combinations seeds 10-29.
cd ~/DARL-Research; source .venv/bin/activate
ov() { python -c "import json,sys;d={}
for a in sys.argv[1:]: d.update(json.loads(a))
print(json.dumps(d))" "$@"; }
MV='{"device": "mps"}'
C=$(python -c "import json;print(json.load(open('results/step2_tuned.json'))['ci']['l2init'])")
tuned() { python -c "import json;print(json.dumps(json.load(open('results/ci_tuned.json'))['$1']))"; }
mv() { python scripts/tier_run.py --tier ci --tasks mvtec --arms $1 --seeds $3 --workers 3 --name $4 --override "$(ov "$MV" "$2")"; }
# C1: same 8 arms, new seeds 20-29
mv DARL-L2Init "{\"l2init\": $C}" 20-29 step5_mvtec
mv DARL-B-tuned '{}' 20-29 step5_mvtec
mv ReLU '{}' 20-29 step5_mvtec
mv LReLU-0.3 '{}' 20-29 step5_mvtec
for a in ReLU-ReDo-tuned ReLU-CBP-tuned ReLU-SnP ReLU-L2Init; do mv $a "$(tuned $a)" 20-29 step5_mvtec; done
echo C1_DONE
# C2: combinations, c from step 4 (Continual ImageNet), seeds 10-29
c1=$(python -c "import json;print(json.load(open('results/step4_tuned.json'))['LReLU-0.3-L2Init']['l2init'])")
c2=$(python -c "import json;print(json.load(open('results/step4_tuned.json'))['ReLU-ReDo-L2Init']['l2init'])")
mv LReLU-0.3-L2Init "{\"l2init\": $c1}" 10-29 step5_mvtec
mv ReLU-ReDo-L2Init "$(ov "$(tuned ReLU-ReDo-tuned)" "{\"l2init\": $c2}")" 10-29 step5_mvtec
echo QUEUE_DONE
