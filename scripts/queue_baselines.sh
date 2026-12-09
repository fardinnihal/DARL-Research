#!/bin/zsh
# proposal/PREREG_BASELINES.md: B1 tuning (held-out seeds) -> automatic selection -> B1 eval -> repro check -> B2 width
cd ~/DARL-Research; source .venv/bin/activate
W=9; T=(--tasks randlabel_hard cifar_randlabel)
for v in "0.4,0.01" "0.4,0.1" "0.7,0.01" "0.7,0.1" "0.9,0.01" "0.9,0.1"; do
  python scripts/tier_run.py --tier c $T --arms ReLU-SnP --seeds 100-102 --workers $W \
    --name tier_c_tune_ReLU-SnP_${v/,/_} --override "{\"snp\": [$v]}"
done
for v in 1e-05 0.0001 0.001 0.01; do
  python scripts/tier_run.py --tier c $T --arms ReLU-L2Init --seeds 100-102 --workers $W \
    --name tier_c_tune_ReLU-L2Init_$v --override "{\"l2init\": $v}"
done
for v in "0.025,100" "0.025,625" "0.1,100" "0.1,625"; do
  python scripts/tier_run.py --tier c $T --arms ReLU-ReDo-tuned --seeds 100-102 --workers $W \
    --name tier_c_tune_ReLU-ReDo-tuned_${v/,/_} --override "{\"redo_tuned\": [$v]}"
done
python scripts/baseline_tune_select.py || { echo SELECT_FAILED; exit 1; }
echo TUNE_DONE
ov() { python -c "import json;print(json.dumps(json.load(open('results/baseline_tuned.json'))['$1']))"; }
python scripts/tier_run.py --tier c $T --arms CReLU --seeds 0-9 --workers $W
for a in ReLU-SnP ReLU-L2Init ReLU-ReDo-tuned; do
  python scripts/tier_run.py --tier c $T --arms $a --seeds 0-9 --workers $W --override "$(ov $a)"
done
python scripts/tier_run.py --tier c --tasks cifar_randlabel --arms ReLU DARL-B-tuned --seeds 0-1 --workers 4 --name tier_c_repro
echo B1_DONE
python scripts/tier_run.py --tier c $T --arms ReLU LReLU-0.3 ReLU-ReDo ReLU-CBP-tuned DARL-B-tuned CReLU --seeds 0-9 \
  --workers $W --name tier_c_w1024 --override '{"width": 1024}'
for a in ReLU-SnP ReLU-L2Init ReLU-ReDo-tuned; do
  python scripts/tier_run.py --tier c $T --arms $a --seeds 0-9 --workers $W --name tier_c_w1024 \
    --override "$(python -c "import json;d=json.load(open('results/baseline_tuned.json'))['$a'];d['width']=1024;print(json.dumps(d))")"
done
echo QUEUE_DONE
