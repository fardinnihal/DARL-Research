#!/bin/zsh
# Amendment A1 of proposal/PREREG_BASELINES.md (extended held-out grids), after queue_baselines.sh
cd ~/DARL-Research; source .venv/bin/activate
until grep -q QUEUE_DONE results/baselines.log; do sleep 60; done
W=10; T=(--tasks randlabel_hard cifar_randlabel)
for v in "0.7,0.3" "0.7,1.0" "0.5,0.1" "0.5,0.3"; do
  python scripts/tier_run.py --tier c $T --arms ReLU-SnP --seeds 100-102 --workers $W \
    --name tier_c_tune_ReLU-SnP_${v/,/_} --override "{\"snp\": [$v]}"
done
for v in "0.1,25" "0.2,25" "0.2,100" "0.3,25" "0.3,100"; do
  python scripts/tier_run.py --tier c $T --arms ReLU-ReDo-tuned --seeds 100-102 --workers $W \
    --name tier_c_tune_ReLU-ReDo-tuned_${v/,/_} --override "{\"redo_tuned\": [$v]}"
done
python scripts/baseline_tune_select.py --ext || { echo SELECT_FAILED; exit 1; }
echo TUNE_DONE
for a in ReLU-SnP ReLU-ReDo-tuned; do
  same=$(python -c "import json;a=json.load(open('results/baseline_tuned.json'))['$a'];b=json.load(open('results/baseline_tuned_ext.json'))['$a'];print(int(a==b))")
  if [[ $same == 1 ]]; then echo "$a: extended grid keeps the B1 choice"; continue; fi
  ov=$(python -c "import json;print(json.dumps(json.load(open('results/baseline_tuned_ext.json'))['$a']))")
  ovw=$(python -c "import json;d=json.load(open('results/baseline_tuned_ext.json'))['$a'];d['width']=1024;print(json.dumps(d))")
  python scripts/tier_run.py --tier c $T --arms $a-ext --seeds 0-9 --workers $W --override "$ov"
  python scripts/tier_run.py --tier c $T --arms $a-ext --seeds 0-9 --workers $W --name tier_c_w1024 --override "$ovw"
done
echo QUEUE_DONE
