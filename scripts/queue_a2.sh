#!/bin/zsh
# Amendment A2 (exploratory), after queue_ext.sh
cd ~/DARL-Research; source .venv/bin/activate
until grep -q QUEUE_DONE results/ext.log; do sleep 60; done
W=10
python scripts/tier_run.py --tier c --tasks randlabel_hard --arms CReLU --seeds 0-9 --workers $W --name tier_c_crelu_pm --override '{"width": 200}'
python scripts/tier_run.py --tier c --tasks cifar_randlabel --arms CReLU --seeds 0-9 --workers $W --name tier_c_crelu_pm --override '{"width": 224}'
f=results/baseline_tuned_ext.json; [[ -f $f ]] || f=results/baseline_tuned.json
ov=$(python -c "import json;print(json.dumps({'redo_tuned': json.load(open('$f'))['ReLU-ReDo-tuned']['redo_tuned']}))")
python scripts/tier_run.py --tier c --tasks randlabel_hard cifar_randlabel --arms DARL-B-tuned+ReDo --seeds 0-9 --workers $W --name tier_c_a2 --override "$ov"
echo QUEUE_DONE
