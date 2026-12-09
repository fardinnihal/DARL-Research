#!/bin/zsh
# S1 Continual ImageNet (proposal/PREREG_SCOPE.md). GPU (MPS), 3 processes. Run under duty_cycle.sh.
cd ~/DARL-Research; source .venv/bin/activate
W=3
until [ $(grep -c ALL_DONE results/ci_pilot.log 2>/dev/null) -ge 2 ]; do /bin/sleep 60; done
python scripts/ci_select.py pilot || { echo SELECT_FAILED; exit 1; }
BASE=$(python -c "import json;p=json.load(open('results/ci_protocol.json'));p.pop('pick');p.pop('drop');print(json.dumps({**p,'n_tasks':400,'epochs':50,'device':'mps'}))")
echo "protocol $BASE"
ov() { python -c "import json,sys;print(json.dumps({**json.loads(sys.argv[1]),**json.loads(sys.argv[2])}))" "$BASE" "$1"; }
jobs_=()
for v in "[0.025,1000]" "[0.1,1000]"; do jobs_+=("ReLU-ReDo-tuned|$v|{\"redo\":$v}"); done
for v in 0.0001 0.001; do jobs_+=("ReLU-CBP-tuned|$v|{\"cbp_rate\":$v}"); done
for v in "[0.9,0.01]" "[0.7,0.1]"; do jobs_+=("ReLU-SnP|$v|{\"snp\":$v}"); done
for v in 0.0001 0.001; do jobs_+=("ReLU-L2Init|$v|{\"l2init\":$v}"); done
i=0
for j in $jobs_; do
  a=${j%%|*}; rest=${j#*|}; v=${rest%%|*}; extra=${rest#*|}
  tg=$(python -c "import json,sys;v=json.loads(sys.argv[1]);print('_'.join(map(str,v)) if isinstance(v,list) else str(v))" "$v")
  python scripts/tier_run.py --tier ci --tasks cimg --arms $a --seeds 100-100 --workers 1 --name tier_ci_tune_${a}_$tg --override "$(ov $extra)" &
  (( ++i % W == 0 )) && wait
done
wait
python scripts/ci_select.py tune || { echo SELECT_FAILED; exit 1; }
echo TUNE_DONE
python scripts/tier_run.py --tier ci --tasks cimg --arms ReLU DARL-B-tuned LReLU-0.3 --seeds 0-5 --workers $W --name tier_ci --override "$BASE"
for a in ReLU-ReDo-tuned ReLU-CBP-tuned ReLU-SnP ReLU-L2Init; do
  python scripts/tier_run.py --tier ci --tasks cimg --arms $a --seeds 0-5 --workers $W --name tier_ci \
    --override "$(ov "$(python -c "import json;print(json.dumps(json.load(open('results/ci_tuned.json'))['$a']))")")"
done
echo QUEUE_DONE
