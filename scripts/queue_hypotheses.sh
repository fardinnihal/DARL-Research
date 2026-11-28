#!/bin/zsh
# Re-tests of H2 (Tier C controls), H5 (Tier C with LayerNorm). Tier A H4 (anneal) runs separately.
cd ~/DARL-Research; source .venv/bin/activate
R="python scripts/tier_run.py --tier c --seeds 0-9 --workers 4"
# H2 phase 1: source DARL runs with slope recording (same specs as tier_c -> identical training)
$=R --name tier_c_h2 --tasks randlabel_hard cifar_randlabel --arms DARL-B DARL-B-tuned
for src in DARL-B DARL-B-tuned; do
  suf=${src#DARL-B}
  for c in frozen slope_matched; do
    nm=Ctl-${c}${suf}
    $=R --name tier_c_h2 --tasks randlabel_hard cifar_randlabel --arms $nm \
      --override "{\"control\":\"$c\",\"source_name\":\"tier_c_h2\",\"source_arm\":\"$src\"}"
  done
done
# H5: same tasks with LayerNorm
$=R --name tier_c_h5 --tasks randlabel_hard --override '{"norm":"layer"}' \
  --arms ReLU ReLU-ReDo LReLU-0.3 RReLU DARL-B DARL-B-tuned DARL-N-tuned Shuffle-tuned Inverse
$=R --name tier_c_h5 --tasks cifar_randlabel --override '{"norm":"layer"}' \
  --arms ReLU ReLU-ReDo LReLU-0.3 DARL-B DARL-B-tuned
echo QUEUE_DONE
