# Pre-registration: next round, step 1 (diagnosis) and the rule that picks the step-2 variant
(written 8 Dec 2026, before any diagnostic run; the user approved the 3-step plan of
progress_report2/DARL_Progress_Report_2.pdf, Section 13)

## Why
On Continual ImageNet (PREREG_SCOPE.md, S1) DARL-B-tuned keeps 0.1% dead units yet drops 0.083,
while ReDo, CBP, L2-Init, Shrink & Perturb and LReLU-0.3 drop about 0.03. Step 1 measures which
non-dead-unit mechanism goes with DARL's remaining loss. Step 2 then tests ONE revised DARL,
picked by the rule below, so the variant is not chosen by looking at evaluation results.

## Step 1 runs
Code: `src/darl_study/tier_ci/continual_imagenet.py` with `diag: true` (adds `_diag`; it runs in eval
mode, uses no randomness and does not change training: checked, accuracies identical with and
without it). Same protocol as S1 (Adam 1e-3, 400 tasks, 50 epochs, MPS) and the same tuned
settings (`results/ci_tuned.json`). Arms: ReLU, DARL-B-tuned, LReLU-0.3, ReLU-ReDo-tuned,
ReLU-CBP-tuned, ReLU-SnP, ReLU-L2Init. Seeds 0-1 (already evaluated in S1; step 1 is descriptive,
and re-running them also checks that the S1 numbers reproduce). Results `results/tier_ci_diag`.

Measured at task 1 and every 10 tasks, per hidden layer, on 500 training images of the current task
(250 per class): weight norm, gradient norm of the loss w.r.t. the layer weights, feature norm,
fraction of non-positive pre-activations, effective rank of the features (Roy-Vetterli erank and
srank_0.01, Kumar et al. 2021; conv layers use per-channel spatial means), and for DARL the mean
slope, the fraction of units with slope > 0.3 and mean D. Also the total parameter norm.

## Candidate mechanisms (fixed now) and their tests
"Plastic arms" = ReDo, CBP, L2-Init, SnP, LReLU-0.3. Values are means over seeds 0-1; "early" =
mean of checkpoints at tasks 10-50, "late" = tasks 360-400.
- M1 weight growth: DARL's total parameter norm grows (late/early) more than every plastic arm, AND
  across DARL's checkpoints the parameter norm correlates with the 40-task moving accuracy with
  Spearman rho <= -0.5 (mean over the 2 seeds).
- M2 feature-rank collapse: DARL's mean srank over the 5 hidden layers (as a fraction of the layer
  width) falls from early to late by more than every plastic arm, AND rho(srank, accuracy) >= 0.5.
- M3 slope trap: DARL's fraction of units with slope > 0.3 is >= 0.05 late (any layer) and higher
  than early, AND rho(that fraction, accuracy) <= -0.5.
- M4 gradient attenuation: DARL's mean gradient norm falls early->late by more than every plastic
  arm, AND rho(grad norm, accuracy) >= 0.5.
Each mechanism is reported as met / not met with all numbers. Step 1 makes no claim beyond this
description.

## Rule that picks the ONE step-2 variant (fixed now)
Candidate variants (all keep DARL's adaptive slope, alpha_max 0.6, p 1, rho 0.9):
- V-a "base leak": alpha_min raised from 0.01 to a tuned value in {0.05, 0.1, 0.2} (targets M2,
  M4 and the fact that a fixed LReLU-0.3 beats DARL).
- V-b "DARL + L2-Init": DARL plus the L2-Init penalty, strength tuned in {1e-5, 1e-4, 1e-3}
  (targets M1).
- V-c "capped slope": alpha_max lowered to a tuned value in {0.2, 0.3, 0.4} (targets M3).
Rule: among the mechanisms that are met, take the one with the largest |rho|; M1 -> V-b,
M3 -> V-c, M2 or M4 -> V-a. If none is met, V-a (the default named in the progress report).
The pick is computed by `scripts/diag_report.py` and written to `results/diag_pick.json`.

## Step 2 (to be detailed in PREREG_STEP2.md before it starts, within these limits)
Tuning of the picked variant's one value on held-out seed 100 (Continual ImageNet) and seeds
100-102 (MLP tasks), selection by last_acc. Evaluation on FRESH seeds never used before:
10-15 on Continual ImageNet and high-replay DQN, 10-19 on the width-1024 MLP tasks, against the
same tuned competitors (re-run on the fresh seeds). Primary criterion: the variant's last_acc on
Continual ImageNet is not lower than the best competitor's by more than 0.01 (mean over seeds) and
it is higher than DARL-B-tuned (one-sided Wilcoxon, p < 0.05).
