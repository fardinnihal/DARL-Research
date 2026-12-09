# Pre-registration: WP1 and WP2 (written 3 Dec 2026, before any WP1/WP2 run)

Same pipeline, tasks, seeds (0-9) and statistics as Tier C (paired Wilcoxon, Holm within task).
LayerNorm runs use `override {"norm": "layer"}` exactly as in `results/tier_c_h5`.

## WP1: DARL under LayerNorm

Problem: with LayerNorm, ReLU-ReDo is the best arm (CIFAR random labels 0.714 vs DARL-B-tuned 0.517;
MNIST-hard 0.414 vs 0.342). Explanation to test: under LayerNorm units become dormant, not strictly
dead, and signal B only sees strictly dead units.

New arms (hyperparameters fixed here, not tuned on these tasks):
- `DARL-S-tuned`: DARL-tuned slopes (alpha_max 0.6, p 1, rho 0.9) with dormancy signal S, tau 0.025
  (the ReDo threshold). **Primary WP1 arm.**
- `DARL-S`: default slopes with signal S (secondary).
- `DARL-ReDo-tuned`: DARL-B-tuned plus ReDo resets with the same schedule as ReLU-ReDo (secondary).

Tasks: `randlabel_hard`, `cifar_randlabel`, both with and without LayerNorm.

Success criterion (primary): with LayerNorm, DARL-S-tuned last-task accuracy is >= ReLU-ReDo on both
tasks (point estimate), and not significantly worse (paired Wilcoxon, Holm). "Clear win" if
significantly better on both. Without LayerNorm, DARL-S-tuned must not be significantly worse
than DARL-B-tuned.
Whatever happens is reported.

## WP2: the second form of plasticity loss

Observation: on randlabel_hard default DARL-B has ~0 dead units but last_acc falls 0.60 -> 0.40,
while DARL-B-tuned does not fall.

Diagnostics recorded at the end of every task on the probe set (no effect on training):
1. `srank`: effective rank of each hidden layer's post-activations (Kumar et al. 2021, delta 0.01),
   averaged over layers; also last layer alone.
2. `wnorm`: L2 norm of all weights.
3. `lin_frac`: fraction of units that are negative on >= 99% of probe inputs but not on all
   (units living in the negative/linear branch: "leaky-linear" units).
4. `neg_frac`: mean fraction of negative pre-activations.
5. `pre_mean`, `pre_std`: mean and std of pre-activations (drift).
6. `grad_norm`: mean gradient norm over the last 100 steps of the task.

Arms: ReLU, LReLU-0.3, RReLU, ReLU-ReDo, DARL-B, DARL-B-tuned, DARL-N-tuned, Shuffle-tuned, Inverse.
Tasks: randlabel_hard, cifar_randlabel (no normalisation).

Criterion: a diagnostic "explains" the second loss if its end-of-sequence value (or change from
task 1) has |Spearman rho| >= 0.7 with plasticity_drop across arms on BOTH tasks, AND it separates
DARL-B from DARL-B-tuned in the right direction in >= 9/10 paired seeds.
If one passes, an intervention experiment targeting it is designed afterwards and pre-registered
separately.
