# Pre-registration: baseline extension, width scaling, Tier B completion
(written 3 Dec 2026, before any of these runs)

Same Tier C pipeline, tasks and statistics as before (paired two-sided Wilcoxon over seeds,
Holm within task). Tasks: `randlabel_hard`, `cifar_randlabel`, no normalisation.
DARL hyperparameters stay as they are (DARL-tuned was chosen on Tier A seeds 0-9 only).

## Code fix made before these runs
Tier B ReDo scored units on 500 TEST images (unlabelled, but still test data). It now uses a fixed
500-image subset of the training set. The single affected run (plain, ReLU-ReDo, seed 0) is moved
to `results/_superseded/` and re-done. No other arm used test data during training.

## B1. Extra baselines, tuned exactly like CBP
New arms: `CReLU` (Abbas et al. 2023; units kept at 256, so the next layer's input doubles),
`ReLU-SnP` (Shrink & Perturb at every task boundary, W <- lambda W + sigma * He-noise, b <- lambda b),
`ReLU-L2Init` (loss + c * ||theta - theta_0||^2, Kumar et al. 2023),
`ReLU-ReDo-tuned` (ReDo with tuned threshold and period).

Tuning on held-out seeds 100-102 only (never used for evaluation), both tasks:
- SnP (lambda, sigma) in {0.4, 0.7, 0.9} x {0.01, 0.1}
- L2Init c in {1e-5, 1e-4, 1e-3, 1e-2}
- ReDo (tau, every) in {0.025, 0.1} x {100, 625}
- CReLU has no hyperparameter.
Selection rule (same as CBP): highest mean last_acc averaged over the two tasks and three seeds.
Selection is automatic (`scripts/baseline_tune_select.py`), result in `results/baseline_tuned.json`.

Evaluation: seeds 0-9, into `results/tier_c` (paired with the existing DARL-B-tuned runs).
Criterion B1: DARL-B-tuned last_acc higher than each of the four new arms AND ReLU-CBP-tuned on
both tasks, paired Wilcoxon with Holm over the five baselines within task, p < 0.05.
Reported per baseline either way.

Reproducibility check: ReLU and DARL-B-tuned seeds 0-1 are re-run with the modified code into
`results/tier_c_repro`; last_acc must match the stored runs exactly (the new code paths are inactive
for these arms).

## B2. Width scaling (4 x 1024 instead of 4 x 256)
Arms: ReLU, LReLU-0.3, ReLU-ReDo, ReLU-CBP-tuned, DARL-B-tuned, plus the four B1 arms with the
hyperparameters selected in B1 (all methods transfer their width-256 hyperparameters; nothing is
re-tuned). Seeds 0-9, `override {"width": 1024}`, into `results/tier_c_w1024`.
Criteria: (i) ReLU still loses plasticity (plasticity_drop >= 0.1 on both tasks); (ii) DARL-B-tuned
significantly better than every other arm on both tasks (Holm over the 8 comparisons within task).
If (i) fails, width removes the problem and that is reported as such.

## B3. Tier B completion (13-layer CIFAR-10 CNN, unchanged config)
Plain CNN, seeds 0-9: ReLU, LReLU-0.01, PReLU, ReLU-ReDo, DARL-B, DARL-B-tuned.
Plain CNN, seeds 0-4: GELU, RReLU, Shuffle, Random-iid.  BN CNN, seeds 0-4: ReLU, PReLU, LReLU-0.01, DARL-B-tuned.
Existing completed seeds are kept. Reported: test accuracy and final dead fraction, paired
Wilcoxon of every plain arm vs ReLU (Holm). No new claim threshold: this completes H3 at
adequate n (with 5 seeds a two-sided exact Wilcoxon cannot go below p = 0.0625, hence 10 seeds
for the main arms).

## Amendment A1 (3 Dec 2026, written after the B1 tuning runs, BEFORE any B1 evaluation-seed result)
The B1 selection put two baselines on the edge of their grid: ReDo-tuned at (tau 0.1, every 100)
and SnP at sigma 0.1. To make sure the baselines are not under-tuned, both grids are extended on
the same held-out seeds 100-102 with the same rule:
- ReDo (tau, every) adds {0.1, 0.2, 0.3} x {25, 100} (the new points only)
- SnP (lambda, sigma) adds {0.7} x {0.3, 1.0} and {0.5} x {0.1, 0.3}
If the extended selection differs from the B1 selection, the affected arm is evaluated again on
seeds 0-9 under the name `<arm>-ext` (results/tier_c), at width 256 and 1024, and BOTH versions are
reported; criterion B1/B2 is then judged against the stronger (-ext) version.

## Amendment A2 (3 Dec 2026, written AFTER the B1 evaluation results; exploratory)
B1 outcome: DARL-B-tuned is best on cifar_randlabel against every baseline, but on randlabel_hard
ReLU-ReDo-tuned (0.710) and CReLU (0.999) are better. Two questions follow; both are exploratory
because they were posed after seeing B1:
1. Capacity confound: CReLU keeps 256 units, so its next layers have twice the inputs (600k vs 401k
   parameters on MNIST, 1.19M vs 0.99M on CIFAR). `CReLU` is re-run parameter-matched to the ReLU MLP: width 200 on
   randlabel_hard (402k vs 401k params) and 224 on cifar_randlabel (995k vs 987k), seeds 0-9,
   results/tier_c_crelu_pm.
2. Combination: `DARL-B-tuned+ReDo` = DARL-B-tuned with ReDo at the B1-selected schedule (or the A1
   one if it changes), seeds 0-9, results/tier_c_a2.
Confirmation rule: if the combination beats BOTH DARL-B-tuned and ReLU-ReDo-tuned on both tasks on
seeds 0-9 (point estimates), it is re-tested on fresh seeds 10-19 (never run before) for DARL-B-tuned,
ReLU-ReDo-tuned and the combination; only that confirmatory run (Holm, p < 0.05 vs each of the two on
both tasks) supports a claim.

## Outcome so far (recorded 4 Dec 2026)
B1 NOT MET (DARL-B-tuned best on cifar_randlabel; CReLU, ReLU-ReDo-tuned and ReLU-SnP-ext better on
randlabel_hard). B2 MET (width 1024: DARL-B-tuned better than all 9 arms on both tasks, every seed).
A1: SnP re-selected (0.7, 0.3); ReDo kept (0.1, 100). A2: parameter-matched CReLU still 0.996 on
randlabel_hard (no capacity confound); DARL-B-tuned+ReDo equals DARL-B-tuned (no confirmatory run).

## B4 (4 Dec 2026, written after B2): baselines re-tuned at width 1024
B2 transferred the width-256 hyperparameters of every method. Tuned ReDo collapsed at width 1024, so
the B2 win could reflect stale tuning. All tunable baselines are re-tuned at width 1024 on held-out
seeds 100-102 with the same selection rule (mean last_acc over both tasks); DARL is NOT re-tuned.
Grids: ReDo (tau, every) {0.025, 0.1, 0.2} x {100, 625}; SnP (lambda, sigma) {0.7} x {0.1, 0.3, 1.0}
plus (0.9, 0.3); L2Init {1e-4, 1e-3, 1e-2}; CBP rate {1e-4, 1e-3, 3e-3, 1e-2}.
Evaluation: seeds 0-9 into results/tier_c_w1024 as ReLU-ReDo-tuned-w, ReLU-SnP-w, ReLU-L2Init-w,
ReLU-CBP-w. Criterion B4: DARL-B-tuned significantly better than each re-tuned baseline on both
tasks (Holm over the 4 within task, p < 0.05). If not met, the width claim is withdrawn for the
baseline that matches or beats DARL.

## Outcome B4 (recorded 5 Dec 2026)
Selected at width 1024 (seeds 100-102): ReDo (0.2, 625), SnP (0.7, 1.0), L2Init 1e-4, CBP 1e-4.
Seeds 0-9, last_acc (randlabel_hard / cifar_randlabel): DARL-B-tuned 0.886 / 0.745; ReDo-w 0.746 / 0.253;
SnP-w 0.907 / 0.108; L2Init-w 0.466 / 0.107; CBP-w 0.204 / 0.107. Holm p = 0.0078 for every comparison.
**B4 NOT MET**: re-tuned SnP beats DARL on randlabel_hard (+0.021, all 10 seeds). The width-1024 claim is
withdrawn for SnP; DARL is significantly better than every re-tuned baseline on cifar_randlabel and than
ReDo, L2Init and CBP on both tasks. ReDo and SnP selections are on the grid edge (not extended).
