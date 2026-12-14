# Pre-registration: next round, step 2 (revised DARL on fresh seeds)
(written 10 Dec 2026, after step 1 and before any step-2 run; limits fixed in PREREG_DIAG.md)

## Step-1 outcome that fixes the variant
`scripts/diag_report.py` (rule of PREREG_DIAG.md): M1 weight growth MET (DARL parameter norm grows
2.9x from early to late, more than every plastic arm; Spearman rho with accuracy -0.85); M2, M3, M4
not met. Pick: **V-b, DARL + L2-Init** (arm `DARL-L2Init`: DARL-B-tuned activation, unchanged, plus
the L2-Init penalty c * ||theta - theta_0||^2). Only c is tuned.

## Tuning (held-out seeds only, selection by the stated metric, automatic: scripts/step2_select.py)
- Continual ImageNet: c in {1e-5, 1e-4, 1e-3}, seed 100, full S1 protocol; pick by last_acc.
- MLP width 1024 (randlabel_hard, cifar_randlabel): c in {1e-5, 1e-4, 1e-3}, seeds 100-102; pick by
  the mean over both tasks of last_acc (one value for both tasks, as DARL is not tuned per task).
- DQN replay ratio 16 (breakout, space_invaders): c in {1e-5, 1e-4, 1e-3}, seed 100; pick by the mean
  normalised final return (normaliser: ReLU at replay ratio 4, seeds 0-5, from S2).
Selected values -> `results/step2_tuned.json`.

## Evaluation on FRESH seeds (never used before by any experiment)
- E1 Continual ImageNet, seeds 10-15: DARL-L2Init, DARL-B-tuned, ReLU, LReLU-0.3, ReLU-ReDo-tuned,
  ReLU-CBP-tuned, ReLU-SnP, ReLU-L2Init (competitors keep their S1 tuned values). `results/step2_ci`.
- E2 MLP width 1024, seeds 10-19, both tasks: DARL-L2Init, DARL-B-tuned, ReLU, ReLU-ReDo-tuned-w,
  ReLU-SnP-w, ReLU-L2Init-w, ReLU-CBP-w (B4 tuned values). `results/step2_mlp`.
- E3 DQN, seeds 10-15, both games: replay ratio 16: DARL-L2Init, DARL-B-tuned, ReLU, ReLU-ReDo;
  replay ratio 4: ReLU (normaliser on the fresh seeds). `results/step2_rl16`, `results/step2_rl4`.

## Criteria
- P1 (primary, E1): DARL-L2Init last_acc > DARL-B-tuned (paired one-sided Wilcoxon, 6 seeds, p < 0.05)
  AND mean last_acc of DARL-L2Init >= (best competitor's mean) - 0.01.
- P2 (E1, mechanism check): DARL-L2Init's parameter norm growth (late/early, as in PREREG_DIAG) is
  lower than DARL-B-tuned's on every seed. (Diagnostics on for DARL-L2Init and DARL-B-tuned only.)
- S1 (secondary, E2): DARL-L2Init vs each competitor, per task: mean difference, seeds won, Holm over
  competitors; and DARL-L2Init >= DARL-B-tuned - 0.01 on both tasks (the fix must not break the MLP result).
- S2 (secondary, E3): DARL-L2Init at rr16 vs DARL-B-tuned and vs ReDo (one-sided / two-sided Wilcoxon),
  and the S2 half-recovery bar (score >= ReLU16 + 0.5 (1 - ReLU16)) on the fresh seeds.
- Every outcome is reported; if P1 fails, the paper says so and keeps the step-1 diagnosis as the result.

## Device
Runs keep the Mac awake for their whole duration (caffeinate held until the queues end) and keep the
2 h run / 30 min pause cooling cycle; pausing does not change any computation.
