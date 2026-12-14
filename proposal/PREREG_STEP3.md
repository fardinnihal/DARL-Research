# Pre-registration: step 3 (more seeds, same scale)
(written 12 Dec 2026, after step 2 (results/step2_report.md) and before any step-3 run)

## Why
Step 2 passed P1, P2 and S2, but with 6 seeds a two-sided Wilcoxon cannot go below p = 0.031, so the
Holm-corrected comparison against 6 competitors on Continual ImageNet was stuck at p = 0.19 even with
6/6 wins. Step 3 adds fresh seeds only. Nothing is tuned: every arm keeps the exact configuration of
step 2 (DARL-L2Init c from results/step2_tuned.json; competitors from ci_tuned.json). No new arms,
no new tasks. After step 3 no further experiments are planned before writing.

## Runs (fresh seeds 16-23, never used by any experiment)
- F1 Continual ImageNet (400 tasks, S1 protocol), same 8 arms as E1 -> `results/step3_ci`.
  Diagnostics on for DARL-L2Init and DARL-B-tuned.
- F2 DQN replay ratio 16, breakout + space_invaders, DARL-L2Init, DARL-B-tuned, ReLU, ReLU-ReDo
  -> `results/step3_rl16`; ReLU at replay ratio 4 -> `results/step3_rl4` (normaliser).
- MLP: not rerun (E2 already used 10 seeds; its outcome, including the failed randlabel_hard
  no-break check, stands as reported).

## Analysis (fixed now)
Primary sample: pooled seeds 10-23 (n = 14; step-2 seeds 10-15 plus step-3 seeds 16-23). Pooling is
decided here, before the new data. The new seeds 16-23 alone (n = 8) are always reported too.
- Q1 (primary, CI): DARL-L2Init vs each of the 6 competitors (ReLU, LReLU-0.3, ReDo, CBP, SnP,
  L2Init), last_acc, paired two-sided Wilcoxon, Holm over the 6. Met if every Holm p < 0.05 and
  every mean difference > 0.
- Q2 (CI): DARL-L2Init > DARL-B-tuned, one-sided Wilcoxon, p < 0.05; and parameter-norm growth
  lower on every seed with diagnostics.
- Q3 (RL): normalised score (per-seed-pool normaliser: mean ReLU rr4 of the same seed pool, per
  game; then mean over games). DARL-L2Init vs DARL-B-tuned and vs ReDo, two-sided Wilcoxon, Holm
  over the 2. Met if both Holm p < 0.05 with positive differences. Half-recovery bar reported.
- Replication check: on seeds 16-23 alone, the sign of every Q1/Q2/Q3 mean difference matches step 2.
- Every outcome is reported, including failures.

## Device
Mac only: GPU 3 Continual ImageNet processes, CPU 6 DQN workers; caffeinate held for the queues;
2 h run / 30 min pause cooling cycle (pausing does not change any computation).
