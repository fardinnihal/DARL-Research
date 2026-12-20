# Pre-registration: step 5 (confirmation on new seeds and the two-cause rule)
(written 19 Dec 2026, after step 4 (results/step4_report.md) and before any step-5 run)

## Why
Step 4 left two open questions. (1) On MVTec AD, DARL + L2-Init beat DARL alone by 1.1 points on 8/10
seeds, not significant (Holm p = 0.11). (2) On Continual ImageNet, LeakyReLU 0.3 + L2-Init matched
DARL + L2-Init, which suggests the general claim is a *two-cause rule*: pairing any remedy for dead
units with a remedy for weight growth beats either remedy alone. Step 5 tests both on data not yet used.
To avoid optional stopping (adding seeds until p < 0.05), the confirmatory test for (1) uses the **new
seeds only**; the pooled analysis is secondary. Nothing is re-tuned: every setting is copied from
earlier steps.

## C1: MVTec AD, new seeds 20-29 (confirmatory)
- Protocol exactly as step 4 I1 (same code, same 8 arms, same transferred settings). `results/step5_mvtec`.
- **H1 (primary)**: on seeds 20-29 alone, DARL-L2Init last_acc > DARL-B-tuned, paired two-sided Wilcoxon,
  p < 0.05 with a positive mean difference.
- H1b (secondary): pooled seeds 10-29 (n = 20), DARL-L2Init vs each of the 7 others, Holm over 7.
- Gate as before (ReLU first_acc - last_acc >= 0.05 on seeds 20-29); if failed, H1 is not claimed.

## C2: the two-cause rule on MVTec AD
- New arms on MVTec: LReLU-0.3-L2Init and ReLU-ReDo-L2Init, c = 1e-4 (selected on Continual ImageNet
  in step 4, transferred unchanged; ReDo uses its Continual ImageNet schedule). Seeds 10-29.
- **H2**: for each dead-unit remedy X in {DARL-B-tuned, LReLU-0.3, ReLU-ReDo-tuned}, X + L2-Init beats
  X alone and beats ReLU-L2Init (6 paired two-sided Wilcoxon tests, Holm over 6, seeds 10-29).
  Met if all 6 Holm p < 0.05 with positive differences; the number met is always reported.

## C3: the two-cause rule in RL (DQN, replay ratio 16)
- Games: breakout, space_invaders, asterix, freeway, seaquest. New arms: LReLU-0.3 and LReLU-0.3-L2Init
  (c = 1e-4, DARL-L2Init's RL value, transferred), seeds 10-19. `results/step5_rl16`.
  Existing runs on the same seeds are reused for DARL-L2Init, DARL-B-tuned, ReLU, ReLU-ReDo and the
  ReLU rr4 normaliser (step 2/3 for breakout and space_invaders, step 4 for the other three).
- Score per seed = mean over the 5 games of final return / mean ReLU rr4 return of that game.
- **H3**: LReLU-0.3-L2Init > LReLU-0.3 (paired two-sided Wilcoxon, p < 0.05, positive difference).
- Reported, not a criterion: DARL-L2Init vs LReLU-0.3-L2Init (does DARL matter within the combination in RL?),
  and per-game results.

## Code change
`tier_rl/dqn.py` applies the L2-Init penalty to any arm whose name ends in "-L2Init" (previously only
DARL-L2Init); results of existing arms are unchanged.

## Reporting
`scripts/step5_report.py` judges H1, H1b, H2 and H3; all outcomes are reported, including failures.

## Device
Mac only. GPU: C1 and C2 (3 processes, 120 runs). CPU: C3 (6 workers, 100 runs). caffeinate held;
2 h run / 30 min pause cooling cycle.
