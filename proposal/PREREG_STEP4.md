# Pre-registration: step 4 (industrial context and reviewer-proofing)
(written 15 Dec 2026, after step 3 (results/step3_report.md) and before any step-4 run)

## Why
Faculty feedback on the earlier draft: the finding is good, but the paper needs a context: which industry
does it serve? Decision: **smart manufacturing**: models that must keep learning after deployment,
(a) automated visual quality inspection on production lines whose products and defects keep changing, and
(b) learning-based control that must learn from little real interaction (high replay ratio).
Step 4 adds the evidence a Q1 reviewer will ask for: (I1) a real industrial dataset, (N1) proof that
the gain is not just "adding L2-Init to anything", (G1) more RL environments. Nothing in DARL + L2-Init
is re-tuned for any of them.

## I1: continual visual inspection on MVTec AD (industrial benchmark)
- Data: MVTec AD (Bergmann et al., CVPR 2019; CC BY-NC-SA 4.0), 15 products, all 5,354 images,
  resized to 64x64 RGB (`scripts/build_mvtec.py` -> `data/mvtec/mvtec64.npz`).
- Stream ("a production line that keeps switching products"): 300 tasks. The 15 products are visited
  in a new seed-dependent random order in each of 20 cycles. Each task is the inspection decision for
  the current product: good vs defective (all its defect types), balanced classes.
- Split per seed and product, fixed for the whole run: 30% of the defective images (at least 5) and the
  same number of good images are test images and are never trained on. On each visit the training set
  is all remaining defective images plus an equal number of good images drawn afresh from the remaining
  good images (a new production batch). Which class is label 0 is random per task; the 2-unit head is
  re-initialised per task (as in Continual ImageNet).
- Network and training: the Continual ImageNet CNN (input 64x64, so the first FC layer has
  128x6x6 inputs), Adam 1e-3, batch 32, 50 epochs per task, random horizontal/vertical flips.
- Arms: the same 8 as E1 with the **Continual ImageNet settings transferred unchanged** (deployment
  without re-tuning): DARL-L2Init (c = 1e-4), DARL-B-tuned, ReLU, LReLU-0.3, ReDo, CBP, SnP, L2Init.
- Seeds 10-19 (10 seeds). `results/step4_mvtec`.
- Metric: last_acc = mean test accuracy over the last 10% of tasks (as before); also first_acc, drop.
- Gate: plasticity loss must exist: ReLU's last_acc is at least 0.05 below its first_acc (mean over
  seeds). If not, I1 is reported as "no plasticity loss in this setting" and R1 is not claimed.
- R1: DARL-L2Init vs each of the 7 others: paired two-sided Wilcoxon, Holm over the 7. Met if every
  Holm p < 0.05 with a positive mean difference. Seeds won and mean differences always reported.

## N1: is it just "add L2-Init"? (Continual ImageNet)
- New arms: ReLU-ReDo-L2Init (ReDo with its tuned schedule + L2-Init) and LReLU-0.3-L2Init.
  c chosen from {1e-5, 1e-4, 1e-3} on held-out seed 100 by last_acc (as DARL-L2Init was).
- Evaluation seeds 10-23 (n = 14), compared with the existing DARL-L2Init runs on the same seeds.
  `results/step4_ci`.
- R2: DARL-L2Init > each combination, paired two-sided Wilcoxon, Holm over the 2, p < 0.05 with a
  positive difference. If not met, the paper says the gain comes from the combination of a plasticity
  fix with L2-Init, not from DARL specifically.

## G1: more RL environments (MinAtar, replay ratio 16)
- Games: asterix, freeway, seaquest. Arms at rr16: DARL-L2Init (c = 1e-4 from step 2), DARL-B-tuned,
  ReLU, ReLU-ReDo; ReLU at rr4 as normaliser. Seeds 10-19. `results/step4_rl16`, `results/step4_rl4`.
- Gate per game: ReLU rr16 mean final return < ReLU rr4 (plasticity loss present).
- R3: on the games that pass the gate, mean normalised score of DARL-L2Init > ReDo and > DARL-B-tuned
  (paired two-sided Wilcoxon on per-seed mean scores, Holm over 2, p < 0.05). Per-game results always reported.

## Reporting
`scripts/step4_report.py` judges every criterion; all outcomes are reported, including failures.
After step 4 the experiments are closed and the paper is written.

## Device
Mac only. GPU: I1 and N1 (3 processes). CPU: G1 (6 workers). caffeinate held; 2 h run / 30 min pause
cooling cycle (pausing does not change any computation).
