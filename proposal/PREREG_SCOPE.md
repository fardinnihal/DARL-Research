# Pre-registration: scope extension (Continual ImageNet, high replay-ratio RL)
(written 5 Dec 2026, before any result of these experiments; the pilot below was launched at the
same time and its rule is fixed here before it finishes)

DARL is not re-tuned: DARL-B-tuned (alpha_max 0.6, p 1, rho 0.9, signal B, chosen on Tier A only).

## S1. Continual ImageNet (Dohare et al., Nature 2024)
Code: `src/darl_study/tier_ci/continual_imagenet.py`; data `data/imagenet32/ci.npy`
(ImageNet-1k 32x32, first 700 training images per class: 600 train / 100 test).
Each task: binary classification between two classes (seed-dependent pairing); the network is
never reset except the 2-unit head, which is re-initialised at every task. Network of Dohare et al.
(3 conv + 2 FC hidden layers, 32/64/128 channels, 128/128 units). 400 tasks, 50 epochs per task,
mini-batch 100, per-task input standardisation. GPU (MPS).
Metric: test accuracy (200 images) after each task. last_acc = mean over the last 40 tasks;
plasticity_drop = best 40-task moving average minus last_acc.

**Pilot (protocol choice, held-out seeds 100-101, ReLU only).** Two optimisers: Adam (lr 1e-3) and
SGD (lr 0.01, momentum 0.9). Rule: use Adam if ReLU's mean plasticity_drop over the two pilot seeds
is >= 0.05; otherwise SGD if it meets that; otherwise the optimiser with the larger drop (and C1
below decides whether any claim is possible).

**Baseline tuning (held-out seed 100, full protocol, selection by last_acc):**
- ReDo (tau, every) in {(0.025, 1000), (0.1, 1000)}
- CBP replacement rate in {1e-4, 1e-3} (maturity 100)
- Shrink & Perturb (lambda, sigma) in {(0.9, 0.01), (0.7, 0.1)} at every task boundary
- L2-init c in {1e-4, 1e-3}
Selection is automatic (`scripts/ci_select.py`) -> `results/ci_tuned.json`.

**Evaluation:** seeds 0-5; arms ReLU, LReLU-0.3, DARL-B-tuned, ReLU-ReDo-tuned, ReLU-CBP-tuned,
ReLU-SnP, ReLU-L2Init (tuned values). Results `results/tier_ci`.
- C1 (regime): ReLU mean plasticity_drop >= 0.05. If not, "no plasticity loss in this regime" and
  no claim about DARL.
- C2 (primary): DARL-B-tuned last_acc > ReLU last_acc, paired one-sided Wilcoxon over the 6 seeds,
  p < 0.05 (minimum attainable p = 0.016).
- C3 (secondary, descriptive): DARL-B-tuned vs each tuned baseline and LReLU-0.3: mean difference,
  95% bootstrap CI, seeds won, two-sided Wilcoxon with Holm over the 5. With 6 seeds the smallest
  Holm-adjusted p is 0.156, so C3 cannot reach significance; it is reported as an effect size only.

## S2. High replay-ratio DQN on MinAtar
Code: `src/darl_study/tier_rl/dqn.py` (unchanged; single game, 250k steps). Games: breakout,
space_invaders (the two MinAtar games where our DQN learns non-trivially at this budget).
Replay ratio 16 (16 gradient updates per environment step) vs the default 4. CPU.
Arms at rr 16: ReLU, DARL-B-tuned, ReLU-ReDo (tau 0.025, every 1000, the ReDo paper default).
Arms at rr 4: ReLU, DARL-B-tuned. Seeds 0-5. Results `results/tier_rl_rr4`, `results/tier_rl_rr16`.
Score of a run: final_return normalised by the mean final_return of ReLU at rr 4 on that game;
per seed, the mean over the two games.
- R1 (regime): ReLU's mean score at rr 16 <= 0.9 (i.e. raising the replay ratio costs ReLU at least
  10%). If not, "no replay-ratio plasticity loss in this regime" and no claim about DARL.
- R2 (primary): DARL-B-tuned at rr 16 scores higher than ReLU at rr 16 (paired one-sided Wilcoxon,
  6 seeds, p < 0.05) AND recovers at least half of ReLU's loss: DARL16 >= ReLU16 + 0.5 (1 - ReLU16).
- Secondary (reported): ReLU-ReDo vs ReLU at rr 16; DARL-B-tuned vs ReLU-ReDo at rr 16; dormant
  fractions.

## Device-health protocol
All runs go under `scripts/duty_cycle.sh` (2 h running, 30 min paused). Pausing does not change
any computation (processes are stopped and resumed), so it has no effect on results.
