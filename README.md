# DARL: Deadness-Adaptive Rectified Linear Units

**Keeping neural networks able to learn when they are trained without end.**

DARL is a drop-in replacement for `nn.ReLU` built for networks that keep training on changing data:
continual learning, reinforcement learning and models that are fine-tuned again and again. It finds the
neurons that are "dying" and lets gradient reach them again. It does this without resetting any weights,
without needing to know when the data changes, and with **no extra cost at inference**.

This repository holds the full research study: the method, experiments at several levels (from small MLPs to
Continual ImageNet and deep reinforcement learning), every baseline, the pre-registration documents and the
progress reports. Every number below comes from runs in this repository. Pass/fail criteria were written
before each experiment, and failures are reported as well as successes.

---

## Contents

1. [The problem: loss of plasticity](#1-the-problem-loss-of-plasticity)
2. [The idea: DARL](#2-the-idea-darl)
3. [How the research is done](#3-how-the-research-is-done)
4. [Main results so far](#4-main-results-so-far)
5. [Where this can be used](#5-where-this-can-be-used)
6. [Limitations](#6-limitations)
7. [Status and roadmap](#7-status-and-roadmap)
8. [Install and use](#8-install-and-use)
9. [Reproducing the experiments](#9-reproducing-the-experiments)
10. [Repository layout](#10-repository-layout)
11. [Documents](#11-documents)

---

## 1. The problem: loss of plasticity

Most deep learning assumes a model is trained once on a fixed dataset. Many real systems never stop
training: recommendation and fraud-detection models are updated every day, robots and game agents learn
from a stream of experience, and production models are fine-tuned repeatedly. A paper in *Nature*
(Dohare et al., 2024) showed that standard deep networks trained this way gradually **lose the ability to
learn anything new**. This is called *loss of plasticity*. In practice the usual remedy is still to retrain
from scratch, which is expensive and throws away what the model has learned.

The best-known cause is **dead ReLU units**. A ReLU neuron whose input is negative on every example outputs
zero and receives zero gradient, so it can never recover. Over a long training run, more and more units
die. In our Continual ImageNet runs, plain ReLU loses **77% of its units** and its accuracy falls to chance
level.

Existing remedies and their drawbacks:

| Method | What it does | Drawback |
|---|---|---|
| LeakyReLU / PReLU | small negative slope for every unit | the same leak for healthy and dying units; PReLU's slope follows the loss, not unit health |
| ReDo (Sokar et al., 2023) | resets dormant units | throws away the reset units' weights; needs a reset schedule |
| Continual Backprop (Dohare et al., 2024) | re-initialises low-utility units | same: learned weights are lost; extra bookkeeping |
| Shrink & Perturb | shrinks all weights and adds noise | acts on every weight, including healthy ones |
| L2-Init (Kumar et al., 2023) | pulls weights back towards their initial values | does not act on dead units directly |

## 2. The idea: DARL

DARL acts **only on units that are dying, only while they are dying**, and keeps everything they learned.

1. **Detect.** Each unit keeps a running deadness score `D` between 0 (healthy) and 1 (dead for a long time).
   After every training batch, `D ← ρ·D + (1 − ρ)·d`, where `d = 1` if the unit was ≤ 0 on the whole batch.
2. **Rescue.** The unit's negative slope grows with its deadness: `α = α_min + (α_max − α_min)·D^p`. A dying
   unit gets a larger slope, so gradient reaches its weights again.
3. **Switch off.** Once the unit fires again, `D` decays and the slope returns to `α_min` by itself.
4. **Deploy.** At inference `D` is frozen and the layer is an ordinary per-channel LeakyReLU. `fold_darl`
   exports it as a standard `nn.PReLU` with identical outputs, so there is no cost at deployment.

Memory cost is one number per unit. There are no weight resets, no schedules and no task boundaries.

### DARL + L2-Init (current version)

Our diagnosis experiment (Section 4.5) found that once DARL has removed dead units, a **second, separate
cause** of plasticity loss remains: the weights keep growing. The current version therefore adds the L2-Init
penalty `c·‖θ − θ₀‖²`, which keeps the weights near their starting scale. DARL handles dead units, L2-Init
handles weight growth. Only `c` is tuned, on held-out seeds.

## 3. How the research is done

The study follows practices meant to stop a new method from looking better than it is:

- **Pre-registration.** Before each experiment, the hypotheses, metrics and pass/fail criteria are written
  down and committed ([proposal/PREREG_*.md](proposal/)). Results are judged against these documents by
  scripts, not by hand.
- **Fair baselines.** Every competitor gets its own hyperparameter search. Tuning uses only held-out seeds
  (100–102), and evaluation uses different seeds.
- **Fresh seeds for confirmation.** The final tests (steps 2 and 3) use seeds 10–23, which no earlier
  experiment ever used.
- **Standard benchmarks.** The Continual ImageNet protocol of Dohare et al. (2024) and DQN on MinAtar
  (Young & Tian, 2019) at a high replay ratio, the setting where ReLU agents are known to lose plasticity.
- **Statistics.** Paired Wilcoxon signed-rank tests over seeds, Holm correction for multiple comparisons,
  and seeds won reported alongside p-values.
- **Causal controls.** Controls that give the same slopes to the *healthy* units instead of the dying ones
  ("Inverse"), frozen slopes and shuffled states, to test whether *where* the leak goes matters.
- **Honest reporting.** When a pre-registered criterion fails, the claim is removed and the failure is
  reported. Several of the results below are failures.

In total the study has completed more than 11,000 training runs (most of them small Tier A runs; over 3,000 in the other experiments), all on a single Apple-silicon Mac (MPS and CPU).

## 4. Main results so far

### 4.1 Continual learning in MLPs (random-label MNIST and CIFAR-10)

Four-layer MLP without normalisation; labels are re-randomised for every task, so each task must be learned
from scratch. Metric: accuracy on the last tasks (10 seeds).

| Method | MNIST, width 256 | CIFAR-10, width 256 | MNIST, width 1024 | CIFAR-10, width 1024 |
|---|---|---|---|---|
| ReLU | 0.113 | 0.108 | 0.108 | 0.108 |
| **DARL** (never re-tuned) | 0.611 | **0.773** | 0.886 | **0.745** |
| CReLU | **0.999** | 0.576 | – | – |
| ReDo (tuned) | 0.710 | 0.500 | 0.746 | 0.253 |
| Shrink & Perturb (tuned) | 0.640 | 0.630 | **0.907** | 0.108 |
| CBP (tuned) | 0.618 | 0.111 | 0.204 | 0.107 |
| L2-Init (tuned) | 0.434 | 0.108 | 0.466 | 0.107 |

- DARL is the **only method that never collapses** across the four task–width combinations, and it was never
  re-tuned. Every competitor wins somewhere and fails badly somewhere else.
- Moving to width 1024 with each method's width-256 settings, DARL beats all nine other methods on every
  seed. ReDo falls to 0.108, CReLU to 0.347 and Shrink & Perturb to 0.146 on at least one task.
- **Not met:** at width 256 on MNIST, CReLU, ReDo and Shrink & Perturb are better; with re-tuning at
  width 1024, Shrink & Perturb beats DARL on MNIST (0.907 vs 0.886).

![Width 256 to 1024](progress_report2/figures/fig_width.png)

### 4.2 Networks with normalisation, and standard CNNs

- With LayerNorm, ReLU units rarely die, so DARL has little to fix. ReDo is better there (MNIST 0.414 vs
  0.342; CIFAR-10 0.714 vs 0.517). Without normalisation, DARL is clearly best (0.611 / 0.773 vs ReDo
  0.323 / 0.167).
- On a standard CNN for CIFAR-10, DARL performs the same as ReLU (0.861 vs 0.860), as expected, because units
  do not die there.

### 4.3 Continual ImageNet (Dohare et al. 2024 protocol: 400 tasks, 6 seeds)

| Method | Final accuracy | Dead units |
|---|---|---|
| ReLU | 0.500 | 77% |
| DARL | 0.792 | 0.1% |
| LeakyReLU-0.3 | 0.852 | – |
| Shrink & Perturb | 0.851 | 41% |
| CBP (tuned) | 0.854 | – |
| L2-Init | 0.858 | – |
| ReDo (tuned) | 0.862 | – |

DARL beats ReLU on every seed (+29 points) and keeps almost every unit alive. It was still **6–7 points
behind every tuned competitor** and slowly lost accuracy, even though it had almost no dead units. This was
the key observation of the project: **dead units are only half of the story.**

![Continual ImageNet](progress_report2/figures/fig_cimg.png)

### 4.4 Deep reinforcement learning: DQN at a high replay ratio (MinAtar)

Training with many updates per environment step (replay ratio 16 instead of 4) makes ReLU agents lose
plasticity. Score normalised to ReLU at replay ratio 4 (6 seeds; Breakout and Space Invaders):

| Method | Normalised score | Dead units |
|---|---|---|
| ReLU, replay ratio 4 (reference) | 1.000 | 18% |
| ReLU, replay ratio 16 | 0.716 | – |
| DARL, replay ratio 16 | 0.783 | – |
| ReDo, replay ratio 16 | 0.799 | – |

![High replay ratio](progress_report2/figures/fig_rl_rr.png)

### 4.5 Diagnosis: what is the second cause? (step 1)

To find the second cause, all seven methods were rerun on Continual ImageNet with full internal measurements:
weight and gradient norms, effective rank of features, and DARL's slope statistics. Four candidate
mechanisms were defined in advance ([proposal/PREREG_DIAG.md](proposal/PREREG_DIAG.md)):

| Mechanism | Result |
|---|---|
| M1: weight growth | **Met.** DARL's parameter norm grows 2.9× (49.7 → 144), more than any other method; correlation with accuracy ρ = −0.85 |
| M2: feature-rank collapse | not met (ρ = −0.21) |
| M3: slopes stuck too high | not met (ρ = +0.62) |
| M4: vanishing gradients | not met (ρ = −0.40) |

The pre-registered rule then fixed the remedy before any new run: **DARL + L2-Init**.
Report: [results/diag_report.md](results/diag_report.md).

### 4.6 DARL + L2-Init on fresh seeds (step 2)

Seeds 10–15 (Continual ImageNet, RL) and 10–19 (MLP), never used before. Criteria: [proposal/PREREG_STEP2.md](proposal/PREREG_STEP2.md).
Full report: [results/step2_report.md](results/step2_report.md).

**Continual ImageNet** (6 seeds):

| Method | Final accuracy | Drop from its best |
|---|---|---|
| **DARL + L2-Init** | **0.877** | 0.017 |
| ReDo (tuned) | 0.867 | 0.018 |
| Shrink & Perturb | 0.863 | 0.017 |
| L2-Init | 0.863 | 0.020 |
| CBP (tuned) | 0.862 | 0.017 |
| LeakyReLU-0.3 | 0.858 | 0.031 |
| DARL (previous version) | 0.802 | 0.070 |
| ReLU | 0.532 | 0.306 |

- **P1 met:** DARL + L2-Init beats the previous DARL on 6/6 seeds (+7.5 points, p = 0.016), and now beats
  **every** competitor on 6/6 seeds.
- **P2 met:** the fix works for the predicted reason. Weight growth falls from 2.95× to 1.00×, lower on every
  seed.
- With only 6 seeds, the Holm-corrected p-value against the 6 competitors cannot go below 0.19. Step 3
  added seeds to address this (Section 4.7).

**DQN, replay ratio 16** (6 seeds, normalised to ReLU at replay ratio 4 on the same seeds):

| Method | Normalised score |
|---|---|
| **DARL + L2-Init** | **0.982** |
| DARL (previous version) | 0.859 |
| ReDo | 0.851 |
| ReLU | 0.746 |

DARL + L2-Init beats both DARL and ReDo on 6/6 seeds, and almost completely recovers the plasticity lost to
the high replay ratio (pre-registered half-recovery bar: 0.873).

**MLP, width 1024** (10 seeds):
- CIFAR-10: 0.740, the same as DARL (0.737) and far above every competitor (≤ 0.247).
- MNIST: 0.872, slightly below DARL (0.884). This fails the pre-registered "must not get worse by more than
  0.01" check by 0.002. Shrink & Perturb is best on this task (0.912). Reported as a failure.

### 4.7 Confirmation with more fresh seeds (step 3)

Seeds 16–23 added (nothing re-tuned), pooled with step 2 for **14 seeds per method**. Criteria:
[proposal/PREREG_STEP3.md](proposal/PREREG_STEP3.md). Full report: [results/step3_report.md](results/step3_report.md).

**Continual ImageNet, 14 seeds:**

| Method | Final accuracy | DARL + L2-Init wins | Holm-corrected p |
|---|---|---|---|
| **DARL + L2-Init** | **0.877** | – | – |
| ReDo (tuned) | 0.867 | 14/14 | 0.0007 |
| L2-Init | 0.862 | 14/14 | 0.0007 |
| CBP (tuned) | 0.861 | 14/14 | 0.0007 |
| Shrink & Perturb | 0.860 | 14/14 | 0.001 |
| LeakyReLU-0.3 | 0.856 | 14/14 | 0.0007 |
| DARL (previous version) | 0.799 | 14/14 | p = 0.00006 (one-sided) |
| ReLU | 0.514 | 14/14 | 0.0007 |

**DQN, replay ratio 16, 14 seeds:** DARL + L2-Init 0.992, ReDo 0.843, DARL 0.833, ReLU 0.755.
DARL + L2-Init wins 14/14 against both DARL and ReDo (Holm p = 0.0002).

- **Q1, Q2 and Q3 all met:** DARL + L2-Init is **significantly better than every competitor** on Continual
  ImageNet and in high-replay RL, and its weight growth stays at 1.00× against 2.97× for DARL (lower on 14/14 seeds).
- **Replication:** on the new seeds 16–23 alone, every result points the same way as in step 2 (8/8 wins in
  every comparison).

### 4.8 Computational cost

Training time per step on the Continual ImageNet network (median of 5 repeats):

| Method | ms / step | vs ReLU |
|---|---|---|
| ReLU | 24.57 | – |
| LeakyReLU | 24.50 | ≈ 0% |
| ReDo | 24.46 | ≈ 0% |
| Shrink & Perturb | 24.42 | ≈ 0% |
| L2-Init | 24.55 | ≈ 0% |
| CBP | 25.23 | +2.7% |
| **DARL** | 30.96 | **+26%** |

The overhead comes mostly from safety checks and an unoptimised research implementation, not from the
method itself; an optimised version is planned. At **inference DARL costs nothing**, because it folds into a
standard PReLU.

## 5. Where this can be used

DARL + L2-Init is aimed at any system that must **keep learning after deployment**. The two uses most
directly supported by our experiments:

- **Industrial visual inspection.** Quality-control cameras must keep learning new products and new defect
  types without being retrained from scratch (Continual ImageNet setting).
- **Robotics and process control with reinforcement learning.** Real interaction is expensive, so agents
  reuse data heavily (high replay ratio), which is exactly where plasticity loss is worst (DQN setting).

Other natural uses: recommendation systems whose users' tastes drift, fraud and spam detection where
attackers keep changing tactics, autonomous vehicles and drones facing new environments, and medical models
that must adapt to new hospitals and scanners.

## 6. Limitations

- **Scale.** All networks are small (up to 1024 units per layer, a 5-layer CNN), because all compute runs on
  a single Mac. Results on large models remain to be shown.
- **Seeds.** Continual ImageNet and RL use 14 seeds per method for the final method; the earlier rounds used 6.
- **Normalisation.** With LayerNorm or BatchNorm units rarely die, so DARL alone brings little benefit there
  (relevant for Transformers and modern CNNs).
- **Training cost.** +26% per training step in the current code.
- **One task where the new version did not hold.** On random-label MNIST at width 1024, DARL + L2-Init is
  slightly below plain DARL, and Shrink & Perturb is best.

## 7. Status and roadmap

| Stage | Content | Status |
|---|---|---|
| Proposal | method, hypotheses, protocol ([proposal/](proposal/)) | done |
| First round | Tier A–D, mechanism controls, MLP plasticity | done (progress report 1) |
| Second round | WP1–WP3, fair baselines B1–B4, Continual ImageNet, high-replay RL, cost | done (progress report 2) |
| Step 1 | diagnosis of the second cause: weight growth | done |
| Step 2 | DARL + L2-Init on fresh seeds | done: best on Continual ImageNet and RL |
| Step 3 | more fresh seeds (16–23, pooled n = 14) for statistical significance ([PREREG_STEP3](proposal/PREREG_STEP3.md)) | done: significant against every competitor |
| Step 4 | industrial context: continual inspection on MVTec AD; ReDo/LeakyReLU + L2-Init combinations; 3 more RL games ([PREREG_STEP4](proposal/PREREG_STEP4.md)) | done: RL criterion met; MVTec and combination criteria not met (judged by [step4_report.py](scripts/step4_report.py)) |
| Step 5 | confirmation on MVTec AD with 10 new seeds; two-cause rule (dead-unit fix + L2-Init) on MVTec and 5 RL games ([PREREG_STEP5](proposal/PREREG_STEP5.md)) | done: MVTec confirmation met (DARL + L2-Init beats all 7 competitors over 20 seeds); RL rule met; MVTec rule 4/6 (judged by [step5_report.py](scripts/step5_report.py)) |
| Paper | draft v2 rewritten around the two causes ([paper/darl_paper.pdf](paper/darl_paper.pdf)); step-4 results to be added | in progress |

## 8. Install and use

Python 3.10–3.13.

```bash
python3.12 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install torch                    # or the CPU/CUDA wheel for your machine
pip install -e ".[dev]"
python -m pytest -q
```

```python
import torch
from darl_study.activations import DARL, darl_tracking
from darl_study.activations.deploy import fold_darl

model = torch.nn.Sequential(torch.nn.Linear(784, 256), DARL(256), torch.nn.Linear(256, 10))

model.train()
with darl_tracking(model):          # marks this forward as a training step (updates D)
    loss = criterion(model(x), y)
loss.backward()
optimizer.step()

model.eval()                        # D frozen
deployable = fold_darl(model)       # plain Linear + PReLU network, identical outputs
```

`DARL(num_units, alpha_min=0.01, alpha_max=0.3, p=2.0, rho=0.99, signal="B", tau=0.025)`.
The tuned setting used in the continual-learning experiments is `alpha_max=0.6, p=1, rho=0.9`. For
DARL + L2-Init, add `c·‖θ − θ₀‖²` to the loss (see `src/darl_study/tier_ci/continual_imagenet.py`).

| `signal` | deadness signal | role |
|---|---|---|
| `"B"` | 1 if the unit is ≤ 0 on the whole batch | primary |
| `"S"` | 1 if the normalised dormancy score of max(0, z) ≤ τ | variant |
| `"F"` | fraction of the batch with z ≤ 0 | ablation only |

Causal controls: `control="frozen", frozen_alpha=...` and `control="shuffle", shuffle_seed=...`.

## 9. Reproducing the experiments

All runs are resumable: rerunning a command skips finished runs. Results go to `results/` (raw per-run files
are git-ignored; the summary reports are included).

```bash
# Tier A: deep narrow MLPs
python scripts/tier_a_run.py --config configs/tier_a/main.json
python scripts/tier_a_report.py --config configs/tier_a/main.json

# Any tier through one entry point (tiers: c = MLP plasticity, ci = Continual ImageNet, rl = DQN, ...)
python scripts/tier_run.py --tier ci --tasks cimg --arms DARL-L2Init ReLU --seeds 10-15 --workers 3 \
    --override '{"opt": "adam", "lr": 0.001, "n_tasks": 400, "epochs": 50, "device": "mps", "l2init": 0.0001}'

# Full pipelines used in this study
scripts/queue_diag.sh                                          # step 1 diagnosis
scripts/queue_step2_gpu.sh; scripts/queue_step2_cpu.sh         # step 2
scripts/queue_step3_gpu.sh; scripts/queue_step3_cpu.sh         # step 3

# Reports that judge the pre-registered criteria
python scripts/diag_report.py      # -> results/diag_report.md
python scripts/step2_report.py     # -> results/step2_report.md
python scripts/overhead_bench.py   # -> results/overhead_bench.json
```

## 10. Repository layout

```
src/darl_study/activations/   DARL layer (darl.py) and deployment folding (deploy.py)
src/darl_study/arms.py        every method compared ("arms") and their settings
src/darl_study/cbp.py         Continual Backprop baseline
src/darl_study/tier_a/        Tier A: deep narrow MLPs (Lu et al. replication and extensions)
src/darl_study/tier_b/        Tier B: standard vision networks
src/darl_study/tier_c/        Tier C: continual-learning MLPs (random-label MNIST / CIFAR-10)
src/darl_study/tier_ci/       Continual ImageNet (Dohare et al. 2024 protocol) with diagnostics
src/darl_study/tier_rl/       DQN on MinAtar (continual and high replay ratio)
src/darl_study/tier_d/        small character-level GPT
src/darl_study/a1/            earlier Stage 2 A1 study, kept for reproducibility
configs/                      experiment configurations
scripts/                      run, queue, report, figure and benchmark scripts
proposal/                     research proposal, reviewer response, pre-registration documents
progress_report/, progress_report2/   progress reports (LaTeX + PDF + figures)
paper/                        paper draft
results/                      summary reports and tuned settings (raw runs not tracked)
tests/                        unit and integration tests
```

## 11. Documents

- Paper draft v2: [paper/darl_paper.pdf](paper/darl_paper.pdf)
- Research proposal: [proposal/DARL_Research_Proposal_v2.pdf](proposal/DARL_Research_Proposal_v2.pdf)
- Response to reviewer: [proposal/Response_to_Reviewer.pdf](proposal/Response_to_Reviewer.pdf)
- Progress report 1: [progress_report/DARL_Progress_Report.pdf](progress_report/DARL_Progress_Report.pdf)
- Progress report 2 (17 pages): [progress_report2/DARL_Progress_Report_2.pdf](progress_report2/DARL_Progress_Report_2.pdf)
- Pre-registrations: [baselines](proposal/PREREG_BASELINES.md), [WP1–WP2](proposal/PREREG_WP1_WP2.md),
  [WP3](proposal/PREREG_WP3.md), [scope](proposal/PREREG_SCOPE.md), [diagnosis](proposal/PREREG_DIAG.md),
  [step 2](proposal/PREREG_STEP2.md), [step 3](proposal/PREREG_STEP3.md), [step 4](proposal/PREREG_STEP4.md), [step 5](proposal/PREREG_STEP5.md)
- Result reports: [diagnosis](results/diag_report.md), [step 2](results/step2_report.md), [step 3](results/step3_report.md),
  [baselines](results/baselines_report.md), [work packages](results/wp_report.md), [WP3](results/wp3_report.md),
  [hypotheses](results/hypotheses_report.md)

### Key references

- Dohare et al. (2024). Loss of plasticity in deep continual learning. *Nature*.
- Sokar et al. (2023). The dormant neuron phenomenon in deep reinforcement learning. *ICML*.
- Kumar et al. (2023). Maintaining plasticity in continual learning via regenerative regularization (L2-Init).
- Lyle et al. (2024). Disentangling the causes of plasticity loss in neural networks.
- Lu et al. (2020). Dying ReLU and initialization: theory and numerical examples.
- Young & Tian (2019). MinAtar: an Atari-inspired testbed for reinforcement learning experiments.
