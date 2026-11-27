# DARL — Deadness-Adaptive Rectified Linear Units

## What it is for

DARL is a drop-in replacement for `nn.ReLU` whose purpose is to **keep every neuron of a network trainable for the whole of training**.

A ReLU neuron whose input is negative on every example outputs zero and receives zero gradient, so it can never learn again ("dead"). Dead neurons waste capacity, can make deep narrow networks collapse to a constant function, and accumulate in long-running or continually trained models such as RL agents, where they are a major cause of *loss of plasticity*: the model stops being able to learn.

DARL fixes this per neuron:

1. **Detect** — each neuron keeps a running health score `D` (0 = healthy, 1 = dead for a long time).
2. **Rescue** — a dying neuron's negative slope rises from 0.01 towards 0.3, so gradient reaches its weights again.
3. **Switch off** — when it fires again, `D` decays and the slope returns to 0.01 by itself.
4. **Deploy** — at inference the layer is an ordinary per-channel LeakyReLU; `fold_darl` exports it as a standard `nn.PReLU` with identical outputs and no extra cost.

Unlike LeakyReLU (same leak for every unit), PReLU (slope follows the loss, not health), RAI (only at initialisation) and ReDo / continual backprop (revive units by throwing away their weights), DARL acts only on dying units, continuously, and keeps what they have learned. Whether that makes it *better* is what the study tests — see the research proposal in [proposal/](proposal/).

## Install

Python 3.10–3.13.

```bash
python3.12 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install torch                    # or the CPU/CUDA wheel for your machine
pip install -e ".[dev]"
python -m pytest -q                  # 643 passed, 1 skipped (CUDA-only test)
```

## Use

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

`DARL(num_units, alpha_min=0.01, alpha_max=0.3, p=2.0, rho=0.99, signal="B", tau=0.025)`

| `signal` | deadness signal | role |
|---|---|---|
| `"B"` | 1 if the unit is ≤ 0 on the whole batch (Eq. 3) | primary |
| `"S"` | 1 if the normalised dormancy score of max(0, z) ≤ τ (Eq. 4) | variant |
| `"F"` | fraction of the batch with z ≤ 0 | ablation only |

Causal controls (proposal Sec. 3.5): `control="frozen", frozen_alpha=...` and `control="shuffle", shuffle_seed=...`.

## Tier A experiments (deep narrow MLPs, CPU)

```bash
python scripts/tier_a_run.py --config configs/tier_a/smoke.json      # pipeline check, ~20 s
python scripts/tier_a_run.py --config configs/tier_a/tune.json       # LeakyReLU slope tuning
python scripts/tier_a_tune.py --config configs/tier_a/tune.json --out configs/tier_a/tuned_slopes.json
python scripts/tier_a_run.py --config configs/tier_a/main.json       # 3 settings x 20 arms x 50 seeds
python scripts/tier_a_report.py --config configs/tier_a/main.json    # report.md + summary.json
python scripts/tier_a_figures.py --config configs/tier_a/main.json   # figures
python scripts/tier_a_run.py --config configs/tier_a/ablation.json   # Sec. 3.5(d) sweep
```

Runs are resumable: rerunning a command skips finished runs. Results go to `results/tier_a/` (git-ignored).

Settings: S1 `|x|`, 10 layers, width 2 (Lu et al. replication gate); S2 `|x|`, 20 layers, width 4; S3 2-D target `(|x1+x2|, |x1−x2|)`, 20 layers, width 4.
Arms: ReLU (He, RAI), LeakyReLU (0.01, tuned), PReLU, RReLU, ELU, SELU, GELU, SiLU, Mish, Smooth-Leaky, ReLU+ReDo, DARL-B/S/F, DARL-B+RAI, and the slope-matched, per-unit frozen and state-shuffled controls (paired with DARL-B by seed).

## Repository layout

```
src/darl_study/activations/   DARL layer (darl.py) and deployment folding (deploy.py)
src/darl_study/tier_a/        Tier A pipeline: core (data, models, training, metrics, ReDo), runner, stats
src/darl_study/a1/            earlier Stage 2 A1 study (DARL-F signal, p = 1), kept for reproducibility
configs/tier_a/, configs/a1/  experiment configurations
scripts/                      command-line entry points
proposal/                     research proposal (LaTeX source and PDF)
tests/                        unit and integration tests
```
