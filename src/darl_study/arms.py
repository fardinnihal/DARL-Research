"""Arms shared by Tiers B (vision) and C (plasticity).

Every arm is a name -> (activation factory, uses_redo). DARL hyperparameters:
    default  (proposal):            alpha_min 0.01, alpha_max 0.3, p 2, rho 0.99, signal B
    tuned    (Tier A ablation best, chosen on seeds 0-9 of Tier A only, never on
              the tasks below):     alpha_min 0.01, alpha_max 0.6, p 1, rho 0.9,  signal B
"""

from __future__ import annotations

from typing import Callable, Dict, Tuple

import torch
from torch import nn

from darl_study.activations import DARL

DARL_DEFAULT = dict(alpha_min=0.01, alpha_max=0.3, p=2.0, rho=0.99, signal="B")
DARL_TUNED = dict(alpha_min=0.01, alpha_max=0.6, p=1.0, rho=0.9, signal="B")
# WP1 (proposal/PREREG_WP1_WP2.md): same slopes, dormancy signal S with the ReDo threshold
DARL_S = {**DARL_DEFAULT, "signal": "S", "tau": 0.025}
DARL_S_TUNED = {**DARL_TUNED, "signal": "S", "tau": 0.025}

class CReLU(nn.Module):
    """Concatenated ReLU (Shang et al. 2016; Abbas et al. 2023): [relu(z), relu(-z)], doubling
    the feature width. The MLP doubles the input width of the next affine map."""

    def forward(self, z):
        return torch.cat([torch.relu(z), torch.relu(-z)], dim=1)


Factory = Callable[[int, int], nn.Module]  # (num_units, rng seed) -> module


def _darl(base, **kw) -> Factory:
    def f(n: int, seed: int) -> nn.Module:
        extra = {"shuffle_seed": seed} if kw.get("control") not in (None, "inverse") else {}
        return DARL(n, **base, **kw, **extra)
    return f


ARMS: Dict[str, Tuple[Factory, bool]] = {
    "ReLU": (lambda n, s: nn.ReLU(), False),
    "LReLU-0.01": (lambda n, s: nn.LeakyReLU(0.01), False),
    "LReLU-0.1": (lambda n, s: nn.LeakyReLU(0.1), False),
    "LReLU-0.3": (lambda n, s: nn.LeakyReLU(0.3), False),
    "PReLU": (lambda n, s: nn.PReLU(n, init=0.25), False),
    "RReLU": (lambda n, s: nn.RReLU(), False),
    "GELU": (lambda n, s: nn.GELU(), False),
    "ReLU-ReDo": (lambda n, s: nn.ReLU(), True),
    # continual backprop (Dohare et al. 2024); the training loop applies it (see darl_study.cbp)
    "ReLU-CBP": (lambda n, s: nn.ReLU(), False),
    "ReLU-CBP-tuned": (lambda n, s: nn.ReLU(), False),
    "DARL-B": (_darl(DARL_DEFAULT), False),
    "DARL-B-tuned": (_darl(DARL_TUNED), False),
    "Shuffle": (_darl(DARL_DEFAULT, control="shuffle"), False),
    "Shuffle-tuned": (_darl(DARL_TUNED, control="shuffle"), False),
    "Random-iid": (_darl(DARL_DEFAULT, control="random"), False),
    "Inverse": (_darl(DARL_DEFAULT, control="inverse"), False),
    "Random-fixed": (_darl(DARL_DEFAULT, control="random_fixed"), False),
    # Noisy-DARL: noise level fixed at 0.05 in the Tier A mechanism config before any
    # result was seen; Tiers B and C test it out of sample.
    "DARL-N": (_darl(DARL_DEFAULT, control="noise", noise_std=0.05), False),
    "DARL-N-tuned": (_darl(DARL_TUNED, control="noise", noise_std=0.05), False),
    # WP1 arms, fixed in proposal/PREREG_WP1_WP2.md before any run
    "DARL-S": (_darl(DARL_S), False),
    "DARL-S-tuned": (_darl(DARL_S_TUNED), False),
    "DARL-ReDo-tuned": (_darl(DARL_TUNED), True),
    # Baseline extension (proposal/PREREG_BASELINES.md). Shrink & Perturb, L2-init and the
    # ReDo/CBP schedules are applied by the training loop; their hyperparameters are chosen on
    # held-out seeds 100-102 only, exactly as for CBP.
    "CReLU": (lambda n, s: CReLU(), False),
    "ReLU-SnP": (lambda n, s: nn.ReLU(), False),
    "ReLU-L2Init": (lambda n, s: nn.ReLU(), False),
    "ReLU-ReDo-tuned": (lambda n, s: nn.ReLU(), True),
    # amendment A1: re-selected on the extended held-out grid
    "ReLU-SnP-ext": (lambda n, s: nn.ReLU(), False),
    "ReLU-ReDo-tuned-ext": (lambda n, s: nn.ReLU(), True),
    # amendment A2 (exploratory, post hoc): DARL-B-tuned plus ReDo with the B1-tuned schedule
    "DARL-B-tuned+ReDo": (_darl(DARL_TUNED), True),
    # B4: baselines re-tuned at width 1024 (held-out seeds 100-102)
    "ReLU-ReDo-tuned-w": (lambda n, s: nn.ReLU(), True),
    "ReLU-SnP-w": (lambda n, s: nn.ReLU(), False),
    "ReLU-L2Init-w": (lambda n, s: nn.ReLU(), False),
    "ReLU-CBP-w": (lambda n, s: nn.ReLU(), False),
    # next round, step 2 (proposal/PREREG_DIAG.md, variant V-b picked by scripts/diag_report.py):
    # DARL-B-tuned plus the L2-Init penalty; its strength is chosen on held-out seeds only
    "DARL-L2Init": (_darl(DARL_TUNED), False),
    # step 4, N1 (proposal/PREREG_STEP4.md): other plasticity fixes plus the same L2-Init penalty
    "ReLU-ReDo-L2Init": (lambda n, s: nn.ReLU(), True),
    "LReLU-0.3-L2Init": (lambda n, s: nn.LeakyReLU(0.3), False),
}


def make(arm: str, n: int, seed: int) -> nn.Module:
    return ARMS[arm][0](n, seed)


def uses_redo(arm: str) -> bool:
    return ARMS[arm][1]
