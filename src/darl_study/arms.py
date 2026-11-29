"""Arms shared by Tiers B (vision) and C (plasticity).

Every arm is a name -> (activation factory, uses_redo). DARL hyperparameters:
    default  (proposal):            alpha_min 0.01, alpha_max 0.3, p 2, rho 0.99, signal B
    tuned    (Tier A ablation best, chosen on seeds 0-9 of Tier A only, never on
              the tasks below):     alpha_min 0.01, alpha_max 0.6, p 1, rho 0.9,  signal B
"""

from __future__ import annotations

from typing import Callable, Dict, Tuple

from torch import nn

from darl_study.activations import DARL

DARL_DEFAULT = dict(alpha_min=0.01, alpha_max=0.3, p=2.0, rho=0.99, signal="B")
DARL_TUNED = dict(alpha_min=0.01, alpha_max=0.6, p=1.0, rho=0.9, signal="B")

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
}


def make(arm: str, n: int, seed: int) -> nn.Module:
    return ARMS[arm][0](n, seed)


def uses_redo(arm: str) -> bool:
    return ARMS[arm][1]
