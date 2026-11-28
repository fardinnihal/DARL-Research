"""Continual backpropagation (Dohare et al., Nature 2024), generate-and-test for MLPs.

Every step, per hidden layer: each unit's age increases by 1 and its contribution utility
    u_j <- eta * u_j + (1 - eta) * mean_batch|h_j| * sum_k |w_kj|   (w: outgoing weights)
is updated. A fraction ``rate`` of the mature units (age > ``maturity``) is replaced per
step, accumulated fractionally: the lowest-utility mature units get fresh incoming
weights (He normal, as at initialisation), zero bias, zero outgoing weights, utility 0,
age 0, and their Adam moments are cleared. Defaults are the paper's (rate 1e-4,
maturity 100, eta 0.99).
"""

from __future__ import annotations

import math
from typing import List

import torch
from torch import nn


class CBP:
    def __init__(self, linears: nn.ModuleList, opt: torch.optim.Optimizer, rate: float = 1e-4,
                 maturity: int = 100, eta: float = 0.99, seed: int = 0):
        self.lin, self.opt = linears, opt
        self.rate, self.maturity, self.eta = rate, maturity, eta
        n_hidden = len(linears) - 1
        self.util = [torch.zeros(linears[l].out_features) for l in range(n_hidden)]
        self.age = [torch.zeros(linears[l].out_features, dtype=torch.long) for l in range(n_hidden)]
        self.acc = [0.0] * n_hidden
        self.gen = torch.Generator().manual_seed(seed)
        self.n_replaced = 0

    def _clear_adam(self, prm, idx):
        st = self.opt.state.get(prm)
        if st:
            st["exp_avg"][idx] = 0.0
            st["exp_avg_sq"][idx] = 0.0

    @torch.no_grad()
    def step(self, post: List[torch.Tensor]) -> None:
        for l, h in enumerate(post):
            lin_in, lin_out = self.lin[l], self.lin[l + 1]
            contrib = h.abs().mean(0) * lin_out.weight.abs().sum(0)
            self.util[l].mul_(self.eta).add_((1 - self.eta) * contrib)
            self.age[l] += 1
            mature = self.age[l] > self.maturity
            n_mature = int(mature.sum())
            if n_mature == 0:
                continue
            self.acc[l] += self.rate * n_mature
            k = int(self.acc[l])
            if k < 1:
                continue
            self.acc[l] -= k
            u = torch.where(mature, self.util[l], torch.full_like(self.util[l], math.inf))
            idx = torch.topk(u, k, largest=False).indices
            fan_in = lin_in.in_features
            lin_in.weight[idx] = torch.randn(k, fan_in, generator=self.gen) * math.sqrt(2.0 / fan_in)
            lin_in.bias[idx] = 0.0
            lin_out.weight[:, idx] = 0.0
            self._clear_adam(lin_in.weight, (idx,))
            self._clear_adam(lin_in.bias, (idx,))
            self._clear_adam(lin_out.weight, (slice(None), idx))
            self.util[l][idx] = 0.0
            self.age[l][idx] = 0
            self.n_replaced += k
