"""Deployment of trained DARL networks (proposal Sec. 3.1, "Inference and cost").

At inference the DARL state is frozen, so each DARL layer is exactly a LeakyReLU
with one fixed slope per unit. ``fold_darl`` returns a copy of a model in which
every DARL module is replaced by a standard ``nn.PReLU`` whose (non-trainable)
weights are those slopes. PReLU computes max(0, x) + a * min(0, x), which is
bitwise equal to DARL's torch.where(x >= 0, x, a * x) in eval mode, so the
folded model gives identical outputs, has no DARL code or state, and runs in
any runtime that supports PReLU (TorchScript, ONNX, mobile).

``zero_healthy_below`` is an optional post-hoc approximation of DARL-anneal:
units whose health state D_j is at or below the threshold (never or no longer
dying) get slope exactly 0, i.e. become plain ReLUs that output exact zeros.
This changes the function slightly (their slope was alpha_min); the training-
time DARL-anneal schedule of the proposal fine-tunes through that change and is
part of Tier D.
"""

from __future__ import annotations

import copy
from typing import Dict, Optional

import torch
from torch import nn

from .darl import DARL

__all__ = ["fold_darl", "darl_slopes"]


@torch.no_grad()
def darl_slopes(m: DARL, zero_healthy_below: Optional[float] = None) -> torch.Tensor:
    """Slopes a DARL module applies in eval mode (controls included)."""
    a = m.applied_alpha(training_step=False).detach().clone().float()
    if zero_healthy_below is not None:
        d = m.D if m.control != "shuffle" else m.D[m.eval_perm]
        if m.control != "frozen":
            a[d <= zero_healthy_below] = 0.0
    return a


def fold_darl(model: nn.Module, zero_healthy_below: Optional[float] = None,
              report: Optional[Dict[str, int]] = None) -> nn.Module:
    """Return an eval-mode copy of ``model`` with every DARL replaced by a frozen PReLU.

    Only channel-first DARL modules (``unit_dim == 1``) can be expressed as
    PReLU; others raise ValueError. If ``report`` is a dict, it receives the
    number of folded layers and of units given slope 0.
    """
    out = copy.deepcopy(model).eval()
    n_layers = n_zero = 0

    def replace(parent: nn.Module) -> None:
        nonlocal n_layers, n_zero
        for name, child in parent.named_children():
            if isinstance(child, DARL):
                if child.unit_dim != 1:
                    raise ValueError(f"{name}: only unit_dim=1 DARL layers fold into PReLU")
                a = darl_slopes(child, zero_healthy_below)
                pr = nn.PReLU(num_parameters=child.num_units)
                pr.weight.data.copy_(a.to(pr.weight.dtype))
                pr.weight.requires_grad_(False)
                pr.to(child.D.device)
                setattr(parent, name, pr)
                n_layers += 1
                n_zero += int((a == 0).sum())
            else:
                replace(child)

    replace(out)
    if report is not None:
        report.update({"folded_layers": n_layers, "zero_slope_units": n_zero})
    return out
