"""DARL: Deadness-Adaptive Rectified Linear Unit (research proposal, Sec. 3.1-3.5).

    DARL_j(x, t) = x               if x >= 0                       (Eq. 1)
                 = alpha_j(t) * x  if x <  0
    alpha_j(t)   = alpha_min + (alpha_max - alpha_min) * D_j(t)^p   (Eq. 1)
    D_j(t)       = rho * D_j(t-1) + (1 - rho) * r_j(t), D_j(0) = 0  (Eq. 2)

Deadness signal r_j(t), computed on the PRE-activation z over the index set
I_j (every sample, and every spatial position for conv tensors):

    "B"  DARL-B, batch-dead (primary, Eq. 3):  r_j = 1[ max_i z_ij <= 0 ]
    "S"  DARL-S, soft dormancy (Eq. 4):        r_j = 1[ s_j / (mean_k s_k + eps) <= tau ]
                                               s_j = mean_i max(0, z_ij), eps = 1e-8
    "F"  DARL-F, batch fraction (ablation only): r_j = mean_i 1[ z_ij <= 0 ]

With tau = 0, DARL-S reduces exactly to DARL-B (s_j = 0 iff max_i z_ij <= 0).

Causal controls (Sec. 3.5), selected with ``control``:

    "frozen"   (b) per-unit frozen DARL: the slopes are the fixed vector
               ``frozen_alpha`` (alpha_j(T) of the paired DARL run); D is
               neither computed nor updated.
    "shuffle"  (c) state-shuffled DARL: D evolves normally from each unit's own
               signal, but at every tracked training step the slopes are
               permuted within the layer by a fresh uniformly random
               permutation drawn from a dedicated generator (``shuffle_seed``).
               Outside tracked training steps (evaluation, measurement) one
               fixed permutation, drawn once from the same stream, is used.

The slope-matched control (a) is an ordinary LeakyReLU per layer and is built
by the experiment code, not here.

Implementation decisions, none of which change the equations:

* D2  The slope applied at step t uses D(t), the state AFTER this batch.
* D3  Unit j is index j along ``unit_dim`` (dim 1); conv tensors pool over
      batch and spatial positions.
* D4  D is updated only in training mode AND only on forward passes that the
      training loop marks with ``darl_tracking(model)``.
* D15 D is clamped to [0, 1] after each update and always stored in float32.

The state D is a buffer, never a parameter, and receives no gradient.
"""

from __future__ import annotations

import contextlib
import math
from typing import Any, Dict, Iterator, Sequence

import torch
from torch import nn

__all__ = [
    "DARL",
    "SIGNALS",
    "CONTROLS",
    "darl_slope",
    "deadness_signal",
    "inactive_fraction",
    "darl_tracking",
]

SIGNALS = ("B", "S", "F")
CONTROLS = (None, "frozen", "shuffle", "inverse", "noise", "random", "random_fixed")
_RNG_CONTROLS = ("shuffle", "noise", "random", "random_fixed")
_EPS = 1e-8


def inactive_fraction(z: torch.Tensor, unit_dim: int = 1) -> torch.Tensor:
    """Per-unit fraction of entries with z <= 0 (proposal eq. for r_j).

    Averages the indicator 1[z <= 0] over every dimension except ``unit_dim``.
    For a (B, n) tensor that is the mini-batch average of section 5.3; for a
    (B, C, H, W) tensor it also averages over spatial positions (decision D3).

    Returns a float32 tensor of shape (z.shape[unit_dim],).
    ``-0.0 <= 0`` is True, so negative zeros count as inactive. NaN compares
    False, so a NaN entry would count as active; ``DARL`` rejects non-finite
    input by default (``check_finite=True``).

    Raises ValueError if ``z`` is empty or ``unit_dim`` is not a valid
    non-batch dimension of ``z`` (validation only; the formula is unchanged).
    """
    _check_unit_dim(unit_dim, z.dim())
    if z.numel() == 0:
        raise ValueError(f"cannot compute inactivity of an empty tensor of shape {tuple(z.shape)}")
    reduce_dims = [d for d in range(z.dim()) if d != unit_dim]
    return (z <= 0).to(torch.float32).mean(dim=reduce_dims)


def deadness_signal(z: torch.Tensor, signal: str = "B", tau: float = 0.025,
                    unit_dim: int = 1) -> torch.Tensor:
    """Per-unit deadness signal r_j (float32, shape (num_units,)); Eqs. (3), (4).

    "B": 1 if z_ij <= 0 for every i in I_j.  "S": 1 if the normalised dormancy
    score of max(0, z) is <= tau.  "F": fraction of z_ij <= 0 (ablation).
    """
    _check_unit_dim(unit_dim, z.dim())
    if z.numel() == 0:
        raise ValueError(f"cannot compute deadness of an empty tensor of shape {tuple(z.shape)}")
    dims = [d for d in range(z.dim()) if d != unit_dim]
    if signal == "B":
        return (z.amax(dim=dims) <= 0).to(torch.float32)
    if signal == "S":
        s = torch.relu(z).to(torch.float32).mean(dim=dims)
        return ((s / (s.mean() + _EPS)) <= tau).to(torch.float32)
    if signal == "F":
        return inactive_fraction(z, unit_dim)
    raise ValueError(f"unknown signal {signal!r}; choose from {SIGNALS}")


def _check_unit_dim(unit_dim: int, ndim: int | None = None) -> None:
    """Validation: dim 0 is the batch dimension and can never index units."""
    if isinstance(unit_dim, bool) or not isinstance(unit_dim, int):
        raise ValueError(f"unit_dim must be an int, got {unit_dim!r}")
    if unit_dim < 1:
        raise ValueError(
            f"unit_dim must be >= 1 (dim 0 is the batch dimension; negative "
            f"indices are not accepted), got {unit_dim}"
        )
    if ndim is not None and unit_dim >= ndim:
        raise ValueError(
            f"unit_dim={unit_dim} is out of range for an input with {ndim} dims"
        )


def _check_finite_scalar(name: str, value) -> None:
    try:
        ok = math.isfinite(float(value))
    except (TypeError, ValueError):
        ok = False
    if not ok:
        raise ValueError(f"{name} must be a finite number, got {value!r}")


def darl_slope(
    D: torch.Tensor, alpha_min: float, alpha_max: float, p: float
) -> torch.Tensor:
    """Negative-side slope alpha = alpha_min + (alpha_max - alpha_min) * D**p."""
    return alpha_min + (alpha_max - alpha_min) * D.pow(p)


class DARL(nn.Module):
    """Deadness-Adaptive Rectified Linear Unit (stateful, per-unit slopes).

    Args:
        num_units: number of neurons (MLP) or channels (CNN) along ``unit_dim``.
        alpha_min, alpha_max: slope bounds, 0 < alpha_min <= alpha_max <= 1.
        p: exponent of the slope rule, p > 0.
        rho: EMA momentum, 0 <= rho < 1.
        unit_dim: tensor dimension that indexes units (1 for (B, n) and (B, C, H, W)).
            Must be >= 1, because dim 0 is the batch dimension.
        d_init: initial value of every D_j, finite and in [0, 1]. Default 0 (D1).
        signal: deadness signal, "B" (default, Eq. 3), "S" (Eq. 4) or "F" (ablation).
        tau: dormancy threshold for signal "S" (proposal primary 0.025).
        control: None, "frozen" (Sec. 3.5b) or "shuffle" (Sec. 3.5c).
        frozen_alpha: per-unit slopes for control="frozen", each in (0, 1].
        shuffle_seed: seed of the dedicated permutation stream for control="shuffle".
        check_finite: if True (default), raise FloatingPointError when the input
            contains NaN or Inf. Recommended for all debugging and pilot runs.
            Set False only for timed performance experiments: the check reads
            the whole tensor and, on CUDA, forces a GPU-to-CPU synchronisation
            on every forward pass. It never changes the computed values.
    """

    _EXTRA_STATE_VERSION = 1

    def __init__(
        self,
        num_units: int,
        alpha_min: float = 0.01,
        alpha_max: float = 0.3,
        p: float = 2.0,
        rho: float = 0.99,
        unit_dim: int = 1,
        d_init: float = 0.0,
        check_finite: bool = True,
        signal: str = "B",
        tau: float = 0.025,
        control: str | None = None,
        frozen_alpha: Any = None,
        shuffle_seed: int = 0,
        shuffle_every: int = 1,
        noise_std: float = 0.0,
    ) -> None:
        super().__init__()
        if isinstance(num_units, bool) or not isinstance(num_units, int) or num_units < 1:
            raise ValueError(f"num_units must be a positive int, got {num_units!r}")
        for name, value in (("alpha_min", alpha_min), ("alpha_max", alpha_max),
                            ("p", p), ("rho", rho), ("d_init", d_init)):
            _check_finite_scalar(name, value)
        _check_unit_dim(unit_dim)
        if not (0.0 < alpha_min <= alpha_max <= 1.0):
            raise ValueError(
                "require 0 < alpha_min <= alpha_max <= 1, got "
                f"alpha_min={alpha_min}, alpha_max={alpha_max}"
            )
        if not p > 0.0:
            raise ValueError(f"require p > 0, got p={p}")
        if not (0.0 <= rho < 1.0):
            raise ValueError(f"require 0 <= rho < 1, got rho={rho}")
        if not (0.0 <= d_init <= 1.0):
            raise ValueError(f"require 0 <= d_init <= 1, got d_init={d_init}")
        if signal not in SIGNALS:
            raise ValueError(f"signal must be one of {SIGNALS}, got {signal!r}")
        _check_finite_scalar("tau", tau)
        if tau < 0:
            raise ValueError(f"require tau >= 0, got tau={tau}")
        if control not in CONTROLS:
            raise ValueError(f"control must be one of {CONTROLS}, got {control!r}")
        if (control == "frozen") != (frozen_alpha is not None):
            raise ValueError("frozen_alpha must be given exactly when control='frozen'")

        self.num_units = num_units
        self.alpha_min = float(alpha_min)
        self.alpha_max = float(alpha_max)
        self.p = float(p)
        self.rho = float(rho)
        self.unit_dim = int(unit_dim)
        self.check_finite = bool(check_finite)

        # Training loop sets this through ``darl_tracking`` (decision D4).
        self.update_enabled = False
        # DARL-anneal (proposal Sec. 3.4, C5): units with D <= anneal_tau get their slope
        # scaled by (1 - anneal_level); level 1 makes them exact ReLUs. Off by default.
        self.anneal_level = 0.0
        self.anneal_tau = 0.01

        self.register_buffer(
            "D", torch.full((num_units,), float(d_init), dtype=torch.float32)
        )
        self.register_buffer("num_updates", torch.zeros((), dtype=torch.long))

        self.signal = signal
        self.tau = float(tau)
        self.control = control
        self.shuffle_seed = int(shuffle_seed)
        if not (isinstance(shuffle_every, int) and shuffle_every >= 1):
            raise ValueError(f"shuffle_every must be a positive int, got {shuffle_every!r}")
        _check_finite_scalar("noise_std", noise_std)
        if noise_std < 0 or (control == "noise") != (noise_std > 0):
            raise ValueError("noise_std must be > 0 exactly when control='noise'")
        self.shuffle_every = int(shuffle_every)
        self.noise_std = float(noise_std)
        if control == "frozen":
            fa = torch.as_tensor(frozen_alpha, dtype=torch.float32).reshape(-1).clone()
            if fa.numel() != num_units:
                raise ValueError(f"frozen_alpha needs {num_units} entries, got {fa.numel()}")
            if not torch.isfinite(fa).all() or (fa <= 0).any() or (fa > 1).any():
                raise ValueError("frozen_alpha entries must be finite and in (0, 1]")
            self.register_buffer("alpha_fixed", fa)
        if control in _RNG_CONTROLS:
            # Dedicated stream, separate from data and init streams (Sec. 3.5c).
            self._gen = torch.Generator(device="cpu").manual_seed(self.shuffle_seed)
        if control == "shuffle":
            self.register_buffer("eval_perm", torch.randperm(num_units, generator=self._gen))
            self.register_buffer("train_perm", torch.arange(num_units))
        if control == "random_fixed":  # heterogeneous slopes, no state, no time variation
            u = torch.rand(num_units, generator=self._gen)
            self.register_buffer("alpha_fixed", self.alpha_min + (self.alpha_max - self.alpha_min) * u)

    # ------------------------------------------------------------------ state
    @property
    def alpha(self) -> torch.Tensor:
        """Per-unit slopes implied by each unit's OWN state (float32, detached).

        For control="frozen" these are the fixed slopes. For control="shuffle"
        this is the unpermuted vector; ``applied_alpha`` gives what is applied.
        """
        if self.control in ("frozen", "random_fixed"):
            return self.alpha_fixed.detach().clone()
        if self.control == "inverse":
            return darl_slope(1.0 - self.D, self.alpha_min, self.alpha_max, self.p).detach()
        if self.control == "random":  # eval slope: mean of U(alpha_min, alpha_max)
            return torch.full_like(self.D, 0.5 * (self.alpha_min + self.alpha_max))
        return self._anneal(darl_slope(self.D, self.alpha_min, self.alpha_max, self.p)).detach()

    def _anneal(self, alpha: torch.Tensor) -> torch.Tensor:
        """DARL-anneal: drive the slope of healthy units (D <= anneal_tau) towards 0."""
        if self.anneal_level <= 0.0 or self.control not in (None, "noise"):
            return alpha
        healthy = self.D.to(alpha.device) <= self.anneal_tau
        return torch.where(healthy, alpha * (1.0 - float(self.anneal_level)), alpha)

    def applied_alpha(self, training_step: bool = False) -> torch.Tensor:
        """Slopes actually applied: permuted for control="shuffle"."""
        a = self.alpha
        if self.control == "shuffle":
            a = a[self.train_perm if training_step else self.eval_perm]
        return a

    @torch.no_grad()
    def reset_state(self, value: float | torch.Tensor = 0.0) -> None:
        """Set D to ``value`` (scalar or per-unit tensor) and the counter to 0."""
        value_t = torch.as_tensor(value, dtype=torch.float32, device=self.D.device)
        if value_t.numel() not in (1, self.num_units):
            raise ValueError("value must be a scalar or have num_units entries")
        self._validate_state_values(value_t)
        self.D.copy_(value_t.reshape(-1).expand_as(self.D))
        self.num_updates.zero_()

    @staticmethod
    def _validate_state_values(values: torch.Tensor) -> None:
        """Validation: D must be finite and inside [0, 1] (NaN fails both checks)."""
        if not torch.isfinite(values).all():
            raise ValueError("D values must be finite (no NaN or Inf)")
        if torch.any(values < 0) or torch.any(values > 1):
            raise ValueError("D values must lie in [0, 1]")

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        key = prefix + "D"
        if key in state_dict:
            self._validate_state_values(state_dict[key].detach().to(torch.float32))
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    @torch.no_grad()
    def _update_state(self, z: torch.Tensor) -> None:
        r = deadness_signal(z, self.signal, self.tau, self.unit_dim)  # Eqs. (3)/(4)
        self.D.mul_(self.rho).add_((1.0 - self.rho) * r)
        self.D.clamp_(0.0, 1.0)  # decision D15
        self.num_updates.add_(1)

    def _apply(self, fn, *args: Any, **kwargs: Any):  # keep D in float32
        module = super()._apply(fn, *args, **kwargs)
        if self.D.dtype != torch.float32:
            self.D = self.D.to(torch.float32)
        return module

    def _effective_alpha(self, tracked_step: bool) -> torch.Tensor:
        """Slopes applied in this forward (Sec. 3.5 controls applied here)."""
        if self.control in ("frozen", "random_fixed"):
            return self.alpha_fixed
        if self.control == "inverse":  # anti-placement: leak goes to HEALTHY units
            return darl_slope(1.0 - self.D, self.alpha_min, self.alpha_max, self.p)
        if self.control == "random":  # fresh iid slope per unit per step, no state used
            if not tracked_step:
                return torch.full_like(self.D, 0.5 * (self.alpha_min + self.alpha_max))
            u = torch.rand(self.num_units, generator=self._gen).to(self.D.device)
            return self.alpha_min + (self.alpha_max - self.alpha_min) * u
        alpha = darl_slope(self.D, self.alpha_min, self.alpha_max, self.p)
        if self.control == "noise":  # DARL slope + Gaussian jitter (training steps only)
            if tracked_step:
                eps = torch.randn(self.num_units, generator=self._gen).to(alpha.device)
                alpha = (alpha + self.noise_std * eps).clamp(self.alpha_min, self.alpha_max)
            return self._anneal(alpha)
        if self.control == "shuffle":
            if tracked_step:  # fresh uniform permutation every ``shuffle_every`` steps
                if (int(self.num_updates) - 1) % self.shuffle_every == 0:  # D already updated this step
                    self.train_perm.copy_(torch.randperm(self.num_units, generator=self._gen))
                perm = self.train_perm
            else:
                perm = self.eval_perm
            alpha = alpha[perm.to(alpha.device)]
            return alpha
        return self._anneal(alpha)

    # ---------------------------------------------------------------- forward
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if z.dim() < 2:
            raise ValueError("DARL expects a batched input with at least 2 dims")
        _check_unit_dim(self.unit_dim, z.dim())
        unit_dim = self.unit_dim
        if z.numel() == 0:
            raise ValueError(
                f"DARL received an empty batch of shape {tuple(z.shape)}; "
                "an empty batch has no inactivity fraction and would corrupt D"
            )
        if z.shape[unit_dim] != self.num_units:
            raise ValueError(
                f"input has {z.shape[unit_dim]} units along dim {unit_dim}, "
                f"module was built for {self.num_units}"
            )
        if self.check_finite and not torch.isfinite(z).all():
            raise FloatingPointError("DARL received non-finite preactivations")

        # Eq. (2): update the EMA with this mini-batch, tracked training only.
        tracked = self.training and self.update_enabled
        if tracked and self.control not in ("frozen", "random_fixed", "random"):
            self._update_state(z.detach())

        # Eq. (1): slope from the (just updated) state D(t); no gradient.
        with torch.no_grad():
            alpha = self._effective_alpha(tracked)
        shape = [1] * z.dim()
        shape[unit_dim] = self.num_units
        alpha = alpha.to(dtype=z.dtype).view(shape)

        # Eq. (1): x if x >= 0, alpha * x if x < 0.
        return torch.where(z >= 0, z, alpha * z)

    # ------------------------------------------------------------ checkpoint
    def _hparams(self) -> Dict[str, Any]:
        return {
            "num_units": self.num_units,
            "alpha_min": self.alpha_min,
            "alpha_max": self.alpha_max,
            "p": self.p,
            "rho": self.rho,
            "unit_dim": self.unit_dim,
            "signal": self.signal,
            "tau": self.tau,
            "control": self.control,
            "shuffle_seed": self.shuffle_seed,
            # new fields only when non-default, so older checkpoints still load
            **({"shuffle_every": self.shuffle_every} if self.shuffle_every != 1 else {}),
            **({"noise_std": self.noise_std} if self.noise_std else {}),
        }

    def get_extra_state(self) -> Dict[str, Any]:
        """Saved inside ``state_dict``: hyperparameters (+ shuffle RNG state)."""
        st = {"version": self._EXTRA_STATE_VERSION, "hparams": self._hparams()}
        if self.control in _RNG_CONTROLS:
            st["shuffle_rng"] = self._gen.get_state()
        return st

    def set_extra_state(self, state: Dict[str, Any]) -> None:
        if self.control in _RNG_CONTROLS and "shuffle_rng" in state:
            self._gen.set_state(state["shuffle_rng"])
        saved = state.get("hparams", {})
        current = self._hparams()
        if saved != current:
            raise ValueError(
                "DARL checkpoint hyperparameters do not match this module: "
                f"saved={saved}, current={current}"
            )

    def extra_repr(self) -> str:
        return (
            f"num_units={self.num_units}, alpha_min={self.alpha_min}, "
            f"alpha_max={self.alpha_max}, p={self.p}, rho={self.rho}, "
            f"unit_dim={self.unit_dim}, signal={self.signal!r}, tau={self.tau}, "
            f"control={self.control!r}"
        )


def _darl_modules(models: Sequence[nn.Module] | nn.Module) -> Iterator[DARL]:
    if isinstance(models, nn.Module):
        models = [models]
    for model in models:
        for module in model.modules():
            if isinstance(module, DARL):
                yield module


@contextlib.contextmanager
def darl_tracking(models: Sequence[nn.Module] | nn.Module, enabled: bool = True):
    """Mark the enclosed forward passes as training steps that update D (D4).

    Usage in a training loop::

        model.train()
        with darl_tracking(model):
            loss = criterion(model(x), y)
        loss.backward()

    State is still never updated in eval mode, even inside this context.
    """
    modules = list(_darl_modules(models))
    previous = [m.update_enabled for m in modules]
    try:
        for m in modules:
            m.update_enabled = enabled
        yield
    finally:
        for m, prev in zip(modules, previous):
            m.update_enabled = prev
