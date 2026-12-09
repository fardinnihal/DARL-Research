"""Tier A (proposal Table 2): controlled collapse in deep narrow MLPs.

One run = (setting, arm, seed). Everything a run needs is in a JSON-able
``spec`` dict, and ``train_run(spec)`` returns a JSON-able result.

Data (fixed for every arm and seed; seeds vary only init, batch order and
method-internal randomness)
    target "abs"    y = |x|,                       x ~ U[-sqrt3, sqrt3]      (Lu et al. Sec. 5)
    target "abs2d"  y = (|x1 + x2|, |x1 - x2|),    x ~ U[-sqrt3, sqrt3]^2    (2-D target)
    train 3,000 (seed 0), val 1,000 (seed 1, hyperparameter selection only),
    test 1,000 (seed 2, every reported metric: the "held-out set").

Training: MSE, Adam(lr 1e-3, betas (0.9, 0.999), eps 1e-8), batch 128,
reshuffled each epoch from the run's "order" stream, same budget for every arm.

Seeds: run seed s -> numpy SeedSequence(s).spawn(5) = [init, order, shuffle,
rrelu, redo]. The first two are identical to ``darl_study.a1.init.derive_seeds``,
so initial weights and batch order are bitwise identical across arms with the
same seed (the pairing required by Sec. 3.5).

Metrics (Table 3), all on the test set in eval mode with DARL state frozen:
    dead_frac        units with z <= 0 on every test input
    dormant_025/_10  units with normalised score of max(0, z) <= tau (Eq. 4)
    revival_rate     sum_t #(dead at t and not dead at t+1) / sum_t #(dead at t),
                     over consecutive evaluation points (k = eval_every epochs)
    collapsed        near-collapse: every output dim has std < collapse_std_frac * target std
    feature_srank    srank_0.01 of penultimate features (Kumar et al. 2021)
    feature_erank    entropy effective rank (Roy & Vetterli 2007)
    sparsity         fraction of exact zeros among hidden outputs
    test_mse, success (test_mse < success_mse)
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from darl_study.activations import DARL, darl_tracking
from darl_study.a1.init import initialize_, make_generator

__all__ = ["SQRT3", "TARGETS", "make_splits", "ACTIVATIONS", "SmoothLeaky", "MLP",
           "run_seeds", "build_model", "train_run", "spec_hash", "DEFAULT_TRAIN"]

SQRT3 = math.sqrt(3.0)
TARGETS = {"abs": 1, "abs2d": 2}

DEFAULT_TRAIN: Dict[str, Any] = {
    "epochs": 2000, "batch_size": 128, "lr": 1e-3, "betas": [0.9, 0.999], "eps": 1e-8,
    "eval_every": 50, "collapse_std_frac": 0.01, "success_mse": 1e-3,
    "redo_every": 1000, "redo_tau": 0.025,
}


# ------------------------------------------------------------------- data
def _make_set(target: str, n: int, seed: int) -> Tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.RandomState(seed)
    d = TARGETS[target]
    x = (-SQRT3 + 2 * SQRT3 * rng.random_sample((n, d))).astype(np.float32)
    if target == "abs":
        y = np.abs(x)
    else:
        y = np.stack([np.abs(x[:, 0] + x[:, 1]), np.abs(x[:, 0] - x[:, 1])], axis=1)
    return torch.from_numpy(x), torch.from_numpy(y.astype(np.float32))


def make_splits(target: str) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
    if target not in TARGETS:
        raise ValueError(f"unknown target {target!r}")
    return {"train": _make_set(target, 3000, 0), "val": _make_set(target, 1000, 1),
            "test": _make_set(target, 1000, 2)}


# ------------------------------------------------------------ activations
class SmoothLeaky(nn.Module):
    """Smooth leaky rectifier: alpha*x + (1-alpha)*softplus(beta*x)/beta.
    Slope -> alpha for x -> -inf and -> 1 for x -> +inf (alpha 0.01, beta 10)."""

    def __init__(self, alpha: float = 0.01, beta: float = 10.0):
        super().__init__()
        self.alpha, self.beta = float(alpha), float(beta)

    def forward(self, x):
        return self.alpha * x + (1 - self.alpha) * F.softplus(x, beta=self.beta)


ACTIVATIONS = ("relu", "leaky_relu", "prelu", "rrelu", "elu", "selu", "gelu", "silu", "mish",
               "smooth_leaky", "darl")


def _make_act(name: str, width: int, layer: int, kw: Dict[str, Any], shuffle_seed: int) -> nn.Module:
    kw = dict(kw)
    if name == "relu":
        return nn.ReLU()
    if name == "leaky_relu":
        if "negative_slopes" in kw:  # slope-matched control: one slope per layer
            return nn.LeakyReLU(float(kw["negative_slopes"][layer]))
        return nn.LeakyReLU(float(kw["negative_slope"]))
    if name == "prelu":
        return nn.PReLU(width, init=0.25)
    if name == "rrelu":
        return nn.RReLU(**kw)  # default lower 1/8, upper 1/3 (PyTorch); mean slope at eval
    if name in ("elu", "selu", "gelu", "silu", "mish"):
        return {"elu": nn.ELU, "selu": nn.SELU, "gelu": nn.GELU, "silu": nn.SiLU, "mish": nn.Mish}[name]()
    if name == "smooth_leaky":
        return SmoothLeaky(**kw)
    if name == "darl":
        if "frozen_alpha_layers" in kw:  # per-unit frozen control
            kw["frozen_alpha"] = kw.pop("frozen_alpha_layers")[layer]
            kw["control"] = "frozen"
        if kw.get("control") in ("shuffle", "noise", "random", "random_fixed"):
            kw["shuffle_seed"] = shuffle_seed
        return DARL(width, **kw)
    raise ValueError(f"unknown activation {name!r}; choose from {ACTIVATIONS}")


class MLP(nn.Module):
    """n_layers affine maps (Lu's convention), n_layers - 1 hidden layers of ``width``."""

    def __init__(self, d_in: int, d_out: int, n_layers: int, width: int, acts: List[nn.Module]):
        super().__init__()
        dims = [d_in] + [width] * (n_layers - 1) + [d_out]
        self.linears = nn.ModuleList(nn.Linear(dims[i], dims[i + 1]) for i in range(n_layers))
        self.acts = nn.ModuleList(acts)
        assert len(acts) == n_layers - 1

    def forward_full(self, x):
        h, pre, post = x, [], []
        for lin, act in zip(self.linears[:-1], self.acts):
            z = lin(h)
            h = act(z)
            pre.append(z)
            post.append(h)
        return self.linears[-1](h), pre, post

    def forward(self, x):
        h = x
        for lin, act in zip(self.linears[:-1], self.acts):
            h = act(lin(h))
        return self.linears[-1](h)


def run_seeds(run_seed: int) -> Dict[str, int]:
    names = ("init", "order", "shuffle", "rrelu", "redo")
    kids = np.random.SeedSequence(run_seed).spawn(len(names))
    return {n: int(k.generate_state(1, dtype=np.uint64)[0] >> np.uint64(1)) for n, k in zip(names, kids)}


def build_model(spec: Dict[str, Any]) -> Tuple[MLP, Dict[str, int]]:
    st, arm = spec["setting"], spec["arm"]
    seeds = run_seeds(spec["seed"])
    n_hidden = st["n_layers"] - 1
    layer_shuffle = [int(k.generate_state(1, dtype=np.uint64)[0] >> np.uint64(1))
                     for k in np.random.SeedSequence(seeds["shuffle"]).spawn(n_hidden)]
    acts = [_make_act(arm["activation"], st["width"], l, arm.get("act_kwargs", {}), layer_shuffle[l])
            for l in range(n_hidden)]
    d = TARGETS[st["target"]]
    model = MLP(d, d, st["n_layers"], st["width"], acts)
    init_seeds = initialize_(model, arm.get("init", "he"), spec["seed"])
    assert init_seeds["init"] == seeds["init"] and init_seeds["order"] == seeds["order"]
    return model, seeds


def spec_hash(spec: Dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]


# ----------------------------------------------------------------- metrics
def _ranks(feats: torch.Tensor) -> Tuple[int, float]:
    sv = torch.linalg.svdvals(feats.double())
    tot = float(sv.sum())
    if tot <= 0:
        return 0, 0.0
    srank = int((torch.cumsum(sv, 0) / tot < 0.99).sum()) + 1
    p = sv / tot
    p = p[p > 0]
    return srank, float(torch.exp(-(p * p.log()).sum()))


@torch.no_grad()
def measure(model: MLP, data, cfg: Dict[str, Any], epoch: int, full: bool) -> Dict[str, Any]:
    was = model.training
    model.eval()
    try:
        xt, yt = data["test"]
        out, pre, post = model.forward_full(xt)
        rec: Dict[str, Any] = {"epoch": epoch, "test_mse": float(F.mse_loss(out, yt))}
        if full:
            rec["val_mse"] = float(F.mse_loss(model(data["val"][0]), data["val"][1]))
            rec["train_mse"] = float(F.mse_loss(model(data["train"][0]), data["train"][1]))
        dead = torch.stack([(z <= 0).all(0) for z in pre])  # (L, W)
        s = torch.stack([F.relu(z).mean(0) for z in pre])
        score = s / (s.mean(1, keepdim=True) + 1e-8)
        rec["dead"] = dead.int().tolist()
        rec["dead_frac"] = float(dead.float().mean())
        # linear-regime units: one sign on every test input -> contribute no kink
        pos = torch.stack([(z > 0).all(0) for z in pre])
        rec["always_pos_frac"] = float(pos.float().mean())
        rec["kink_frac"] = float((~dead & ~pos).float().mean())
        rec["dormant_025"] = float((score <= 0.025).float().mean())
        rec["dormant_10"] = float((score <= 0.1).float().mean())
        rec["dead_layer"] = int(bool(dead.all(1).any()))
        rec["sparsity"] = float(torch.stack([(h == 0).float().mean() for h in post]).mean())
        zeros = torch.stack([(h == 0).float().mean(0) for h in post])  # (L, W) per-unit zero rate
        rec["live_sparsity"] = float(zeros[~dead].mean()) if (~dead).any() else None
        std_o, std_t = out.double().std(0, unbiased=False), yt.double().std(0, unbiased=False)
        rec["out_std_ratio"] = float((std_o / std_t).max())
        rec["collapsed"] = int(bool((std_o < cfg["collapse_std_frac"] * std_t).all()))
        rec["srank"], rec["erank"] = _ranks(post[-1])
        darl = [m for m in model.acts if isinstance(m, DARL)]
        if darl:
            rec["alpha_mean_layers"] = [float(m.alpha.mean()) for m in darl]
            if len(darl) == dead.shape[0]:
                a = torch.stack([m.applied_alpha(False) for m in darl])
                rec["dead_alpha_mean"] = float(a[dead].mean()) if dead.any() else None
                rec["alive_alpha_mean"] = float(a[~dead].mean()) if (~dead).any() else None
        if not all(math.isfinite(v) for v in (rec["test_mse"], rec["out_std_ratio"])):
            raise FloatingPointError("non-finite measurement")
        return rec
    finally:
        model.train(was)


# -------------------------------------------------------------------- ReDo
@torch.no_grad()
def redo_(model: MLP, opt: torch.optim.Adam, x: torch.Tensor, tau: float, gen: torch.Generator) -> int:
    """ReDo (Sokar et al. 2023): units whose normalised score of |h| is <= tau get
    fresh He incoming weights and zero bias, zero outgoing weights, and their
    Adam moments reset. Scores from one forward pass on the training inputs."""
    was = model.training
    model.eval()
    _, _, post = model.forward_full(x)
    model.train(was)
    n_reset = 0
    for l, h in enumerate(post):
        s = h.abs().mean(0)
        mask = (s / (s.mean() + 1e-8)) <= tau
        k = int(mask.sum())
        if k == 0:
            continue
        n_reset += k
        lin_in, lin_out = model.linears[l], model.linears[l + 1]
        fan_in = lin_in.in_features
        lin_in.weight[mask] = (torch.randn(k, fan_in, generator=gen, dtype=torch.float64)
                               * math.sqrt(2.0 / fan_in)).float()
        lin_in.bias[mask] = 0.0
        lin_out.weight[:, mask] = 0.0
        act = model.acts[l]
        if hasattr(act, "D"):  # DARL + ReDo: a re-initialised unit starts healthy again
            act.D[mask] = 0.0
        for prm, idx in ((lin_in.weight, (mask,)), (lin_in.bias, (mask,)),
                         (lin_out.weight, (slice(None), mask))):
            st = opt.state.get(prm)
            if st:
                st["exp_avg"][idx] = 0.0
                st["exp_avg_sq"][idx] = 0.0
    return n_reset


# ---------------------------------------------------------------- training
def _revival(dead_hist: List[List[List[int]]]) -> Tuple[Optional[float], int, int]:
    d = torch.tensor(dead_hist, dtype=torch.bool)  # (T, L, W)
    if d.shape[0] < 2:
        return None, 0, 0
    was, now_alive = d[:-1], ~d[1:]
    n_dead, n_rev = int(was.sum()), int((was & now_alive).sum())
    return (n_rev / n_dead if n_dead else None), n_rev, n_dead


def train_run(spec: Dict[str, Any]) -> Dict[str, Any]:
    torch.set_num_threads(1)
    cfg = {**DEFAULT_TRAIN, **spec.get("train", {})}
    st, arm = spec["setting"], spec["arm"]
    t0 = time.perf_counter()
    data = make_splits(st["target"])
    model, seeds = build_model(spec)
    torch.manual_seed(seeds["rrelu"])  # only RReLU draws from the global stream
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], betas=tuple(cfg["betas"]), eps=cfg["eps"])
    order = make_generator(seeds["order"])
    redo_gen = make_generator(seeds["redo"])
    use_redo = bool(arm.get("redo", False))
    darl = [m for m in model.acts if isinstance(m, DARL)]
    adaptive = [m for m in darl if m.control != "frozen"]
    x, y = data["train"]
    n, bs = x.shape[0], cfg["batch_size"]
    epochs, every = cfg["epochs"], cfg["eval_every"]
    # DARL-anneal (proposal C5/H4): after the main schedule, train anneal_epochs more while the
    # slope of healthy DARL units (D <= anneal_tau) ramps linearly to 0 over the first half.
    n_anneal = int(cfg.get("anneal_epochs", 0))
    main_epochs, epochs = epochs, epochs + n_anneal
    pre_anneal = None
    for m in darl:
        m.anneal_tau = float(cfg.get("anneal_tau", 0.01))

    alpha_sum = torch.zeros(len(adaptive), dtype=torch.float64)
    prev_alpha = torch.stack([m.alpha for m in adaptive]) if adaptive else None
    max_dalpha = 0.0
    step, n_redo = 0, 0
    status, failure = "completed", None
    history = []

    def record(epoch):
        history.append(measure(model, data, cfg, epoch, full=(epoch in (0, epochs))))

    try:
        record(0)
        for epoch in range(1, epochs + 1):
            if n_anneal and epoch > main_epochs:
                if pre_anneal is None:
                    pre_anneal = measure(model, data, cfg, main_epochs, full=True)
                level = min(1.0, (epoch - main_epochs) / max(1, n_anneal // 2))
                for m in darl:
                    m.anneal_level = level
            perm = torch.randperm(n, generator=order)
            for i in range(0, n, bs):
                idx = perm[i:i + bs]
                model.train()
                opt.zero_grad(set_to_none=True)
                with darl_tracking(model):
                    pred = model(x[idx])
                loss = F.mse_loss(pred, y[idx])
                if not torch.isfinite(loss):
                    raise FloatingPointError("non-finite loss")
                loss.backward()
                opt.step()
                step += 1
                if adaptive:
                    a = torch.stack([m.alpha for m in adaptive])
                    alpha_sum += a.double().mean(1)
                    max_dalpha = max(max_dalpha, float((a - prev_alpha).abs().max()))
                    prev_alpha = a
                if use_redo and step % cfg["redo_every"] == 0:
                    n_redo += redo_(model, opt, x, cfg["redo_tau"], redo_gen)
            if epoch % every == 0 or epoch == epochs:
                record(epoch)
                if not all(torch.isfinite(p).all() for p in model.parameters()):
                    raise FloatingPointError("non-finite parameter")
    except FloatingPointError as e:
        status, failure = "nonfinite", {"epoch": history[-1]["epoch"] if history else 0,
                                        "step": step, "message": str(e)}

    res: Dict[str, Any] = {
        "spec": spec, "spec_hash": spec_hash(spec), "status": status, "failure": failure,
        "steps": step, "wall_seconds": time.perf_counter() - t0,
        "init": {k: history[0][k] for k in ("dead_frac", "dead_layer", "collapsed", "test_mse")} if history else None,
        "n_params": sum(p.numel() for p in model.parameters()),
    }
    if status == "completed":
        fin = history[-1]
        rate, n_rev, n_dead = _revival([h["dead"] for h in history])
        res["final"] = {k: v for k, v in fin.items() if k != "dead"}
        res["final"].update({"success": int(fin["test_mse"] < cfg["success_mse"]),
                             "revival_rate": rate, "revived": n_rev, "dead_unit_checks": n_dead})
        res["final"]["dead_units"] = fin["dead"]
        if pre_anneal is not None:
            res["pre_anneal"] = {k: v for k, v in pre_anneal.items() if k != "dead"}
    res["curve"] = [{k: h[k] for k in ("epoch", "test_mse", "dead_frac", "dormant_025", "collapsed")}
                    for h in history]
    if use_redo:
        res["redo_resets"] = n_redo
    if darl:
        res["darl"] = {
            "alpha_final": [m.alpha.double().tolist() for m in darl],
            "D_final": [m.D.double().tolist() for m in darl],
        }
        if adaptive and step:
            p_, amax, amin, rho = adaptive[0].p, adaptive[0].alpha_max, adaptive[0].alpha_min, adaptive[0].rho
            res["darl"].update({
                "alpha_time_mean_layers": (alpha_sum / step).tolist(),
                "alpha_time_mean": float((alpha_sum / step).mean()),
                "max_step_dalpha": max_dalpha,
                "prop2_bound": p_ * (amax - amin) * (1 - rho),
            })
    return res
