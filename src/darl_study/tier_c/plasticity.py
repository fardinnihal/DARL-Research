"""Tier C: loss of plasticity in continual learning (MLP, no normalisation).

Two task sequences, both on MNIST (images scaled to [0, 1], flattened):

  permuted   Permuted MNIST (Goodfellow et al. 2013; Dohare et al. 2024). Task t
             applies a fresh random pixel permutation to a fixed 10,000-image
             training subset; one pass, batch 16. Score of task t: accuracy on
             2,000 test images under the same permutation, after training on t.
  randlabel  (and randlabel_hard: 4,000 images, 10 epochs, 50 tasks, no ceiling)
             Random-label memorisation (Kumar et al. 2021; Lyle et al. 2023). Task
             t gives a fixed 1,200-image subset fresh uniformly random labels;
             20 epochs, batch 32. Score of task t: final TRAIN accuracy
             (ability to fit new targets = plasticity).

The network is never reset between tasks. Optimiser: Adam (lr 1e-3 permuted,
1e-3 randlabel). A unit is dead at the end of a task if its pre-activation is
<= 0 on all 2,000 probe images of the current task. ReDo resets dormant units
(tau 0.025) every ``redo_every`` steps, as in Tier A.

Seeds: run seed s -> SeedSequence(s).spawn(4) = [init, order, act, task]. The
"task" stream (permutations, labels) depends only on the seed, never the arm,
so every arm sees the identical task sequence for a given seed (paired design).
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from darl_study import arms
from darl_study.activations import DARL, darl_tracking
from darl_study.cbp import CBP
from darl_study.datasets import load
from darl_study.tier_a.core import MLP, redo_

TASKS = {
    "permuted": dict(n_tasks=100, n_train=10000, n_probe=2000, epochs=1, batch=16, lr=1e-3, redo_every=625),
    "randlabel": dict(n_tasks=30, n_train=1200, n_probe=1200, epochs=20, batch=32, lr=1e-3, redo_every=375),
    "randlabel_hard": dict(n_tasks=50, n_train=4000, n_probe=4000, epochs=10, batch=32, lr=1e-3, redo_every=625),
    # second domain: CIFAR-10 images (flattened, 3072-d), same MLP
    "cifar_randlabel": dict(data="cifar10", n_tasks=30, n_train=4000, n_probe=4000, epochs=10, batch=32, lr=1e-3,
                            redo_every=625),
    "cifar_labelperm": dict(data="cifar10", kind="labelperm", n_tasks=30, n_train=10000, n_probe=2000, epochs=5,
                            batch=32, lr=1e-3, redo_every=1560),
}
# Baseline extension (proposal/PREREG_BASELINES.md); set from held-out seeds 100-102 by
# scripts/baseline_tune_report.py, never from evaluation seeds. None = not tuned yet (runs refuse).
SNP_TUNED = None      # (shrink lambda, perturb sigma), applied at every task boundary
L2INIT_TUNED = None   # coefficient of ||theta - theta_0||^2 added to the loss
REDO_TUNED = None     # (tau, redo_every)
CBP_TUNED_RATE = 3e-3  # best mean last_acc on held-out seeds 100-102 over {1e-4,1e-3,3e-3,1e-2} (scripts/cbp_tune.sh)
WIDTH, DEPTH = 256, 4  # 4 hidden layers of 256 units
REPO = Path(__file__).resolve().parents[3]


class NormMLP(MLP):
    """MLP with LayerNorm between each hidden affine map and its rectifier (H5).
    ``pre`` returned by forward_full is the normalised input of the rectifier."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.norms = nn.ModuleList(nn.LayerNorm(l.out_features) for l in self.linears[:-1])

    def forward_full(self, x):
        h, pre, post = x, [], []
        for lin, nrm, act in zip(self.linears[:-1], self.norms, self.acts):
            z = nrm(lin(h))
            h = act(z)
            pre.append(z)
            post.append(h)
        return self.linears[-1](h), pre, post

    def forward(self, x):
        h = x
        for lin, nrm, act in zip(self.linears[:-1], self.norms, self.acts):
            h = act(nrm(lin(h)))
        return self.linears[-1](h)


def _control_acts(cfg: Dict[str, Any], task: str, seed: int) -> List[nn.Module]:
    """Paired causal controls (proposal Sec. 3.5) built from the source DARL run with the SAME seed:
    slope_matched = LeakyReLU with the source's per-layer mean slope over units and steps;
    frozen = each unit's final source slope, fixed from step 0."""
    src = REPO / "results" / cfg["source_name"] / task / cfg["source_arm"] / f"seed_{seed:04d}.json"
    r = json.loads(src.read_text())
    assert r["status"] == "completed", src
    if cfg["control"] == "slope_matched":
        return [nn.LeakyReLU(float(a)) for a in r["darl"]["alpha_time_mean_layers"]]
    if cfg["control"] == "frozen":
        base = arms.DARL_TUNED if cfg["source_arm"].endswith("tuned") else arms.DARL_DEFAULT
        return [DARL(WIDTH, **base, control="frozen", frozen_alpha=a) for a in r["darl"]["alpha_final"]]
    raise ValueError(cfg["control"])


def _seeds(s: int) -> Dict[str, int]:
    kids = np.random.SeedSequence(s).spawn(4)
    return {n: int(k.generate_state(1, dtype=np.uint64)[0] >> np.uint64(1))
            for n, k in zip(("init", "order", "act", "task"), kids)}


def build(arm: str, seed: int, d_in: int = 784, acts=None, norm: str = "none", width: int = WIDTH) -> MLP:
    sd = _seeds(seed)
    act_seeds = np.random.SeedSequence(sd["act"]).generate_state(DEPTH)
    if acts is None:
        acts = [arms.make(arm, width, int(act_seeds[l])) for l in range(DEPTH)]
    model = (NormMLP if norm == "layer" else MLP)(d_in, 10, DEPTH + 1, width, acts)
    if arm == "CReLU":  # each CReLU layer emits 2*width features: widen the next affine map's input
        model.linears = nn.ModuleList([model.linears[0]] + [nn.Linear(2 * width, l.out_features)
                                                             for l in model.linears[1:]])
    g = torch.Generator().manual_seed(sd["init"])
    with torch.no_grad():
        for lin in model.linears:  # He normal, zero bias (same for every arm)
            lin.weight.copy_(torch.randn(lin.weight.shape, generator=g) * math.sqrt(2.0 / lin.in_features))
            lin.bias.zero_()
    return model


@torch.no_grad()
def _probe(model: MLP, x, y) -> Dict[str, Any]:
    model.eval()
    out, pre, _ = model.forward_full(x)
    model.train()
    dead = torch.stack([(z <= 0).all(0) for z in pre])
    s = torch.stack([F.relu(z).mean(0) for z in pre])
    dormant = (s / (s.mean(1, keepdim=True) + 1e-8)) <= 0.025
    return {"acc": float((out.argmax(1) == y).float().mean()), "dead_frac": float(dead.float().mean()),
            "dormant_frac": float(dormant.float().mean()), "_dead": dead}


@torch.no_grad()
def _diag(model: MLP, x, grad_norms: List[float]) -> Dict[str, Any]:
    """WP2 diagnostics (proposal/PREREG_WP1_WP2.md); read-only, no effect on training."""
    model.eval()
    _, pre, post = model.forward_full(x)
    model.train()
    sr = []
    for h in post:
        sv = torch.linalg.svdvals(h.double())
        c = torch.cumsum(sv, 0) / (sv.sum() + 1e-12)
        sr.append(int((c < 0.99).sum()) + 1)  # srank, delta 0.01 (Kumar et al. 2021)
    neg = torch.stack([(z <= 0).float().mean(0) for z in pre])  # (L, W) fraction negative per unit
    lin = ((neg >= 0.99) & (neg < 1.0)).float().mean()
    wn = torch.sqrt(sum((l.weight.double() ** 2).sum() for l in model.linears))
    zc = torch.cat([z.flatten() for z in pre])
    return {"srank": float(np.mean(sr)), "srank_last": sr[-1], "wnorm": float(wn), "lin_frac": float(lin),
            "neg_frac": float(neg.mean()), "pre_mean": float(zc.mean()), "pre_std": float(zc.std()),
            "grad_norm": float(np.mean(grad_norms[-100:])) if grad_norms else None}


def _untuned(arm):
    raise ValueError(f"{arm}: hyperparameters not tuned yet; pass them in the override (held-out seeds only)")


def train_run(spec: Dict[str, Any]) -> Dict[str, Any]:
    torch.set_num_threads(1)
    task, arm, seed = spec["task"], spec["arm"], spec["seed"]
    cfg = {**TASKS[task], **spec.get("override", {})}
    t0 = time.perf_counter()
    sd = _seeds(seed)
    data = load(cfg.get("data", "mnist"))
    xtr = data["train"][0].flatten(1).float() / 255.0
    xte = data["test"][0].flatten(1).float() / 255.0
    if cfg.get("data") == "cifar10":  # per-channel-free global standardisation
        mu, sd_ = xtr.mean(), xtr.std()
        xtr, xte = (xtr - mu) / sd_, (xte - mu) / sd_
    kind = cfg.get("kind", "permuted" if task == "permuted" else "randlabel")
    task_rng = np.random.RandomState(sd["task"] % 2**32)
    sub = torch.from_numpy(task_rng.permutation(len(xtr))[: cfg["n_train"]])
    x_base, y_base = xtr[sub], data["train"][1][sub]
    probe_idx = torch.from_numpy(task_rng.permutation(len(xte))[: cfg["n_probe"]])
    xp_base, yp_base = xte[probe_idx], data["test"][1][probe_idx]

    acts = _control_acts(cfg, task, seed) if "control" in cfg else None
    width = int(cfg.get("width", WIDTH))
    if acts is not None and width != WIDTH:
        raise ValueError("paired controls are only defined at the default width")
    model = build(arm, seed, xtr.shape[1], acts=acts, norm=cfg.get("norm", "none"), width=width)
    redo_tau, redo_every = 0.025, cfg["redo_every"]
    if arm.startswith("ReLU-ReDo-tuned") or arm == "DARL-B-tuned+ReDo":
        redo_tau, redo_every = cfg.get("redo_tuned", REDO_TUNED) or _untuned(arm)
    snp = cfg.get("snp", SNP_TUNED) if arm.startswith("ReLU-SnP") else None
    l2 = cfg.get("l2init", L2INIT_TUNED) if arm.startswith("ReLU-L2Init") else None
    if arm == "DARL-L2Init":  # step 2 variant V-b: strength must be given (held-out selection)
        l2 = cfg.get("l2init")
    if arm.startswith("ReLU-SnP") and snp is None or (arm.startswith("ReLU-L2Init") or arm == "DARL-L2Init") and l2 is None:
        _untuned(arm)
    theta0 = [q.detach().clone() for q in model.parameters()] if l2 is not None else None
    snp_gen = torch.Generator().manual_seed(sd["act"] + 3)
    torch.manual_seed(sd["act"])  # RReLU draws from the global stream
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    order = torch.Generator().manual_seed(sd["order"])
    redo_gen = torch.Generator().manual_seed(sd["act"] + 1)
    use_redo = arms.uses_redo(arm) if "control" not in cfg else False
    cbp = None
    if arm.startswith("ReLU-CBP"):  # rate: paper default 1e-4; "-tuned": chosen on held-out seeds 100-102
        rate = cfg.get("cbp_rate", CBP_TUNED_RATE if arm == "ReLU-CBP-tuned" else 1e-4)
        cbp = CBP(model.linears, opt, rate=rate, seed=sd["act"] + 2)
    darl_mods = [m for m in model.acts if isinstance(m, DARL)]
    adaptive = [m for m in darl_mods if m.control != "frozen"]
    alpha_sum = torch.zeros(len(adaptive), dtype=torch.float64)
    n, bs, step, n_redo = cfg["n_train"], cfg["batch"], 0, 0
    per_task: List[Dict[str, Any]] = []
    prev_dead = None
    diag = bool(cfg.get("diag", False))
    grad_norms: List[float] = []
    revived = dead_checks = 0
    status = "completed"
    try:
        for t in range(cfg["n_tasks"]):
            if snp is not None and t > 0:  # Shrink & Perturb (Ash & Adams 2020) at the task boundary
                with torch.no_grad():
                    for lin in model.linears:
                        noise = torch.randn(lin.weight.shape, generator=snp_gen) * math.sqrt(2.0 / lin.in_features)
                        lin.weight.mul_(snp[0]).add_(snp[1] * noise)
                        lin.bias.mul_(snp[0])
            if kind == "labelperm":  # real images, class->label mapping reshuffled each task
                cmap = torch.from_numpy(task_rng.permutation(10)).long()
                x, y = x_base, cmap[y_base]
                xp, yp = xp_base, cmap[yp_base]
            elif kind == "permuted":
                perm = torch.from_numpy(task_rng.permutation(784))
                x, y = x_base[:, perm], y_base
                xp, yp = xp_base[:, perm], yp_base
            else:
                y = torch.from_numpy(task_rng.randint(0, 10, size=n)).long()
                x, xp, yp = x_base, x_base[: cfg["n_probe"]], y[: cfg["n_probe"]]
            losses = []
            for _ in range(cfg["epochs"]):
                order_perm = torch.randperm(n, generator=order)
                for i in range(0, n, bs):
                    idx = order_perm[i:i + bs]
                    opt.zero_grad(set_to_none=True)
                    with darl_tracking(model):
                        if cbp is None:
                            loss = F.cross_entropy(model(x[idx]), y[idx])
                        else:
                            out_, _, post_ = model.forward_full(x[idx])
                            loss = F.cross_entropy(out_, y[idx])
                    if theta0 is not None:  # L2-init (Kumar et al. 2023): pull towards the initial weights
                        loss = loss + l2 * sum(((q - q0) ** 2).sum() for q, q0 in zip(model.parameters(), theta0))
                    if not torch.isfinite(loss):
                        raise FloatingPointError("non-finite loss")
                    loss.backward()
                    if diag:
                        grad_norms.append(float(torch.sqrt(sum((q.grad.double() ** 2).sum()
                                                               for q in model.parameters() if q.grad is not None))))
                    opt.step()
                    if cbp is not None:
                        cbp.step([h.detach() for h in post_])
                    losses.append(float(loss.detach()))
                    step += 1
                    if adaptive:
                        alpha_sum += torch.stack([m.applied_alpha(True).double().mean() for m in adaptive])
                    if use_redo and step % redo_every == 0:
                        n_redo += redo_(model, opt, x[:2000], redo_tau, redo_gen)
            pr = _probe(model, xp, yp)
            d = pr.pop("_dead")
            if prev_dead is not None:
                dead_checks += int(prev_dead.sum())
                revived += int((prev_dead & ~d).sum())
            prev_dead = d
            pr["train_loss_last"] = float(np.mean(losses[-100:]))
            pr["task"] = t
            if diag:
                pr.update(_diag(model, xp, grad_norms))
                grad_norms.clear()
            per_task.append(pr)
    except FloatingPointError:
        status = "nonfinite"
    res = {"spec": spec, "status": status, "steps": step, "wall_seconds": time.perf_counter() - t0,
           "per_task": per_task, "redo_resets": n_redo if use_redo else None,
           "cbp_replaced": cbp.n_replaced if cbp is not None else None,
           "revival_rate": revived / dead_checks if dead_checks else None}
    if status == "completed":
        acc = [p["acc"] for p in per_task]
        k = max(1, len(acc) // 10)
        res["summary"] = {"first_acc": float(np.mean(acc[:k])), "last_acc": float(np.mean(acc[-k:])),
                          "mean_acc": float(np.mean(acc)), "final_dead_frac": per_task[-1]["dead_frac"],
                          "final_dormant_frac": per_task[-1]["dormant_frac"],
                          "plasticity_drop": float(np.mean(acc[:k]) - np.mean(acc[-k:]))}
    darl = [m for m in model.acts if isinstance(m, DARL)]
    if darl:
        res["alpha_mean_final"] = float(torch.cat([m.applied_alpha() for m in darl]).mean())
        res["darl"] = {"alpha_final": [m.applied_alpha().double().tolist() for m in darl]}
        if adaptive and step:
            res["darl"]["alpha_time_mean_layers"] = (alpha_sum / step).tolist()
    return res
