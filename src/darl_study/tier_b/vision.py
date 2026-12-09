"""Tier B: dead units in a deep plain CNN on CIFAR-10, with and without BatchNorm.

Network (13 conv layers + linear head), 3x3 convs, padding 1:
    [32] x 4  -> maxpool -> [64] x 4 -> maxpool -> [128] x 5 -> global avg pool -> linear(10)
task "plain": conv -> act        (no normalisation; dying units expected)
task "bn":    conv -> BN -> act  (the proposal's stated boundary: DARL not expected to help)

Training: SGD (momentum 0.9, nesterov, weight decay 5e-4), gradient-norm clip 5,
lr 0.02 (0.05 diverged for several leaky arms in the plain net) with 1-epoch
linear warm-up then cosine to 0, 20 epochs, batch 128, random crop (pad 4, one offset per batch) +
horizontal flip, on the MPS/CUDA device if available. Same seed -> same init
and same batch order / augmentation for every arm.

Unit = channel. Metrics on 2,000 fixed test images in eval mode: a channel is
dead if its pre-activation (after BN when present) is <= 0 at every position of
every probe image; dormant if its normalised mean ReLU score is <= 0.025.
Test accuracy on the full 10,000-image test set.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from darl_study import arms
from darl_study.activations import DARL, darl_tracking
from darl_study.datasets import load

PLAN = [32] * 4 + ["M"] + [64] * 4 + ["M"] + [128] * 5
CFG = dict(epochs=20, batch=128, lr=0.02, clip=5.0, momentum=0.9, wd=5e-4, warmup_epochs=1, n_probe=2000,
           redo_every_epochs=3, redo_tau=0.025)
MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class RReLU(nn.Module):
    """nn.RReLU semantics (slope ~ U(lower, upper) per element in training, mean slope
    in eval) written with basic ops, because aten::rrelu_with_noise has no MPS kernel."""

    def __init__(self, lower: float = 1 / 8, upper: float = 1 / 3):
        super().__init__()
        self.lower, self.upper = lower, upper

    def forward(self, x):
        if self.training:
            a = torch.empty_like(x).uniform_(self.lower, self.upper)
        else:
            a = (self.lower + self.upper) / 2
        return torch.where(x >= 0, x, a * x)


class PlainCNN(nn.Module):
    def __init__(self, arm: str, bn: bool, seed: int):
        super().__init__()
        act_seeds = np.random.SeedSequence(seed).generate_state(len(PLAN))
        self.convs, self.norms, self.acts, self.pool_after = nn.ModuleList(), nn.ModuleList(), nn.ModuleList(), []
        c_in = 3
        for i, c in enumerate(PLAN):
            if c == "M":
                self.pool_after.append(len(self.convs) - 1)
                continue
            self.convs.append(nn.Conv2d(c_in, c, 3, padding=1, bias=not bn))
            self.norms.append(nn.BatchNorm2d(c) if bn else nn.Identity())
            act = arms.make(arm, c, int(act_seeds[i]))
            self.acts.append(RReLU(act.lower, act.upper) if isinstance(act, nn.RReLU) else act)
            c_in = c
        self.head = nn.Linear(c_in, 10)

    def forward_full(self, x):
        pre = []
        for i, (conv, norm, act) in enumerate(zip(self.convs, self.norms, self.acts)):
            z = norm(conv(x))
            pre.append(z)
            x = act(z)
            if i in self.pool_after:
                x = F.max_pool2d(x, 2)
        return self.head(x.mean((2, 3))), pre

    def forward(self, x):
        return self.forward_full(x)[0]


def _init(model: PlainCNN, seed: int) -> None:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for m in list(model.convs) + [model.head]:
            fan_in = m.weight[0].numel()
            m.weight.copy_(torch.randn(m.weight.shape, generator=g) * math.sqrt(2.0 / fan_in))
            if m.bias is not None:
                m.bias.zero_()


@torch.no_grad()
def redo_conv_(model: PlainCNN, opt, x, tau: float, gen: torch.Generator) -> int:
    """ReDo for the CNN: dormant channels get fresh He incoming filters (and BN
    reset to identity), zero outgoing weights, and their optimiser state cleared."""
    was = model.training
    model.eval()
    _, pre = model.forward_full(x)
    model.train(was)
    n_reset = 0
    for l, z in enumerate(pre):
        h = model.acts[l](z)
        s = h.abs().mean((0, 2, 3))
        mask = (s / (s.mean() + 1e-8)) <= tau
        k = int(mask.sum())
        if not k:
            continue
        n_reset += k
        conv = model.convs[l]
        fan_in = conv.weight[0].numel()
        w = torch.randn((k,) + tuple(conv.weight.shape[1:]), generator=gen) * math.sqrt(2.0 / fan_in)
        conv.weight[mask] = w.to(conv.weight.device)
        touched = [(conv.weight, (mask,))]
        if conv.bias is not None:
            conv.bias[mask] = 0.0
            touched.append((conv.bias, (mask,)))
        nrm = model.norms[l]
        if isinstance(nrm, nn.BatchNorm2d):
            nrm.weight[mask], nrm.bias[mask] = 1.0, 0.0
            nrm.running_mean[mask], nrm.running_var[mask] = 0.0, 1.0
            touched += [(nrm.weight, (mask,)), (nrm.bias, (mask,))]
        nxt = model.convs[l + 1] if l + 1 < len(model.convs) else model.head
        nxt.weight[:, mask] = 0.0
        touched.append((nxt.weight, (slice(None), mask)))
        for prm, idx in touched:
            st = opt.state.get(prm)
            if st and "momentum_buffer" in st and st["momentum_buffer"] is not None:
                st["momentum_buffer"][idx] = 0.0
    return n_reset


@torch.no_grad()
def _measure(model, x_test, y_test, probe, dev) -> Dict[str, Any]:
    model.eval()
    correct = 0
    for i in range(0, len(x_test), 1000):
        correct += int((model(x_test[i:i + 1000]).argmax(1) == y_test[i:i + 1000]).sum())
    dead, dorm, per_layer = [], [], []
    alive_max = None
    for i in range(0, len(probe), 500):
        _, pre = model.forward_full(probe[i:i + 500])
        mx = [z.amax((0, 2, 3)) for z in pre]
        sc = [F.relu(z).sum((0, 2, 3)) for z in pre]
        if alive_max is None:
            alive_max, score = mx, sc
        else:
            alive_max = [torch.maximum(a, b) for a, b in zip(alive_max, mx)]
            score = [a + b for a, b in zip(score, sc)]
    for mx, s in zip(alive_max, score):
        d = mx <= 0
        dead.append(d)
        dorm.append((s / (s.mean() + 1e-8)) <= 0.025)
        per_layer.append(float(d.float().mean()))
    model.train()
    d, m = torch.cat(dead), torch.cat(dorm)
    return {"test_acc": correct / len(x_test), "dead_frac": float(d.float().mean()),
            "dormant_frac": float(m.float().mean()), "dead_per_layer": per_layer}


def train_run(spec: Dict[str, Any]) -> Dict[str, Any]:
    task, arm, seed = spec["task"], spec["arm"], spec["seed"]
    cfg = {**CFG, **spec.get("override", {})}
    dev = device()
    t0 = time.perf_counter()
    ss = np.random.SeedSequence(seed).spawn(4)
    s_init, s_order, s_act, s_redo = (int(k.generate_state(1)[0]) for k in ss)
    data = load("cifar10")

    def prep(x):
        return ((x.permute(0, 3, 1, 2).float() / 255.0 - MEAN) / STD).to(dev)

    xtr, ytr = prep(data["train"][0]), data["train"][1].to(dev)
    xte, yte = prep(data["test"][0]), data["test"][1].to(dev)
    probe = xte[torch.from_numpy(np.random.RandomState(0).permutation(len(xte))[: cfg["n_probe"]]).to(dev)]

    redo_x = xtr[torch.from_numpy(np.random.RandomState(1).permutation(len(xtr))[:500]).to(dev)]
    model = PlainCNN(arm, task == "bn", s_act)
    for m in model.acts:  # the NaN check forces a GPU sync per forward; it never changes values
        if isinstance(m, DARL):
            m.check_finite = False
    _init(model, s_init)
    model.to(dev)
    torch.manual_seed(s_act)
    decay = [p for n_, p in model.named_parameters() if p.ndim > 1]
    other = [p for n_, p in model.named_parameters() if p.ndim <= 1]
    opt = torch.optim.SGD([{"params": decay, "weight_decay": cfg["wd"]}, {"params": other, "weight_decay": 0.0}],
                          lr=cfg["lr"], momentum=cfg["momentum"], nesterov=True)
    n, bs = len(xtr), cfg["batch"]
    steps_per_epoch = math.ceil(n / bs)
    total, warm = cfg["epochs"] * steps_per_epoch, cfg["warmup_epochs"] * steps_per_epoch
    order = torch.Generator().manual_seed(s_order)
    redo_gen = torch.Generator().manual_seed(s_redo)
    use_redo = arms.uses_redo(arm)
    step, n_redo, status, curve = 0, 0, "completed", []
    try:
        curve.append({"epoch": 0, **_measure(model, xte, yte, probe, dev)})
        for ep in range(1, cfg["epochs"] + 1):
            perm = torch.randperm(n, generator=order)
            flips = torch.rand(n, generator=order) < 0.5
            shifts = torch.randint(-4, 5, (n, 2), generator=order)
            model.train()
            for i in range(0, n, bs):
                idx = perm[i:i + bs]
                xb = xtr[idx.to(dev)]
                fb = flips[idx].to(dev)
                xb = torch.where(fb.view(-1, 1, 1, 1), xb.flip(3), xb)
                xb = F.pad(xb, (4, 4, 4, 4))
                sh = shifts[idx]  # one random crop offset per batch (cheap on MPS), same for every arm
                dx, dy = int(sh[0, 0]) + 4, int(sh[0, 1]) + 4
                xb = xb[:, :, dy:dy + 32, dx:dx + 32]
                lr = cfg["lr"] * (step + 1) / warm if step < warm else \
                    0.5 * cfg["lr"] * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
                for g_ in opt.param_groups:
                    g_["lr"] = lr
                opt.zero_grad(set_to_none=True)
                with darl_tracking(model):
                    loss = F.cross_entropy(model(xb), ytr[idx.to(dev)])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"])
                opt.step()
                step += 1
            if not math.isfinite(float(loss.detach())):
                raise FloatingPointError("non-finite loss")
            if use_redo and ep % cfg["redo_every_epochs"] == 0 and ep < cfg["epochs"]:
                # ReDo scores units on TRAINING images (fixed 500-image subset); the earlier version
                # used test images here, a transductive leak fixed on 2026-12-03 (runs re-done)
                n_redo += redo_conv_(model, opt, redo_x, cfg["redo_tau"], redo_gen)
            if ep % 5 == 0 or ep == cfg["epochs"]:
                curve.append({"epoch": ep, "train_loss": float(loss.detach()), **_measure(model, xte, yte, probe, dev)})
    except FloatingPointError:
        status = "nonfinite"
    res = {"spec": spec, "status": status, "steps": step, "wall_seconds": time.perf_counter() - t0,
           "device": str(dev), "curve": curve, "redo_resets": n_redo if use_redo else None}
    if status == "completed":
        fin = curve[-1]
        res["summary"] = {"test_acc": fin["test_acc"], "dead_frac": fin["dead_frac"],
                          "dormant_frac": fin["dormant_frac"],
                          "max_dead_frac": float(max(c["dead_frac"] for c in curve))}
    darl = [m for m in model.acts if isinstance(m, DARL)]
    if darl:
        res["alpha_mean_final"] = float(torch.cat([m.applied_alpha().cpu() for m in darl]).mean())
    return res
