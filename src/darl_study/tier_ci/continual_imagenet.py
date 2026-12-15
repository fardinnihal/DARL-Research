"""Continual ImageNet (Dohare et al., Nature 2024), scope extension (proposal/PREREG_SCOPE.md).

Data: ImageNet-1k downsampled to 32x32 (data/imagenet32/ci.npy, built by
scripts/build_imagenet32.py): 1000 classes x 700 images (first 700 training images of each class;
600 used for training, 100 for testing, as in Dohare et al.).
Task sequence: each task is a binary classification between two classes; the pairs come from a
seed-dependent permutation of the 1000 classes (a new permutation every 500 tasks), and which of
the two classes is label 0 is random. The network is never reset, except the 2-unit output head,
which is re-initialised at the start of every task (our choice: the label mapping of the previous
task should not carry over).

Network (Dohare et al.): conv 5x5 32 -> act -> maxpool 2; conv 3x3 64 -> act -> maxpool 2;
conv 3x3 128 -> act -> maxpool 2; FC 512 -> 128 -> act; FC 128 -> 128 -> act; FC 128 -> 2.
Training: ``epochs`` passes over the 1200 training images of the task, mini-batch 100, SGD with
momentum (default) or Adam. Metric: test accuracy on the task's 200 test images after training.

Methods applied by this loop: ReDo (dormant channels/units re-initialised every ``redo_every``
steps), CBP (generate-and-test, Dohare et al.), Shrink & Perturb at every task boundary, L2-init.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from darl_study import arms
from darl_study.activations import darl_tracking

DATA = Path(__file__).resolve().parents[3] / "data" / "imagenet32" / "ci.npy"
MVTEC = Path(__file__).resolve().parents[3] / "data" / "mvtec" / "mvtec64.npz"
TASKS = {"cimg": dict(n_tasks=500, epochs=100, batch=100, opt="sgd", lr=0.01, momentum=0.9, device="cpu",
                      redo_every=1000, redo_tau=0.1, cbp_rate=1e-4, cbp_maturity=100),
         # step 4, I1 (proposal/PREREG_STEP4.md): continual visual inspection on MVTec AD at 64x64
         "mvtec": dict(n_tasks=300, epochs=50, batch=32, opt="adam", lr=1e-3, momentum=0.9, device="cpu",
                       redo_every=1000, redo_tau=0.1, cbp_rate=1e-4, cbp_maturity=100)}
N_TRAIN, N_TEST = 600, 100
_MEAN = None


class Net(nn.Module):
    def __init__(self, arm: str, seed: int, spatial: int = 4):
        super().__init__()
        s = np.random.SeedSequence(seed).generate_state(5)
        self.spatial = spatial  # positions per channel after the last pool: 2x2 (32x32 input), 6x6 (64x64)
        self.convs = nn.ModuleList([nn.Conv2d(3, 32, 5), nn.Conv2d(32, 64, 3), nn.Conv2d(64, 128, 3)])
        self.fcs = nn.ModuleList([nn.Linear(128 * spatial, 128), nn.Linear(128, 128)])
        self.head = nn.Linear(128, 2)
        widths = [32, 64, 128, 128, 128]
        self.acts = nn.ModuleList([arms.make(arm, w, int(s[i])) for i, w in enumerate(widths)])

    def forward_full(self, x):
        post = []
        for conv, act in zip(self.convs, self.acts[:3]):
            h = act(conv(x))
            post.append(h)
            x = F.max_pool2d(h, 2)
        x = x.flatten(1)
        for fc, act in zip(self.fcs, self.acts[3:]):
            x = act(fc(x))
            post.append(x)
        return self.head(x), post

    def forward(self, x):
        return self.forward_full(x)[0]

    # hidden layer l: incoming module, outgoing module, and how outgoing columns map to units
    def layers(self):
        mods = list(self.convs) + list(self.fcs) + [self.head]
        return [(mods[l], mods[l + 1]) for l in range(5)]


def _out_cols(l: int, idx: torch.Tensor, sp: int = 4) -> torch.Tensor:
    """Columns of the outgoing weight that belong to hidden units ``idx`` of layer l
    (conv3 -> fc1 flattens 128 channels x sp positions)."""
    if l == 2:
        return (idx[:, None] * sp + torch.arange(sp, device=idx.device)[None]).flatten()
    return idx


def _he_(mod, idx, gen):
    fan_in = mod.weight[0].numel()
    w = torch.randn((len(idx),) + tuple(mod.weight.shape[1:]), generator=gen) * math.sqrt(2.0 / fan_in)
    mod.weight[idx] = w.to(mod.weight.device)
    mod.bias[idx] = 0.0


def _clear_opt(opt, prm, idx):
    st = opt.state.get(prm)
    if not st:
        return
    for k in ("momentum_buffer", "exp_avg", "exp_avg_sq"):
        if st.get(k) is not None:
            st[k][idx] = 0.0


@torch.no_grad()
def _reinit_units(net: Net, opt, l: int, idx: torch.Tensor, gen) -> None:
    inc, out = net.layers()[l]
    idx = idx.to(inc.weight.device)
    _he_(inc, idx, gen)
    cols = _out_cols(l, idx, net.spatial)
    out.weight[:, cols] = 0.0
    _clear_opt(opt, inc.weight, (idx,))
    _clear_opt(opt, inc.bias, (idx,))
    _clear_opt(opt, out.weight, (slice(None), cols))


def _unit_mean_abs(h: torch.Tensor) -> torch.Tensor:
    return h.abs().mean((0, 2, 3)) if h.dim() == 4 else h.abs().mean(0)


@torch.no_grad()
def redo_(net: Net, opt, x, tau: float, gen) -> int:
    was = net.training
    net.eval()
    _, post = net.forward_full(x)
    net.train(was)
    n = 0
    for l, h in enumerate(post):
        s = _unit_mean_abs(h)
        idx = torch.nonzero((s / (s.mean() + 1e-8)) <= tau).flatten().cpu()
        if len(idx):
            _reinit_units(net, opt, l, idx, gen)
            n += len(idx)
    return n


class CBP:
    """Continual backpropagation for this network (per channel for conv layers)."""

    def __init__(self, net: Net, opt, rate: float, maturity: int, eta: float = 0.99, seed: int = 0):
        self.net, self.opt, self.rate, self.maturity, self.eta = net, opt, rate, maturity, eta
        w = [32, 64, 128, 128, 128]
        self.util = [torch.zeros(n) for n in w]
        self.age = [torch.zeros(n, dtype=torch.long) for n in w]
        self.acc = [0.0] * 5
        self.gen = torch.Generator().manual_seed(seed)
        self.n_replaced = 0

    @torch.no_grad()
    def step(self, post: List[torch.Tensor]) -> None:
        for l, h in enumerate(post):
            _, out = self.net.layers()[l]
            ow = out.weight.abs()
            if l == 2:
                ow = ow.view(ow.shape[0], 128, self.net.spatial).sum(2)
            elif ow.dim() == 4:
                ow = ow.sum((2, 3))
            contrib = (_unit_mean_abs(h.detach()) * ow.sum(0)).cpu()
            self.util[l].mul_(self.eta).add_((1 - self.eta) * contrib)
            self.age[l] += 1
            mature = self.age[l] > self.maturity
            m = int(mature.sum())
            if not m:
                continue
            self.acc[l] += self.rate * m
            k = int(self.acc[l])
            if k < 1:
                continue
            self.acc[l] -= k
            u = torch.where(mature, self.util[l], torch.full_like(self.util[l], math.inf))
            idx = torch.topk(u, k, largest=False).indices
            _reinit_units(self.net, self.opt, l, idx, self.gen)
            self.util[l][idx] = 0.0
            self.age[l][idx] = 0
            self.n_replaced += k


@torch.no_grad()
def _dead(net: Net, x) -> Dict[str, float]:
    was = net.training
    net.eval()
    _, post = net.forward_full(x)
    net.train(was)
    dead, dorm, tot = 0, 0, 0
    for h in post:
        s = _unit_mean_abs(h)
        act = (h > 0).float()
        act = act.amax((0, 2, 3)) if act.dim() == 4 else act.amax(0)
        dead += int((act == 0).sum())
        dorm += int(((s / (s.mean() + 1e-8)) <= 0.025).sum())
        tot += s.numel()
    return {"dead_frac": dead / tot, "dormant_frac": dorm / tot}


def _erank(f: torch.Tensor) -> Dict[str, float]:
    """Effective rank of a (n, d) feature matrix: Roy & Vetterli (exp entropy of normalised singular
    values) and srank_0.01 (Kumar et al. 2021: fewest singular values holding 99% of their sum)."""
    s = torch.linalg.svdvals(f.detach().cpu().double())
    if float(s.sum()) <= 0:
        return {"erank": 0.0, "srank": 0}
    q = s / s.sum()
    ent = float(-(q[q > 0] * q[q > 0].log()).sum())
    return {"erank": float(math.exp(ent)), "srank": int((torch.cumsum(q, 0) < 0.99).sum()) + 1}


def _diag(net: Net, x, y) -> Dict[str, Any]:
    """Step-1 diagnostics (proposal/PREREG_DIAG.md). Eval mode, no state change, no RNG use."""
    was = net.training
    net.eval()
    mods = list(net.convs) + list(net.fcs)
    out, post = net.forward_full(x)
    loss = F.cross_entropy(out, y)
    grads = torch.autograd.grad(loss, [m.weight for m in mods])
    layers = []
    for l, (m, h, g) in enumerate(zip(mods, post, grads)):
        hf = h.mean((2, 3)) if h.dim() == 4 else h  # conv: per-channel spatial mean
        d = {"w_norm": float(m.weight.detach().norm()), "w_rms": float(m.weight.detach().pow(2).mean().sqrt()),
             "b_abs": float(m.bias.detach().abs().mean()), "grad_norm": float(g.norm()),
             "feat_norm": float(hf.detach().norm(dim=1).mean()), "neg_frac": float((h <= 0).float().mean()),
             **_erank(hf)}
        a = net.acts[l]
        if hasattr(a, "D"):
            al = a.alpha.detach().float().cpu()
            d.update(alpha_mean=float(al.mean()), alpha_hi_frac=float((al > 0.3).float().mean()),
                     D_mean=float(a.D.detach().float().mean()))
        layers.append(d)
    net.train(was)
    return {"layers": layers, "loss": float(loss.detach()),
            "param_norm": float(torch.sqrt(sum(p.detach().pow(2).sum() for p in net.parameters())))}


def _data():
    return np.load(DATA, mmap_mode="r")  # (1000, 700, 3, 32, 32) uint8


def _task_classes(seed: int, n_tasks: int) -> np.ndarray:
    rng = np.random.RandomState(seed + 7919)
    pairs = []
    while len(pairs) < n_tasks:
        p = rng.permutation(1000)
        pairs += [(p[2 * i], p[2 * i + 1]) for i in range(500)]
    return np.array(pairs[:n_tasks])


def _cimg_tasks(seed: int, n_tasks: int, rng):
    """Continual ImageNet tasks; consumes ``rng`` exactly as the original inline loop did."""
    X = _data()
    for c0, c1 in _task_classes(seed, n_tasks):
        if rng.rand() < 0.5:
            c0, c1 = c1, c0
        xtr = torch.from_numpy(np.concatenate([X[c0, :N_TRAIN], X[c1, :N_TRAIN]])).float().div_(255)
        xte = torch.from_numpy(np.concatenate([X[c0, N_TRAIN:], X[c1, N_TRAIN:]])).float().div_(255)
        ytr = torch.cat([torch.zeros(N_TRAIN), torch.ones(N_TRAIN)]).long()
        yte = torch.cat([torch.zeros(N_TEST), torch.ones(N_TEST)]).long()
        yield xtr, ytr, xte, yte


def _mvtec_tasks(seed: int, n_tasks: int, rng):
    """Step 4, I1: a production line switching between the 15 MVTec AD products (proposal/PREREG_STEP4.md).
    Per seed and product a fixed test split (30% of defective images, at least 5, plus as many good ones);
    each visit trains on all other defective images plus an equal, freshly drawn set of good images."""
    Z = np.load(MVTEC)
    prods = sorted({k.split("/")[0] for k in Z.files})
    srng = np.random.RandomState(seed + 104729)
    split = {}
    for p in prods:
        good, bad = Z[p + "/good"], Z[p + "/bad"]
        gi, bi = srng.permutation(len(good)), srng.permutation(len(bad))
        nt = max(5, int(round(0.3 * len(bad))))
        split[p] = (good[gi[nt:]], bad[bi[nt:]], good[gi[:nt]], bad[bi[:nt]])
    order = []
    while len(order) < n_tasks:
        order += [prods[i] for i in srng.permutation(len(prods))]
    for p in order[:n_tasks]:
        gtr, btr, gte, bte = split[p]
        g = gtr[rng.choice(len(gtr), len(btr), replace=len(gtr) < len(btr))]
        c0, c1 = (g, btr) if rng.rand() < 0.5 else (btr, g)
        e0, e1 = (gte, bte) if c0 is g else (bte, gte)
        xtr = torch.from_numpy(np.concatenate([c0, c1])).float().div_(255)
        xte = torch.from_numpy(np.concatenate([e0, e1])).float().div_(255)
        ytr = torch.cat([torch.zeros(len(c0)), torch.ones(len(c1))]).long()
        yte = torch.cat([torch.zeros(len(e0)), torch.ones(len(e1))]).long()
        yield xtr, ytr, xte, yte


def train_run(spec: Dict[str, Any]) -> Dict[str, Any]:
    torch.set_num_threads(1)
    arm, seed = spec["arm"], spec["seed"]
    cfg = {**TASKS[spec["task"]], **spec.get("override", {})}
    t0 = time.perf_counter()
    ss = np.random.SeedSequence(seed).spawn(4)
    s_init, s_act, s_data, s_rest = (int(k.generate_state(1)[0]) for k in ss)
    torch.manual_seed(s_init)
    dev = torch.device(cfg["device"])
    mvtec = spec["task"] == "mvtec"
    net = Net(arm, s_act, spatial=36 if mvtec else 4)
    g_init = torch.Generator().manual_seed(s_init)
    with torch.no_grad():
        for m in list(net.convs) + list(net.fcs) + [net.head]:
            fan = m.weight[0].numel()
            m.weight.copy_(torch.randn(m.weight.shape, generator=g_init) * math.sqrt(2.0 / fan))
            m.bias.zero_()
    net.to(dev)
    params = list(net.parameters())
    if cfg["opt"] == "sgd":
        opt = torch.optim.SGD(params, lr=cfg["lr"], momentum=cfg["momentum"])
    else:
        opt = torch.optim.Adam(params, lr=cfg["lr"])
    use_redo = arms.uses_redo(arm)
    redo_tau, redo_every = cfg["redo_tau"], cfg["redo_every"]
    if arm.endswith("-L2Init") and "l2init" not in spec.get("override", {}):
        raise ValueError(f"{arm}: hyperparameter 'l2init' must be given (selected on held-out seeds)")
    if arm.startswith("ReLU-ReDo-tuned") or arm.startswith("ReLU-SnP") or arm.startswith("ReLU-L2Init") \
            or arm.startswith("ReLU-CBP") or arm == "DARL-L2Init" or arm == "ReLU-ReDo-L2Init":
        need = {"ReLU-ReDo": "redo", "ReLU-SnP": "snp", "ReLU-L2Init": "l2init", "ReLU-CBP": "cbp_rate",
                "DARL-L2Init": "l2init"}
        key = next(v for k, v in need.items() if arm.startswith(k))
        if key not in spec.get("override", {}):
            raise ValueError(f"{arm}: hyperparameter '{key}' must be given (selected on held-out seeds)")
    if arm.startswith("ReLU-ReDo-tuned") or arm == "ReLU-ReDo-L2Init":
        redo_tau, redo_every = cfg["redo"]
    snp = cfg.get("snp") if arm.startswith("ReLU-SnP") else None
    l2 = cfg.get("l2init") if arm.startswith("ReLU-L2Init") or arm.endswith("-L2Init") else None
    cbp = CBP(net, opt, cfg["cbp_rate"], cfg["cbp_maturity"], seed=s_rest) if arm.startswith("ReLU-CBP") else None
    theta0 = [p.detach().clone() for p in params] if l2 else None
    gen = torch.Generator().manual_seed(s_rest)
    rng = np.random.RandomState(s_data % 2**32)

    task_iter = _mvtec_tasks(seed, cfg["n_tasks"], rng) if mvtec else _cimg_tasks(seed, cfg["n_tasks"], rng)
    accs, health, steps, n_redo = [], [], 0, 0
    diags = []
    status = "completed"
    try:
        for t, (xtr, ytr, xte, yte) in enumerate(task_iter):
            mu = xtr.mean((0, 2, 3), keepdim=True)
            sd = xtr.std((0, 2, 3), keepdim=True) + 1e-5
            xtr, xte = ((xtr - mu) / sd).to(dev), ((xte - mu) / sd).to(dev)
            ytr, yte = ytr.to(dev), yte.to(dev)
            with torch.no_grad():  # fresh 2-unit head for every task
                net.head.weight.copy_((torch.randn(net.head.weight.shape, generator=gen) * math.sqrt(2.0 / 128)).to(dev))
                net.head.bias.zero_()
            for p in (net.head.weight, net.head.bias):
                opt.state.pop(p, None)
            if snp is not None and t > 0:  # Shrink & Perturb at the task boundary
                with torch.no_grad():
                    for m in list(net.convs) + list(net.fcs):
                        fan = m.weight[0].numel()
                        m.weight.mul_(snp[0]).add_((snp[1] * torch.randn(m.weight.shape, generator=gen) * math.sqrt(2.0 / fan)).to(dev))
                        m.bias.mul_(snp[0])
            n = len(ytr)
            for ep in range(cfg["epochs"]):
                perm = torch.from_numpy(rng.permutation(n)).to(dev)
                for i in range(0, n, cfg["batch"]):
                    b = perm[i:i + cfg["batch"]]
                    xb = xtr[b]
                    if mvtec:  # random horizontal / vertical flips (inspection images)
                        fh, fv = rng.rand(2) < 0.5
                        xb = xb.flip(3) if fh else xb
                        xb = xb.flip(2) if fv else xb
                    with darl_tracking(net):
                        out, post = net.forward_full(xb)
                    loss = F.cross_entropy(out, ytr[b])
                    if l2:
                        loss = loss + l2 * sum(((p - p0) ** 2).sum() for p, p0 in zip(params, theta0))
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    steps += 1
                    if cbp is not None:
                        cbp.step(post)
                    if use_redo and steps % redo_every == 0:
                        n_redo += redo_(net, opt, xtr[torch.from_numpy(rng.randint(n, size=256)).to(dev)], redo_tau, gen)
                if not math.isfinite(float(loss.detach())):
                    raise FloatingPointError("non-finite loss")
            net.eval()
            with torch.no_grad():
                acc = float((net(xte).argmax(1) == yte).float().mean())
            net.train()
            accs.append(acc)
            if t % 25 == 24 or t == cfg["n_tasks"] - 1:
                health.append({"task": t, **_dead(net, xtr[:500])})
            if cfg.get("diag") and (t % 10 == 9 or t == 0):
                bal = (torch.cat([torch.arange(250), torch.arange(N_TRAIN, N_TRAIN + 250)]) if not mvtec
                       else torch.arange(len(ytr))).to(dev)  # both classes
                diags.append({"task": t, "acc": acc, **_diag(net, xtr[bal], ytr[bal])})
    except FloatingPointError:
        status = "nonfinite"
    res = {"spec": spec, "status": status, "wall_seconds": time.perf_counter() - t0, "accs": accs,
           "health": health, "steps": steps, "redo_resets": n_redo if use_redo else None,
           "cbp_replaced": cbp.n_replaced if cbp else None}
    if diags:
        res["diag"] = diags
    if status == "completed":
        k = max(1, len(accs) // 10)
        res["summary"] = {"first_acc": float(np.mean(accs[:k])), "last_acc": float(np.mean(accs[-k:])),
                          "best_acc": float(max(np.convolve(accs, np.ones(k) / k, "valid"))),
                          "final_dead_frac": health[-1]["dead_frac"], "final_dormant_frac": health[-1]["dormant_frac"]}
        res["summary"]["plasticity_drop"] = res["summary"]["best_acc"] - res["summary"]["last_acc"]
    return res
