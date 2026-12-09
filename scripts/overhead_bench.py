"""Training-time and memory overhead of each method on the Continual ImageNet network.

    .venv/bin/python scripts/overhead_bench.py
Same network, same training loop code paths and same tuned hyperparameters as results/tier_ci
(results/ci_tuned.json). Synthetic inputs (timing only), CPU, 1 thread, batch 100.
One task = 600 steps (1200 images / 100 x 50 epochs), so Shrink & Perturb runs once per 600 steps
and ReDo once per 1000 steps, as in the real runs. Reports median time per step over 5 repeats.
Writes results/overhead_bench.json.
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from darl_study.activations import darl_tracking  # noqa: E402
from darl_study.tier_ci import continual_imagenet as ci  # noqa: E402

torch.set_num_threads(1)
TUNED = json.load(open(ROOT / "results" / "ci_tuned.json"))
ARMS = ["ReLU", "LReLU-0.3", "DARL-B-tuned", "ReLU-ReDo-tuned", "ReLU-CBP-tuned", "ReLU-SnP", "ReLU-L2Init"]
STEPS, REPS, B = 600, 5, 100


def bench(arm):
    torch.manual_seed(0)
    net = ci.Net(arm, 0)
    params = list(net.parameters())
    opt = torch.optim.Adam(params, lr=1e-3)
    gen = torch.Generator().manual_seed(0)
    cbp = ci.CBP(net, opt, TUNED["ReLU-CBP-tuned"]["cbp_rate"], 100) if arm == "ReLU-CBP-tuned" else None
    l2 = TUNED["ReLU-L2Init"]["l2init"] if arm == "ReLU-L2Init" else None
    theta0 = [p.detach().clone() for p in params] if l2 else None
    snp = TUNED["ReLU-SnP"]["snp"] if arm == "ReLU-SnP" else None
    redo = TUNED["ReLU-ReDo-tuned"]["redo"] if arm == "ReLU-ReDo-tuned" else None
    x = torch.randn(1200, 3, 32, 32)
    y = torch.randint(0, 2, (1200,))
    times, steps = [], 0
    for rep in range(REPS + 1):  # first repeat is warm-up
        t0 = time.perf_counter()
        if snp is not None:
            with torch.no_grad():
                for m in list(net.convs) + list(net.fcs):
                    fan = m.weight[0].numel()
                    m.weight.mul_(snp[0]).add_(snp[1] * torch.randn(m.weight.shape, generator=gen) * math.sqrt(2.0 / fan))
                    m.bias.mul_(snp[0])
        for i in range(STEPS):
            b = torch.randint(0, 1200, (B,))
            with darl_tracking(net):
                out, post = net.forward_full(x[b])
            loss = F.cross_entropy(out, y[b])
            if l2:
                loss = loss + l2 * sum(((p - p0) ** 2).sum() for p, p0 in zip(params, theta0))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            steps += 1
            if cbp is not None:
                cbp.step(post)
            if redo and steps % redo[1] == 0:
                ci.redo_(net, opt, x[torch.randint(0, 1200, (256,))], redo[0], gen)
        if rep:
            times.append((time.perf_counter() - t0) / STEPS * 1e3)
    n_par = sum(p.numel() for p in params)
    extra = {"ReLU-L2Init": n_par, "ReLU-CBP-tuned": 2 * 480, "DARL-B-tuned": 480}.get(arm, 0)
    for st in opt.state.values():
        pass
    return {"ms_per_step": float(np.median(times)), "ms_iqr": [float(np.percentile(times, 25)), float(np.percentile(times, 75))],
            "params": n_par, "extra_state_floats": extra}


res = {}
for a in ARMS:
    res[a] = bench(a)
    print(f"{a:18s} {res[a]['ms_per_step']:.2f} ms/step  extra state {res[a]['extra_state_floats']}", flush=True)
base = res["ReLU"]["ms_per_step"]
for a in ARMS:
    res[a]["overhead_vs_relu_pct"] = 100 * (res[a]["ms_per_step"] / base - 1)
    print(f"{a:18s} {res[a]['overhead_vs_relu_pct']:+.1f}%")
json.dump(res, open(ROOT / "results" / "overhead_bench.json", "w"), indent=1)
