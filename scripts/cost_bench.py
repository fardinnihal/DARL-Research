"""Training/inference cost per step: MLP 784-256x4-10, batch 32, Adam (Tier C setting).

    python scripts/cost_bench.py
Writes results/cost_bench.json. Median over 5 repeats of 300 timed steps after 50 warm-up steps, CPU.
"""
import json, sys, time
from pathlib import Path
import numpy as np, torch
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from darl_study.tier_c.plasticity import build  # noqa: E402
from darl_study.activations.deploy import fold_darl  # noqa: E402

torch.set_num_threads(4)
ARMS = ["ReLU", "LReLU-0.01", "PReLU", "RReLU", "GELU", "DARL-B", "DARL-N"]
x, y = torch.randn(32, 784), torch.randint(0, 10, (32,))

def bench(arm, train=True, steps=300, warm=50, fold=False):
    m = build(arm, 0)
    if fold:
        m = fold_darl(m)
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    m.train(train)
    def step():
        if train:
            opt.zero_grad(); torch.nn.functional.cross_entropy(m(x), y).backward(); opt.step()
        else:
            with torch.no_grad(): m(x)
    for _ in range(warm): step()
    t = time.perf_counter()
    for _ in range(steps): step()
    return (time.perf_counter() - t) / steps * 1e6

out = {}
for a in ARMS:
    out[a] = {"train_us": float(np.median([bench(a, True) for _ in range(5)])),
              "eval_us": float(np.median([bench(a, False, 1000) for _ in range(5)]))}
    print(a, out[a], flush=True)
out["DARL-B-folded"] = {"train_us": float("nan"), "eval_us": float(np.median([bench("DARL-B", False, 1000, fold=True) for _ in range(5)]))}
print("folded", out["DARL-B-folded"])
base = out["ReLU"]
for a in out:
    out[a]["train_rel"] = out[a]["train_us"] / base["train_us"]
    out[a]["eval_rel"] = out[a]["eval_us"] / base["eval_us"]
(REPO / "results" / "cost_bench.json").write_text(json.dumps(out, indent=1))
