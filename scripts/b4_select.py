"""B4 selection (proposal/PREREG_BASELINES.md): width-1024 held-out tuning -> results/baseline_tuned_w1024.json"""
import json, sys
from pathlib import Path
import numpy as np
RES = Path(__file__).resolve().parents[1] / "results"
G = {"ReLU-ReDo-tuned-w": ("redo_tuned", [[t, e] for t in (0.025, 0.1, 0.2) for e in (100, 625)]),
     "ReLU-SnP-w": ("snp", [[0.7, 0.1], [0.7, 0.3], [0.7, 1.0], [0.9, 0.3]]),
     "ReLU-L2Init-w": ("l2init", [0.0001, 0.001, 0.01]),
     "ReLU-CBP-w": ("cbp_rate", [0.0001, 0.001, 0.003, 0.01])}
tag = lambda v: "_".join(map(str, v)) if isinstance(v, list) else str(v)
out = {}
for arm, (k, grid) in G.items():
    best = None
    for v in grid:
        acc = [json.loads(f.read_text()) for t in ("randlabel_hard", "cifar_randlabel")
               for f in (RES / f"tier_c_tune_w1024_{arm}_{tag(v)}" / t / arm).glob("seed_*.json")]
        acc = [r["summary"]["last_acc"] if r["status"] == "completed" else 0.0 for r in acc]
        if len(acc) != 6:
            sys.exit(f"{arm} {v}: {len(acc)} runs")
        m = float(np.mean(acc)); print(f"{arm:18s} {k}={tag(v):10s} {m:.4f}")
        if best is None or m > best[0]:
            best = (m, v)
    out[arm] = {k: best[1], "width": 1024}; print("->", arm, best[1])
(RES / "baseline_tuned_w1024.json").write_text(json.dumps(out, indent=1))
