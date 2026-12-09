"""Select B1 baseline hyperparameters from held-out seeds 100-102 (proposal/PREREG_BASELINES.md).

    python scripts/baseline_tune_select.py   -> results/baseline_tuned.json (+ prints the table)
Rule: highest mean last_acc averaged over both tasks and the three seeds.
"""
import json
import sys
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parents[1] / "results"
TASKS = ["randlabel_hard", "cifar_randlabel"]
GRIDS = {
    "ReLU-SnP": ("snp", [[l, s] for l in (0.4, 0.7, 0.9) for s in (0.01, 0.1)]),
    "ReLU-L2Init": ("l2init", [1e-5, 1e-4, 1e-3, 1e-2]),
    "ReLU-ReDo-tuned": ("redo_tuned", [[t, e] for t in (0.025, 0.1) for e in (100, 625)]),
}
if "--ext" in sys.argv:  # amendment A1 of proposal/PREREG_BASELINES.md: the extended grids
    GRIDS = {
        "ReLU-SnP": ("snp", GRIDS["ReLU-SnP"][1] + [[0.7, 0.3], [0.7, 1.0], [0.5, 0.1], [0.5, 0.3]]),
        "ReLU-ReDo-tuned": ("redo_tuned", GRIDS["ReLU-ReDo-tuned"][1]
                            + [[0.1, 25], [0.2, 25], [0.2, 100], [0.3, 25], [0.3, 100]]),
    }


def tag(v):
    return "_".join(map(str, v)) if isinstance(v, list) else str(v)


out = {}
for arm, (key, grid) in GRIDS.items():
    scores = {}
    for v in grid:
        acc = []
        for task in TASKS:
            for f in sorted((RES / f"tier_c_tune_{arm}_{tag(v)}" / task / arm).glob("seed_*.json")):
                r = json.loads(f.read_text())
                acc.append(r["summary"]["last_acc"] if r["status"] == "completed" else 0.0)
        scores[tag(v)] = (float(np.mean(acc)) if len(acc) == 6 else float("nan"), v)
        print(f"{arm:16s} {key}={tag(v):12s} n={len(acc)} mean last_acc={scores[tag(v)][0]:.4f}")
    if any(np.isnan(s) for s, _ in scores.values()):
        raise SystemExit(f"{arm}: incomplete tuning runs")
    best = max(scores.values(), key=lambda t: t[0])
    out[arm] = {key: best[1]}
    print(f"-> {arm}: {key} = {best[1]}\n")
(RES / ("baseline_tuned_ext.json" if "--ext" in sys.argv else "baseline_tuned.json")).write_text(json.dumps(out, indent=1))
