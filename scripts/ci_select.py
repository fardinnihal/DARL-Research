"""Continual ImageNet selections fixed in proposal/PREREG_SCOPE.md (S1).

    python scripts/ci_select.py pilot  -> results/ci_protocol.json  (optimiser, from ReLU on seeds 100-101)
    python scripts/ci_select.py tune   -> results/ci_tuned.json     (baselines, seed 100, by last_acc)
"""
import json
import sys
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parents[1] / "results"
OPTS = {"adam": {"opt": "adam", "lr": 0.001}, "sgd": {"opt": "sgd", "lr": 0.01, "momentum": 0.9}}
GRIDS = {"ReLU-ReDo-tuned": ("redo", [[0.025, 1000], [0.1, 1000]]),
         "ReLU-CBP-tuned": ("cbp_rate", [1e-4, 1e-3]),
         "ReLU-SnP": ("snp", [[0.9, 0.01], [0.7, 0.1]]),
         "ReLU-L2Init": ("l2init", [1e-4, 1e-3])}


def tag(v):
    return "_".join(map(str, v)) if isinstance(v, list) else str(v)


def runs(folder, arm):
    out = []
    for f in sorted((RES / folder / "cimg" / arm).glob("seed_*.json")):
        r = json.loads(f.read_text())
        out.append(r["summary"] if r["status"] == "completed" else None)
    return out


if sys.argv[1] == "pilot":
    drop = {}
    for o in OPTS:
        r = runs(f"tier_ci_pilot_{o}", "ReLU")
        if len(r) != 2:
            raise SystemExit(f"pilot {o}: {len(r)} runs")
        drop[o] = float(np.mean([s["plasticity_drop"] if s else 0.0 for s in r]))
        print(f"pilot {o}: ReLU plasticity_drop {drop[o]:.4f} ", [s and round(s["last_acc"], 3) for s in r])
    pick = "adam" if drop["adam"] >= 0.05 else "sgd" if drop["sgd"] >= 0.05 else max(drop, key=drop.get)
    print("->", pick)
    (RES / "ci_protocol.json").write_text(json.dumps({"pick": pick, "drop": drop, **OPTS[pick]}, indent=1))
else:
    out = {}
    for arm, (key, grid) in GRIDS.items():
        sc = {}
        for v in grid:
            r = runs(f"tier_ci_tune_{arm}_{tag(v)}", arm)
            if len(r) != 1:
                raise SystemExit(f"{arm} {v}: incomplete")
            sc[tag(v)] = (r[0]["last_acc"] if r[0] else 0.0, v)
            print(f"{arm:18s} {key}={tag(v):10s} last_acc={sc[tag(v)][0]:.4f}")
        out[arm] = {key: max(sc.values(), key=lambda t: t[0])[1]}
        print("->", arm, out[arm])
    (RES / "ci_tuned.json").write_text(json.dumps(out, indent=1))
