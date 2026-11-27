"""Pick the tuned LeakyReLU slope per setting from a tuning experiment.

Rule (fixed before the main runs): lowest mean VALIDATION MSE over the tuning
seeds; a non-finite run counts as +inf; ties go to the smaller slope. The test
set is never used.

    python scripts/tier_a_tune.py --config configs/tier_a/tune.json --out configs/tier_a/tuned_slopes.json
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from darl_study.tier_a.runner import REPO, exp_root, load
from darl_study.tier_a.stats import load_results

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
exp = load(a.config)
res = load_results(exp_root(exp))
slopes, table = {}, {}
for st in exp["settings"]:
    rows = []
    for arm in exp["arms"]:
        runs = res.get(st["name"], {}).get(arm["name"], {})
        v = [r["final"]["val_mse"] if r["status"] == "completed" else math.inf for r in runs.values()]
        rows.append((float(np.mean(v)) if v else math.inf, arm["act_kwargs"]["negative_slope"], len(v)))
    rows.sort()
    slopes[st["name"]] = rows[0][1]
    table[st["name"]] = [{"slope": s, "mean_val_mse": m, "n": n} for m, s, n in sorted(rows, key=lambda r: r[1])]
    print(st["name"], "->", rows[0][1], [(s, f"{m:.3e}") for m, s, _ in sorted(rows, key=lambda r: r[1])])
out = {"rule": "argmin mean validation MSE over tuning seeds; nonfinite = inf; ties -> smaller slope",
       "tuning_experiment": exp["name"], "seeds": exp["seeds"], "slopes": slopes, "table": table}
Path(a.out).write_text(json.dumps(out, indent=2))
print("wrote", a.out)
