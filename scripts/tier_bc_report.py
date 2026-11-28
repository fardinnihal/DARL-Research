"""Report for Tier B (vision) and Tier C (plasticity).

    python scripts/tier_bc_report.py --tier c --ref DARL-B
    python scripts/tier_bc_report.py --tier b --ref DARL-B

Per task: mean and bootstrap 95% CI of each summary metric, paired Wilcoxon vs
the reference arm (Holm within task x metric). Writes report.md / report.json
into results/tier_<tier>/.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from darl_study.tier_a.stats import bootstrap_ci, holm, paired_test  # noqa: E402

METRICS = {"b": ["test_acc", "dead_frac", "dormant_frac", "max_dead_frac"],
           "c": ["last_acc", "mean_acc", "plasticity_drop", "final_dead_frac", "final_dormant_frac"]}
ORDER = ["ReLU", "LReLU-0.01", "LReLU-0.1", "LReLU-0.3", "PReLU", "RReLU", "GELU", "ReLU-ReDo", "DARL-B", "DARL-B-tuned", "DARL-N", "DARL-N-tuned",
         "Shuffle", "Shuffle-tuned", "Random-iid", "Random-fixed", "Inverse"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", choices=("b", "c"), required=True)
    ap.add_argument("--ref", default="DARL-B")
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    root = REPO / "results" / (a.name or f"tier_{a.tier}")
    data = {}
    for f in root.glob("*/*/seed_*.json"):
        r = json.loads(f.read_text())
        if r.get("status") == "completed":
            data.setdefault(f.parts[-3], {}).setdefault(f.parts[-2], {})[r["spec"]["seed"]] = r["summary"]
    mets = METRICS[a.tier]
    lines, js = [f"# Tier {a.tier.upper()} report (reference {a.ref})\n",
                 "mean [95% bootstrap CI]; Δ vs reference with Holm-adjusted paired Wilcoxon p.\n"], {}
    for task in sorted(data):
        runs = data[task]
        arms = [x for x in ORDER if x in runs] + sorted(set(runs) - set(ORDER))
        ref = runs.get(a.ref, {})
        tests = {}
        for m in mets:
            ts = []
            for arm in arms:
                common = sorted(set(runs[arm]) & set(ref))
                ts.append(None if arm == a.ref or len(common) < 3 else
                          paired_test([ref[k][m] for k in common], [runs[arm][k][m] for k in common], False))
            adj = iter(holm([t["p"] for t in ts if t]))
            for t in ts:
                if t:
                    t["p_holm"] = next(adj)
            tests[m] = ts
        lines += [f"\n## {task}\n", "| arm | n | " + " | ".join(mets) + " |", "|---|---|" + "---|" * len(mets)]
        js[task] = {}
        for i, arm in enumerate(arms):
            vals = list(runs[arm].values())
            cells, row = [], {"n": len(vals)}
            for m in mets:
                x = [v[m] for v in vals]
                ci = bootstrap_ci(x) if len(x) > 1 else (x[0], x[0])
                t = tests[m][i]
                row[m] = {"mean": float(np.mean(x)), "ci": ci, "vs_ref": t}
                sig = "" if t is None else (f" Δ{t['mean_diff']:+.3f}" + ("*" if t["p_holm"] < 0.05 else ""))
                cells.append(f"{np.mean(x):.3f} [{ci[0]:.3f}, {ci[1]:.3f}]{sig}")
            js[task][arm] = row
            lines.append(f"| {arm} | {len(vals)} | " + " | ".join(cells) + " |")
    lines.append("\n`*` = Holm-adjusted p < 0.05 vs reference.")
    (root / "report.md").write_text("\n".join(lines) + "\n")
    (root / "report.json").write_text(json.dumps(js, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
