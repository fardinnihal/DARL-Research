"""Mechanism experiment report: why does state-shuffled DARL beat DARL?

    python scripts/mechanism_report.py [--exp mechanism] [--ref DARL-B]

Per setting: mean dead / kink / always-positive fractions, slope on dead vs live
units, median test MSE, collapse and success rates, and paired Wilcoxon tests
(dead_frac, test_mse) of every arm against the reference, Holm-corrected within
setting and metric. Writes results/tier_a/<exp>/mechanism_report.md and .json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from darl_study.tier_a.stats import bootstrap_ci, holm, paired_test  # noqa: E402


def load(root):
    out = {}
    for f in root.glob("*/*/seed_*.json"):
        r = json.loads(f.read_text())
        if r.get("status") != "completed":
            continue
        s, a = f.parts[-3], f.parts[-2]
        out.setdefault(s, {}).setdefault(a, {})[r["spec"]["seed"]] = r["final"]
    return out


def fmt_p(p):
    return "<0.001" if p < 1e-3 else f"{p:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="mechanism")
    ap.add_argument("--ref", default="DARL-B")
    a = ap.parse_args()
    root = REPO / "results" / "tier_a" / a.exp
    exp = json.loads((root / "experiment.json").read_text())
    order = [x["name"] for x in exp["arms"]]
    data = load(root)
    lines, js = [f"# Mechanism report ({a.exp}), reference arm {a.ref}\n",
                 "dead = z<=0 on all test inputs; kink = unit changes sign on the test set; "
                 "pos = z>0 on all test inputs (linear). Tests: paired Wilcoxon vs reference, Holm within "
                 "setting x metric. Δ = arm − reference (negative = fewer dead / lower MSE).\n"], {}
    for s in sorted(data):
        runs = data[s]
        ref = runs.get(a.ref, {})
        rows, tests = [], {"dead_frac": [], "test_mse": []}
        arms = [x for x in order if x in runs]
        for arm in arms:
            r = runs[arm]
            common = sorted(set(r) & set(ref))
            for m in tests:
                if arm == a.ref or len(common) < 5:
                    tests[m].append(None)
                else:
                    tests[m].append(paired_test([ref[k][m] for k in common], [r[k][m] for k in common], False))
        for m in tests:
            ps = [t["p"] for t in tests[m] if t]
            adj = iter(holm(ps)) if ps else iter([])
            for t in tests[m]:
                if t:
                    t["p_holm"] = next(adj)
        lines += [f"\n## {s}\n",
                  "| arm | n | dead | 95% CI | kink | pos | α dead | α live | median MSE | collapse | success | Δdead (p) | ΔMSE (p) |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        js[s] = {}
        for i, arm in enumerate(arms):
            r = list(runs[arm].values())
            g = lambda k: [x.get(k) for x in r if x.get(k) is not None]  # noqa: E731
            dead = g("dead_frac")
            ci = bootstrap_ci(dead)
            row = {"n": len(r), "dead": float(np.mean(dead)), "dead_ci": ci,
                   "kink": float(np.mean(g("kink_frac"))) if g("kink_frac") else None,
                   "pos": float(np.mean(g("always_pos_frac"))) if g("always_pos_frac") else None,
                   "alpha_dead": float(np.mean(g("dead_alpha_mean"))) if g("dead_alpha_mean") else None,
                   "alpha_live": float(np.mean(g("alive_alpha_mean"))) if g("alive_alpha_mean") else None,
                   "mse_median": float(np.median(g("test_mse"))), "collapse": float(np.mean(g("collapsed"))),
                   "success": float(np.mean(g("success"))),
                   "vs_ref": {m: tests[m][i] for m in tests}}
            js[s][arm] = row
            f = lambda v, d=3: "–" if v is None else f"{v:.{d}f}"  # noqa: E731
            td = lambda t: "ref" if t is None else f"{t['mean_diff']:+.3f} ({fmt_p(t['p_holm'])})"  # noqa: E731
            tm = lambda t: "ref" if t is None else f"{t['mean_diff']:+.1e} ({fmt_p(t['p_holm'])})"  # noqa: E731
            lines.append(f"| {arm} | {row['n']} | {row['dead']:.3f} | [{ci[0]:.3f}, {ci[1]:.3f}] | {f(row['kink'])} | "
                         f"{f(row['pos'])} | {f(row['alpha_dead'])} | {f(row['alpha_live'])} | {row['mse_median']:.1e} | "
                         f"{row['collapse']:.0%} | {row['success']:.0%} | {td(tests['dead_frac'][i])} | {tm(tests['test_mse'][i])} |")
    (root / "mechanism_report.md").write_text("\n".join(lines) + "\n")
    (root / "mechanism_report.json").write_text(json.dumps(js, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
