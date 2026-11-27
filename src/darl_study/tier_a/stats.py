"""Statistics for Tier A (proposal Sec. 3.7) and the Tier A hypothesis checks.

* Means with 95% percentile-bootstrap CIs (10,000 resamples, fixed seed).
* Paired comparisons by seed: two-sided Wilcoxon signed-rank test, exact when
  there are no ties or zero differences, otherwise the normal approximation
  with tie correction (zero differences dropped, "wilcox"); the method used is
  reported. Binary outcomes (collapse, success) use the exact McNemar test.
* Holm-Bonferroni across all comparisons against the reference arm within one
  setting and metric.
* Effect size: matched-pairs rank-biserial correlation (positive = reference
  arm has the LOWER value, i.e. better for dead fraction / MSE / collapse).
* Replication gate: Lu et al. (2020) collapse rates for the 10-layer width-2
  |x| network, 93.6% (He) and 40.3% (RAI); the gate passes if each value lies
  inside the exact Clopper-Pearson 95% CI of the replicated ReLU rate.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from scipy import stats as ss

LU_COLLAPSE = {"he": 0.936, "rai": 0.403}
METRICS = {  # name -> (key in final, lower_is_better, binary)
    "dead_frac": ("dead_frac", True, False),
    "dormant_025": ("dormant_025", True, False),
    "test_mse": ("test_mse", True, False),
    "collapsed": ("collapsed", True, True),
    "success": ("success", False, True),
    "srank": ("srank", False, False),
}


def bootstrap_ci(x: Sequence[float], n_boot: int = 10000, seed: int = 0):
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return (math.nan, math.nan)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(1)
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def clopper_pearson(k: int, n: int):
    if n == 0:
        return (math.nan, math.nan)
    r = ss.binomtest(k, n).proportion_ci(confidence_level=0.95, method="exact")
    return (float(r.low), float(r.high))


def paired_test(ref: Sequence[float], other: Sequence[float], binary: bool) -> Dict[str, Any]:
    a, b = np.asarray(ref, float), np.asarray(other, float)
    d = b - a  # positive: other arm higher than the reference
    out: Dict[str, Any] = {"n": int(len(d)), "mean_diff": float(d.mean()) if len(d) else math.nan}
    nz = d[d != 0]
    if len(nz) == 0:
        out.update(p=1.0, method="all differences zero", effect=0.0)
        return out
    if binary:
        k = int((nz > 0).sum())
        out.update(p=float(ss.binomtest(k, len(nz), 0.5).pvalue), method="exact McNemar",
                   effect=float((k - (len(nz) - k)) / len(nz)))
        return out
    ranks = ss.rankdata(np.abs(nz))
    r_plus, r_minus = ranks[nz > 0].sum(), ranks[nz < 0].sum()
    effect = float((r_plus - r_minus) / ranks.sum())
    exact = len(np.unique(np.abs(nz))) == len(nz) and len(nz) <= 50
    res = ss.wilcoxon(nz, zero_method="wilcox", method="exact" if exact else "approx",
                      correction=not exact)
    out.update(p=float(res.pvalue), method="exact Wilcoxon" if exact else "Wilcoxon (normal approx., ties)",
               effect=effect)
    return out


def holm(pvals: Sequence[float]) -> List[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * pvals[i])
        adj[i] = min(1.0, run)
    return adj.tolist()


# ----------------------------------------------------------------- loading
def load_results(root: Path) -> Dict[str, Dict[str, Dict[int, Dict[str, Any]]]]:
    """{setting: {arm: {seed: result}}}"""
    out: Dict[str, Dict[str, Dict[int, Dict[str, Any]]]] = {}
    for f in sorted(root.glob("*/*/seed_*.json")):
        r = json.loads(f.read_text())
        out.setdefault(f.parent.parent.name, {}).setdefault(f.parent.name, {})[r["spec"]["seed"]] = r
    return out


def arm_summary(runs: Dict[int, Dict[str, Any]]) -> Dict[str, Any]:
    done = [r for r in runs.values() if r["status"] == "completed"]
    s: Dict[str, Any] = {"n": len(runs), "completed": len(done),
                         "nonfinite": sum(r["status"] == "nonfinite" for r in runs.values()),
                         "wall_mean_s": float(np.mean([r["wall_seconds"] for r in runs.values()])) if runs else None}
    for name, (key, _, binary) in METRICS.items():
        v = [r["final"][key] for r in done]
        s[name] = {"mean": float(np.mean(v)) if v else math.nan, "ci95": bootstrap_ci(v),
                   "median": float(np.median(v)) if v else math.nan}
    rv = [r["final"]["revival_rate"] for r in done if r["final"]["revival_rate"] is not None]
    s["revival_rate"] = {"mean": float(np.mean(rv)) if rv else None, "n_runs_with_dead": len(rv),
                         "pooled": (sum(r["final"]["revived"] for r in done)
                                    / max(1, sum(r["final"]["dead_unit_checks"] for r in done)))}
    s["dead_layer_at_init"] = float(np.mean([r["init"]["dead_layer"] for r in runs.values() if r["init"]])) if runs else None
    s["collapsed_at_init"] = float(np.mean([r["init"]["collapsed"] for r in runs.values() if r["init"]])) if runs else None
    k = sum(r["final"]["collapsed"] for r in done)
    s["collapse_count"] = k
    s["collapse_ci_exact"] = clopper_pearson(k, len(done))
    if done and "darl" in done[0] and "alpha_time_mean" in done[0]["darl"]:
        s["alpha_time_mean"] = float(np.mean([r["darl"]["alpha_time_mean"] for r in done]))
        s["prop2_max_dalpha"] = float(max(r["darl"]["max_step_dalpha"] for r in done))
        s["prop2_bound"] = done[0]["darl"]["prop2_bound"]
    return s


def compare(setting_runs: Dict[str, Dict[int, Dict[str, Any]]], ref: str) -> Dict[str, Dict[str, Any]]:
    """Paired tests of every arm against ``ref``, Holm-corrected per metric."""
    out: Dict[str, Dict[str, Any]] = {}
    ref_runs = setting_runs.get(ref, {})
    others = [a for a in setting_runs if a != ref]
    for metric, (key, lower_better, binary) in METRICS.items():
        tests = {}
        for arm in others:
            seeds = sorted(s for s in ref_runs if s in setting_runs[arm]
                           and ref_runs[s]["status"] == "completed"
                           and setting_runs[arm][s]["status"] == "completed")
            a = [ref_runs[s]["final"][key] for s in seeds]
            b = [setting_runs[arm][s]["final"][key] for s in seeds]
            t = paired_test(a, b, binary)
            t["ref_better"] = (t["mean_diff"] > 0) if lower_better else (t["mean_diff"] < 0)
            tests[arm] = t
        adj = holm([tests[a]["p"] for a in others]) if others else []
        for a, p in zip(others, adj):
            tests[a]["p_holm"] = p
        out[metric] = tests
    return out


def hypotheses(settings: Dict[str, Dict[str, Any]], ref: str = "DARL-B", relu: str = "ReLU-He",
               controls: Sequence[str] = ("Ctl-SlopeMatched", "Ctl-Frozen", "Ctl-Shuffle"),
               alpha: float = 0.05) -> Dict[str, Any]:
    """Tier A verdicts for H1 and H2 (Table 4). H3-H5 need Tiers B-D."""
    h1_rows, h2_rows = {}, {}
    for name, s in settings.items():
        cmp = s["compare"]
        t = cmp["dead_frac"].get(relu)
        relu_fails = s["arms"].get(relu, {}).get("dead_frac", {}).get("mean", 0) > 0
        h1_rows[name] = {"p_holm": t and t["p_holm"], "darl_lower": t and t["ref_better"],
                         "significant": bool(t and t["ref_better"] and t["p_holm"] < alpha),
                         "relu_has_dead_units": relu_fails}
        rows = {}
        for c in controls:
            d, m = cmp["dead_frac"].get(c), cmp["test_mse"].get(c)
            if d is None or m is None:
                rows[c] = None
                continue
            rows[c] = {"death": {"p_holm": d["p_holm"], "darl_better": d["ref_better"]},
                       "task": {"p_holm": m["p_holm"], "darl_better": m["ref_better"]},
                       "beaten": bool(d["ref_better"] and d["p_holm"] < alpha
                                      and m["ref_better"] and m["p_holm"] < alpha)}
        h2_rows[name] = {"controls": rows,
                         "all_beaten": all(r and r["beaten"] for r in rows.values())}
    n_sig = sum(r["significant"] for r in h1_rows.values())
    h1 = ("supported" if n_sig >= 2 else
          "refuted" if not any(r["darl_lower"] for r in h1_rows.values() if r["relu_has_dead_units"]) else
          "not supported")
    n_h2 = sum(r["all_beaten"] for r in h2_rows.values())
    h2 = "supported" if n_h2 == len(h2_rows) and h2_rows else ("partly supported" if n_h2 else "not supported")
    return {"H1": {"verdict": h1, "settings_significant": n_sig, "rows": h1_rows,
                   "rule": "Holm-corrected p < 0.05 (DARL-B lower dead-unit fraction than ReLU-He) in >= 2 of 3 settings"},
            "H2": {"verdict": h2, "settings_all_controls_beaten": n_h2, "rows": h2_rows,
                   "rule": "DARL-B significantly better than slope-matched, frozen and shuffled controls on dead-unit fraction AND test MSE (Holm p < 0.05)"}}


def gate(settings_runs, setting: str, he: str = "ReLU-He", rai: str = "ReLU-RAI") -> Dict[str, Any]:
    out = {}
    for arm, init in ((he, "he"), (rai, "rai")):
        runs = settings_runs.get(setting, {}).get(arm, {})
        done = [r for r in runs.values() if r["status"] == "completed"]
        k = sum(r["final"]["collapsed"] for r in done)
        ci = clopper_pearson(k, len(done))
        out[arm] = {"collapsed": k, "n": len(done), "rate": k / len(done) if done else None,
                    "ci95": ci, "lu": LU_COLLAPSE[init],
                    "pass": bool(done) and ci[0] <= LU_COLLAPSE[init] <= ci[1]}
    out["pass"] = all(v["pass"] for v in out.values() if isinstance(v, dict))
    return out
