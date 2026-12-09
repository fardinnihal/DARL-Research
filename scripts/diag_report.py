"""Step-1 diagnosis report and step-2 variant pick (proposal/PREREG_DIAG.md; written before the data).

    .venv/bin/python scripts/diag_report.py
Reads results/tier_ci_diag, writes results/diag_report.md and results/diag_pick.json.
"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "results" / "tier_ci_diag" / "cimg"
ARMS = ["ReLU", "DARL-B-tuned", "LReLU-0.3", "ReLU-ReDo-tuned", "ReLU-CBP-tuned", "ReLU-SnP", "ReLU-L2Init"]
PLASTIC = ["ReLU-ReDo-tuned", "ReLU-CBP-tuned", "ReLU-L2Init", "ReLU-SnP", "LReLU-0.3"]
WIDTH = [32, 64, 128, 128, 128]
DARL = "DARL-B-tuned"


def load(arm):
    runs = []
    for f in sorted((D / arm).glob("seed_*.json")):
        r = json.load(open(f))
        if r.get("status") == "completed" and r.get("diag"):
            runs.append(r)
    return runs


def series(r):
    """Per-checkpoint metrics of one run, plus the 40-task moving accuracy at each checkpoint."""
    acc = np.array(r["accs"])
    out = {"task": [], "acc_ma": [], "param_norm": [], "srank": [], "alpha_hi": [], "grad": []}
    for d in r["diag"]:
        t = d["task"]
        out["task"].append(t)
        out["acc_ma"].append(acc[max(0, t - 39):t + 1].mean())
        out["param_norm"].append(d["param_norm"])
        out["srank"].append(np.mean([L["srank"] / w for L, w in zip(d["layers"], WIDTH)]))
        out["alpha_hi"].append(max(L.get("alpha_hi_frac", 0.0) for L in d["layers"]))
        out["grad"].append(np.mean([L["grad_norm"] for L in d["layers"]]))
    return {k: np.array(v) for k, v in out.items()}


def early_late(s, k):
    e = (s["task"] >= 9) & (s["task"] <= 49)
    l = s["task"] >= 359
    return s[k][e].mean(), s[k][l].mean()


def main():
    S = {a: [series(r) for r in load(a)] for a in ARMS}
    n = {a: len(v) for a, v in S.items()}
    lines = ["# Step-1 diagnosis report", "", "Criteria: proposal/PREREG_DIAG.md (written before the runs).", "",
             f"Runs per arm: {n}", ""]
    if n[DARL] == 0 or any(n[a] == 0 for a in PLASTIC):
        print("not enough runs yet", n)
        return

    def el(a, k):  # mean over seeds of (early, late)
        v = np.array([early_late(s, k) for s in S[a]])
        return v.mean(0)

    def rho(k):
        return float(np.mean([spearmanr(s[k], s["acc_ma"]).statistic for s in S[DARL]]))

    lines += ["## Early (tasks 10-50) vs late (tasks 360-400), mean over seeds", "",
              "| arm | param norm | srank/width | max frac slope>0.3 | mean grad norm |", "|---|---|---|---|---|"]
    for a in ARMS:
        cells = []
        for k in ("param_norm", "srank", "alpha_hi", "grad"):
            e, l = el(a, k)
            cells.append(f"{e:.3g} -> {l:.3g}")
        lines.append(f"| {a} | " + " | ".join(cells) + " |")

    res = {}
    # M1 weight growth
    g = {a: el(a, "param_norm")[1] / el(a, "param_norm")[0] for a in ARMS}
    r1 = rho("param_norm")
    res["M1"] = dict(met=bool(all(g[DARL] > g[a] for a in PLASTIC) and r1 <= -0.5), rho=r1,
                     growth={a: float(v) for a, v in g.items()})
    # M2 feature-rank collapse
    dr = {a: el(a, "srank")[0] - el(a, "srank")[1] for a in ARMS}
    r2 = rho("srank")
    res["M2"] = dict(met=bool(all(dr[DARL] > dr[a] for a in PLASTIC) and r2 >= 0.5), rho=r2,
                     fall={a: float(v) for a, v in dr.items()})
    # M3 slope trap
    e3, l3 = el(DARL, "alpha_hi")
    r3 = rho("alpha_hi") if np.ptp(np.concatenate([s["alpha_hi"] for s in S[DARL]])) > 0 else 0.0
    res["M3"] = dict(met=bool(l3 >= 0.05 and l3 > e3 and r3 <= -0.5), rho=float(r3), early=float(e3), late=float(l3))
    # M4 gradient attenuation
    dg = {a: el(a, "grad")[0] - el(a, "grad")[1] for a in ARMS}
    r4 = rho("grad")
    res["M4"] = dict(met=bool(all(dg[DARL] > dg[a] for a in PLASTIC) and r4 >= 0.5), rho=r4,
                     fall={a: float(v) for a, v in dg.items()})

    lines += ["", "## Mechanisms", ""]
    for m, v in res.items():
        lines.append(f"- {m}: {'MET' if v['met'] else 'not met'} (rho {v['rho']:+.2f}) {json.dumps({k: v[k] for k in v if k not in ('met', 'rho')})}")
    met = [m for m in res if res[m]["met"]]
    if met:
        top = max(met, key=lambda m: abs(res[m]["rho"]))
        pick = {"M1": "V-b", "M3": "V-c", "M2": "V-a", "M4": "V-a"}[top]
    else:
        top, pick = None, "V-a"
    lines += ["", f"**Step-2 variant: {pick}** (deciding mechanism: {top or 'none met -> default'})"]
    json.dump({"pick": pick, "mechanism": top, "mechanisms": res, "n": n},
              open(ROOT / "results" / "diag_pick.json", "w"), indent=1)
    (ROOT / "results" / "diag_report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
