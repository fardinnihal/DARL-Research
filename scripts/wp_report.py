"""WP1 / WP2 report with the criteria of proposal/PREREG_WP1_WP2.md.

    python scripts/wp_report.py        -> results/wp_report.md
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats as ss

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from darl_study.tier_a.stats import holm, paired_test  # noqa: E402

RES = REPO / "results"
TASKS = ["randlabel_hard", "cifar_randlabel"]


def load(name, task, arm):
    out = {}
    for f in sorted((RES / name / task / arm).glob("seed_*.json")):
        r = json.loads(f.read_text())
        if r.get("status") == "completed":
            out[r["spec"]["seed"]] = r
    return out


def last(rs):
    return {s: r["summary"]["last_acc"] for s, r in rs.items()}


lines = ["# WP1 / WP2 report", "", "Criteria: proposal/PREREG_WP1_WP2.md (written before the runs).", ""]

# ---------------------------------------------------------------- WP1
WP1_ARMS = ["ReLU", "ReLU-ReDo", "DARL-B-tuned", "DARL-S-tuned", "DARL-S", "DARL-ReDo-tuned", "LReLU-0.3"]
lines += ["## WP1: DARL under LayerNorm", ""]
verdict = {}
for norm, name in [("LayerNorm", "tier_c_h5"), ("no norm", "tier_c")]:
    lines += [f"### {norm}", "", "| task | arm | n | last_acc (mean ± s.d.) | final dead | final dormant |",
              "|---|---|---|---|---|---|"]
    for task in TASKS:
        for arm in WP1_ARMS:
            rs = load(name, task, arm)
            if not rs:
                continue
            a = np.array(list(last(rs).values()))
            dd = np.mean([r["summary"]["final_dead_frac"] for r in rs.values()])
            dm = np.mean([r["summary"]["final_dormant_frac"] for r in rs.values()])
            lines.append(f"| {task} | {arm} | {len(a)} | {a.mean():.3f} ± {a.std(ddof=1) if len(a) > 1 else 0:.3f} | {dd:.3f} | {dm:.3f} |")
        lines.append("")
    # paired tests vs references
    ref = "ReLU-ReDo" if norm == "LayerNorm" else "DARL-B-tuned"
    lines += [f"Paired tests, reference **{ref}** (Δ = arm − ref; Holm over arms within task):", "",
              "| task | arm | n | Δ mean | p (Holm) |", "|---|---|---|---|---|"]
    for task in TASKS:
        R = last(load(name, task, ref))
        rows, ps = [], []
        for arm in ["DARL-S-tuned", "DARL-S", "DARL-ReDo-tuned"]:
            A = last(load(name, task, arm))
            common = sorted(set(A) & set(R))
            if len(common) < 2:
                continue
            t = paired_test([R[s] for s in common], [A[s] for s in common], False)
            rows.append((arm, len(common), t["mean_diff"]))
            ps.append(t["p"])
        for (arm, n, d), p in zip(rows, holm(ps) if ps else []):
            lines.append(f"| {task} | {arm} | {n} | {d:+.3f} | {p:.3g} |")
            verdict[(norm, task, arm)] = (d, p)
    lines.append("")

ok = []
for task in TASKS:
    v = verdict.get(("LayerNorm", task, "DARL-S-tuned"))
    w = verdict.get(("no norm", task, "DARL-S-tuned"))
    if v is None or w is None:
        ok.append(None)
        continue
    primary = v[0] >= 0 and not (v[0] < 0 and v[1] < 0.05)
    clear = v[0] > 0 and v[1] < 0.05
    nonorm_ok = not (w[0] < 0 and w[1] < 0.05)
    ok.append((primary and nonorm_ok, clear))
    lines.append(f"- {task}: LN Δ vs ReDo {v[0]:+.3f} (p {v[1]:.3g}); no-norm Δ vs DARL-B-tuned {w[0]:+.3f} (p {w[1]:.3g})"
                 f" -> primary {'MET' if primary and nonorm_ok else 'NOT MET'}{', clear win' if clear else ''}")
if all(o is not None for o in ok):
    lines += ["", f"**WP1 primary criterion: {'MET' if all(o[0] for o in ok) else 'NOT MET'}**"
              f"{' (clear win on both tasks)' if all(o[1] for o in ok) else ''}", ""]

# ---------------------------------------------------------------- WP2
DIAG = ["srank", "srank_last", "wnorm", "lin_frac", "neg_frac", "pre_mean", "pre_std", "grad_norm", "dead_frac", "dormant_frac"]
WP2_ARMS = ["ReLU", "LReLU-0.3", "RReLU", "ReLU-ReDo", "DARL-B", "DARL-B-tuned", "DARL-N-tuned", "Shuffle-tuned", "Inverse"]
lines += ["## WP2: what predicts plasticity loss?", "",
          "For each diagnostic: Spearman ρ across arms (arm means) between plasticity_drop and (a) the value at the "
          "end of the sequence, (b) its change from task 1. Then the fraction of seeds in which it separates "
          "DARL-B from DARL-B-tuned in the direction of the across-arm correlation.", ""]
res2 = {}
for task in TASKS:
    data = {arm: load("tier_c_wp2", task, arm) for arm in WP2_ARMS}
    data = {a: r for a, r in data.items() if r}
    if len(data) < 4:
        continue
    lines += [f"### {task}", "", "| diagnostic | ρ (end) | ρ (change) | DARL-B vs tuned, seeds in direction |",
              "|---|---|---|---|"]
    drop = {a: np.mean([r["summary"]["plasticity_drop"] for r in rs.values()]) for a, rs in data.items()}
    for k in DIAG:
        end, chg = {}, {}
        for a, rs in data.items():
            e = [r["per_task"][-1].get(k) for r in rs.values()]
            c = [r["per_task"][-1].get(k) - r["per_task"][0].get(k) for r in rs.values()
                 if r["per_task"][-1].get(k) is not None and r["per_task"][0].get(k) is not None]
            if None in e:
                continue
            end[a], chg[a] = np.mean(e), np.mean(c)
        arms_ = sorted(end)
        rho_e = ss.spearmanr([end[a] for a in arms_], [drop[a] for a in arms_])[0]
        rho_c = ss.spearmanr([chg[a] for a in arms_], [drop[a] for a in arms_])[0]
        sep = "–"
        best = (rho_e, "end") if abs(rho_e) >= abs(rho_c) else (rho_c, "chg")
        if "DARL-B" in data and "DARL-B-tuned" in data:
            b, t = data["DARL-B"], data["DARL-B-tuned"]
            common = sorted(set(b) & set(t))

            def val(r):
                return r["per_task"][-1][k] if best[1] == "end" else r["per_task"][-1][k] - r["per_task"][0][k]
            # DARL-B has the larger drop, so it should have the larger value if rho > 0
            n_dir = sum((val(b[s]) > val(t[s])) == (best[0] > 0) for s in common)
            sep = f"{n_dir}/{len(common)} ({best[1]})"
            res2[(task, k)] = (best[0], n_dir, len(common))
        lines.append(f"| {k} | {rho_e:+.2f} | {rho_c:+.2f} | {sep} |")
    lines.append("")

passed = [k for k in DIAG if all((t, k) in res2 and abs(res2[(t, k)][0]) >= 0.7 and res2[(t, k)][1] >= 9
                                 for t in TASKS)]
lines += [f"**WP2 diagnostics meeting the criterion on both tasks: {', '.join(passed) if passed else 'none'}**", ""]

(RES / "wp_report.md").write_text("\n".join(lines))
print("\n".join(lines))
