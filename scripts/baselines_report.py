"""B1-B3 report with the criteria of proposal/PREREG_BASELINES.md.

    python scripts/baselines_report.py   -> results/baselines_report.md
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from darl_study.tier_a.stats import holm, paired_test, bootstrap_ci  # noqa: E402

RES = REPO / "results"
TASKS = ["randlabel_hard", "cifar_randlabel"]


def load(name, task, arm, key="last_acc"):
    out, bad = {}, 0
    for f in sorted((RES / name / task / arm).glob("seed_*.json")):
        r = json.loads(f.read_text())
        if r.get("status") == "completed":
            out[r["spec"]["seed"]] = r["summary"][key]
        else:
            bad += 1
    return out, bad


def table(name, arms, ref, L, key="last_acc", tasks=TASKS):
    verdict = {}
    for task in tasks:
        L += [f"#### {task}", "", f"| arm | n | {key} mean [95% CI] | Δ vs {ref} | p (Holm) |", "|---|---|---|---|---|"]
        R, _ = load(name, task, ref, key)
        rows, ps = [], []
        for arm in arms:
            A, bad = load(name, task, arm, key)
            if not A:
                continue
            v = np.array(list(A.values()))
            lo, hi = bootstrap_ci(v)
            cell = f"{v.mean():.3f} [{lo:.3f}, {hi:.3f}]" + (f" ({bad} diverged)" if bad else "")
            if arm == ref:
                rows.append([arm, len(v), cell, "–", None])
                continue
            common = sorted(set(A) & set(R))
            t = paired_test([R[s] for s in common], [A[s] for s in common], False)
            rows.append([arm, len(v), cell, f"{t['mean_diff']:+.3f}", len(ps)])
            ps.append(t["p"])
            verdict[(task, arm)] = t["mean_diff"]
        adj = holm(ps) if ps else []
        for r in rows:
            p = adj[r[4]] if r[4] is not None else None
            if p is not None:
                verdict[(task, r[0])] = (verdict[(task, r[0])], p)
            L.append(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {'' if p is None else f'{p:.3g}'} |")
        L.append("")
    return verdict


L = ["# Baseline extension report (B1-B3)", "", "Criteria: proposal/PREREG_BASELINES.md (written before the runs).", ""]
tuned = RES / "baseline_tuned.json"
if tuned.exists():
    L += ["Hyperparameters selected on held-out seeds 100-102: `" + tuned.read_text().replace("\n", " ") + "`",
          "(CBP rate 3e-3, selected earlier with the same rule.)", ""]

# reproducibility check
rep = []
for arm in ["ReLU", "DARL-B-tuned"]:
    a, _ = load("tier_c_repro", "cifar_randlabel", arm)
    b, _ = load("tier_c", "cifar_randlabel", arm)
    rep += [(arm, s, a[s], b.get(s)) for s in a]
if rep:
    ok = all(x == y for *_, x, y in rep)
    L += [f"Reproducibility check (modified code vs stored runs): {'EXACT MATCH' if ok else 'MISMATCH'} "
          + ", ".join(f"{a} s{s}: {x:.4f}/{y:.4f}" for a, s, x, y in rep), ""]

# B1
EXT = [a for a in ("ReLU-ReDo-tuned-ext", "ReLU-SnP-ext") if (RES / "tier_c" / TASKS[0] / a).exists()]
B1 = ["DARL-B-tuned", "ReLU", "ReLU-CBP-tuned", "ReLU-ReDo-tuned", "ReLU-SnP", "ReLU-L2Init", "CReLU"] + EXT
L += ["## B1: tuned baselines (width 256), last_acc, reference DARL-B-tuned", ""]
v1 = table("tier_c", B1, "DARL-B-tuned", L)
# amendment A1: a baseline is judged by its -ext version when one was run
base = [b + "-ext" if b + "-ext" in EXT else b for b in ["ReLU-CBP-tuned", "ReLU-ReDo-tuned", "ReLU-SnP", "ReLU-L2Init", "CReLU"]]
res = {}
for b in base:
    res[b] = all((t, b) in v1 and isinstance(v1[(t, b)], tuple) and v1[(t, b)][0] < 0 and v1[(t, b)][1] < 0.05
                 for t in TASKS)
    L.append(f"- DARL-B-tuned vs {b}: {'significantly better on both tasks' if res[b] else 'NOT significantly better on both tasks'}")
if len(res) == len(base) and all((t, b) in v1 for t in TASKS for b in base):
    L += ["", f"**B1 criterion: {'MET' if all(res.values()) else 'NOT MET'}**", ""]

# B2
B2 = ["DARL-B-tuned", "ReLU", "LReLU-0.3", "ReLU-ReDo", "ReLU-CBP-tuned", "ReLU-ReDo-tuned", "ReLU-SnP", "ReLU-L2Init",
      "CReLU"] + [a for a in EXT if (RES / "tier_c_w1024" / TASKS[0] / a).exists()]
L += ["## B2: width 1024", ""]
v2 = table("tier_c_w1024", B2, "DARL-B-tuned", L)
drop = {t: load("tier_c_w1024", t, "ReLU", "plasticity_drop")[0] for t in TASKS}
if all(drop.values()):
    i_ok = all(np.mean(list(drop[t].values())) >= 0.1 for t in TASKS)
    L.append("(i) ReLU plasticity_drop: " + ", ".join(f"{t} {np.mean(list(drop[t].values())):.3f}" for t in TASKS)
             + f" -> {'loss persists' if i_ok else 'width removes the loss'}")
    others = [a for a in B2 if a != "DARL-B-tuned" and a + "-ext" not in B2]
    if all((t, a) in v2 and isinstance(v2[(t, a)], tuple) for t in TASKS for a in others):
        ii = all(v2[(t, a)][0] < 0 and v2[(t, a)][1] < 0.05 for t in TASKS for a in others)
        losers = [f"{a} ({t})" for t in TASKS for a in others if not (v2[(t, a)][0] < 0 and v2[(t, a)][1] < 0.05)]
        L += [f"(ii) DARL-B-tuned significantly better than all: {'yes' if ii else 'no: ' + ', '.join(losers)}",
              "", f"**B2 criterion: {'MET' if i_ok and ii else 'NOT MET'}**", ""]

# B4: baselines re-tuned at width 1024 (PREREG_BASELINES.md, B4)
B4W = ["ReLU-ReDo-tuned-w", "ReLU-SnP-w", "ReLU-L2Init-w", "ReLU-CBP-w"]
if all((RES / "tier_c_w1024" / t / a).exists() for t in TASKS for a in B4W):
    w = RES / "baseline_tuned_w1024.json"
    L += ["## B4: baselines re-tuned at width 1024, reference DARL-B-tuned (not re-tuned)", "",
          "Selected on seeds 100-102: `" + w.read_text().replace("\n", " ") + "`", ""]
    v4 = table("tier_c_w1024", ["DARL-B-tuned"] + B4W, "DARL-B-tuned", L)
    ok4 = {}
    for a in B4W:
        ok4[a] = all(isinstance(v4.get((t, a)), tuple) and v4[(t, a)][0] < 0 and v4[(t, a)][1] < 0.05 for t in TASKS)
        L.append(f"- DARL-B-tuned vs {a}: {'significantly better on both tasks' if ok4[a] else 'NOT significantly better on both tasks (width claim withdrawn for this baseline)'}")
    L += ["", f"**B4 criterion: {'MET' if all(ok4.values()) else 'NOT MET (' + ', '.join(a for a in B4W if not ok4[a]) + ')'}**", ""]

# B3
L += ["## B3: Tier B CNN (CIFAR-10), test accuracy, reference ReLU", ""]
table("tier_b_final", ["ReLU", "LReLU-0.01", "PReLU", "ReLU-ReDo", "DARL-B", "DARL-B-tuned", "GELU", "RReLU", "Shuffle",
                 "Random-iid"], "ReLU", L, key="test_acc", tasks=["plain"])
table("tier_b_final", ["ReLU", "LReLU-0.01", "PReLU", "DARL-B-tuned"], "ReLU", L, key="test_acc", tasks=["bn"])
L += ["Dead fraction (plain):", ""]
table("tier_b_final", ["ReLU", "LReLU-0.01", "PReLU", "ReLU-ReDo", "DARL-B", "DARL-B-tuned"], "ReLU", L, key="dead_frac",
      tasks=["plain"])
(RES / "baselines_report.md").write_text("\n".join(L))
print("\n".join(L))
