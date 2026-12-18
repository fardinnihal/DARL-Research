"""Step-4 report: judges I1 (gate + R1), N1 (R2) and G1 (gate + R3) of proposal/PREREG_STEP4.md.

    .venv/bin/python scripts/step4_report.py
Writes results/step4_report.md and results/step4_verdict.json.
"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

R = Path(__file__).resolve().parents[1] / "results"
NEW = "DARL-L2Init"
MV_COMP = ["DARL-B-tuned", "ReLU", "LReLU-0.3", "ReLU-ReDo-tuned", "ReLU-CBP-tuned", "ReLU-SnP", "ReLU-L2Init"]
N1_ARMS = ["ReLU-ReDo-L2Init", "LReLU-0.3-L2Init"]
GAMES = ("asterix", "freeway", "seaquest")
RL_COMP = ["DARL-B-tuned", "ReLU-ReDo"]


def load(folder):
    out = {}
    for f in sorted(folder.glob("seed_*.json")):
        r = json.load(open(f))
        if r.get("status") == "completed":
            out[int(f.stem.split("_")[1])] = r
    return out


def holm(ps):
    ps = np.asarray(ps, float)
    order, adj, run = np.argsort(ps), np.empty(len(ps)), 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(ps) - i) * ps[k]))
        adj[k] = run
    return adj


def paired(a, b):
    s = sorted(set(a) & set(b))
    return s, np.array([a[x] for x in s]), np.array([b[x] for x in s])


def compare(L, ref, others, label):
    rows, ps = [], []
    for a, d in others.items():
        s, x, y = paired(ref, d)
        rows.append((a, float(np.mean(x - y)), int((x > y).sum()), len(s)))
        ps.append(wilcoxon(x, y).pvalue)
    hp = holm(ps)
    L += ["", f"| competitor | diff ({label} - it) | seeds won | two-sided p | Holm p |", "|---|---|---|---|---|"]
    for (a, d, w, n), p, h in zip(rows, ps, hp):
        L.append(f"| {a} | {d:+.4f} | {w}/{n} | {p:.2g} | {h:.2g} |")
    met = bool(all(h < 0.05 for h in hp) and all(r[1] > 0 for r in rows))
    return met, {r[0]: dict(diff=r[1], won=r[2], n=r[3], p=float(p), holm=float(h)) for r, p, h in zip(rows, ps, hp)}


def table(L, runs, key="last_acc"):
    L += ["| arm | n | first_acc | last_acc | sd | drop |", "|---|---|---|---|---|---|"]
    out = {}
    for a, v in runs.items():
        f = np.array([r["summary"]["first_acc"] for r in v.values()])
        x = np.array([r["summary"][key] for r in v.values()])
        L.append(f"| {a} | {len(x)} | {f.mean():.4f} | {x.mean():.4f} | {x.std(ddof=1):.4f} | {np.mean(f - x):+.4f} |")
        out[a] = dict(n=len(x), first=float(f.mean()), last=float(x.mean()), sd=float(x.std(ddof=1)))
    return out


def main():
    L = ["# Step-4 report", "", "Criteria: proposal/PREREG_STEP4.md (written before the runs). Nothing re-tuned.", ""]
    V = {}

    # I1: MVTec AD
    runs = {a: load(R / "step4_mvtec/mvtec" / a) for a in [NEW] + MV_COMP}
    L += ["## I1: continual visual inspection, MVTec AD (seeds 10-19)", ""]
    means = table(L, runs)
    relu_drop = means["ReLU"]["first"] - means["ReLU"]["last"]
    gate = bool(relu_drop >= 0.05)
    L += ["", f"Gate (ReLU first - last >= 0.05): {relu_drop:+.4f} -> **{'PASSED' if gate else 'FAILED'}**"]
    acc = {a: {s: r["summary"]["last_acc"] for s, r in v.items()} for a, v in runs.items()}
    r1, comp = compare(L, acc[NEW], {a: acc[a] for a in MV_COMP}, NEW)
    r1 = r1 and gate
    L += ["", f"**R1**: **{'MET' if r1 else 'NOT MET'}**" + ("" if gate else " (gate failed, not claimed)"), ""]
    V["I1"] = dict(gate=gate, relu_drop=float(relu_drop), R1=r1, means=means, tests=comp)

    # N1: combinations on Continual ImageNet
    darl = {}
    for st in ("step2_ci", "step3_ci"):
        darl.update(load(R / st / "cimg" / NEW))
    combo = {a: load(R / "step4_ci/cimg" / a) for a in N1_ARMS}
    tuned = json.load(open(R / "step4_tuned.json"))
    L += ["## N1: is it just 'add L2-Init'? Continual ImageNet (seeds 10-23)", "",
          "c chosen on seed 100: " + ", ".join(f"{a} c={tuned[a]['l2init']:g}" for a in N1_ARMS), ""]
    nm = table(L, {NEW: darl, **combo})
    acc = {a: {s: r["summary"]["last_acc"] for s, r in v.items()} for a, v in {NEW: darl, **combo}.items()}
    r2, comp = compare(L, acc[NEW], {a: acc[a] for a in N1_ARMS}, NEW)
    L += ["", f"**R2**: **{'MET' if r2 else 'NOT MET'}**", ""]
    V["N1"] = dict(R2=r2, means=nm, tests=comp, c={a: tuned[a]["l2init"] for a in N1_ARMS})

    # G1: more MinAtar games, rr16
    L += ["## G1: DQN replay ratio 16 on asterix, freeway, seaquest (seeds 10-19)", "",
          "| game | ReLU rr4 | ReLU rr16 | DARL-B-tuned | ReLU-ReDo | DARL-L2Init | gate |", "|---|---|---|---|---|---|---|"]
    raw, passed, games = {}, [], {}
    for g in GAMES:
        rr4 = {s: r["summary"]["final_return"] for s, r in load(R / "step4_rl4" / g / "ReLU").items()}
        raw[g] = {a: {s: r["summary"]["final_return"] for s, r in load(R / "step4_rl16" / g / a).items()}
                  for a in ["ReLU", NEW] + RL_COMP}
        m4 = float(np.mean(list(rr4.values())))
        m = {a: float(np.mean(list(v.values()))) for a, v in raw[g].items()}
        ok = m["ReLU"] < m4
        if ok:
            passed.append(g)
        games[g] = dict(rr4=m4, rr16=m, gate=bool(ok), norm={a: x / m4 for a, x in m.items()})
        L.append(f"| {g} | {m4:.3f} | {m['ReLU']:.3f} | {m['DARL-B-tuned']:.3f} | {m['ReLU-ReDo']:.3f} | "
                 f"{m[NEW]:.3f} | {'pass' if ok else 'fail'} |")
    L += ["", "Normalised score = final return / mean ReLU rr4 return of that game.", ""]
    sc = {}
    for a in ["ReLU", NEW] + RL_COMP:
        seeds = set.intersection(*[set(raw[g][a]) for g in passed]) if passed else set()
        sc[a] = {s: float(np.mean([raw[g][a][s] / games[g]["rr4"] for g in passed])) for s in seeds}
    r3, comp = False, {}
    if passed:
        L += [f"Games passing the gate: {', '.join(passed)}", "", "| arm | mean normalised score |", "|---|---|"]
        for a, v in sc.items():
            L.append(f"| {a} | {np.mean(list(v.values())):.3f} |")
        r3, comp = compare(L, sc[NEW], {a: sc[a] for a in RL_COMP}, NEW)
    else:
        L.append("No game passed the gate.")
    L += ["", f"**R3**: **{'MET' if r3 else 'NOT MET'}**", ""]
    V["G1"] = dict(R3=r3, passed=passed, games=games, scores={a: float(np.mean(list(v.values()))) for a, v in sc.items() if v},
                   tests=comp)

    (R / "step4_report.md").write_text("\n".join(L) + "\n")
    json.dump(V, open(R / "step4_verdict.json", "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
