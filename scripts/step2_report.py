"""Step-2 report: judges P1, P2, S1, S2 of proposal/PREREG_STEP2.md on the fresh seeds.

    .venv/bin/python scripts/step2_report.py
Writes results/step2_report.md and results/step2_verdict.json.
"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

R = Path(__file__).resolve().parents[1] / "results"
NEW, OLD = "DARL-L2Init", "DARL-B-tuned"


def load(folder):
    out = {}
    for f in sorted(folder.glob("seed_*.json")):
        r = json.load(open(f))
        if r.get("status") == "completed":
            out[int(f.stem.split("_")[1])] = r
    return out


def holm(ps):
    order = np.argsort(ps)
    adj, run = np.empty(len(ps)), 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(ps) - i) * ps[k]))
        adj[k] = run
    return adj


def paired(a, b):
    s = sorted(set(a) & set(b))
    return s, np.array([a[x] for x in s]), np.array([b[x] for x in s])


def growth(r):
    d = r["diag"]
    e = [x["param_norm"] for x in d if 9 <= x["task"] <= 49]
    l = [x["param_norm"] for x in d if x["task"] >= 359]
    return np.mean(l) / np.mean(e)


def main():
    L, V = ["# Step-2 report (fresh seeds)", "", "Criteria: proposal/PREREG_STEP2.md (written before the runs).",
            f"Tuned c: {json.load(open(R / 'step2_tuned.json'))}", ""], {}

    # ---- E1 Continual ImageNet
    ARMS = [NEW, OLD, "ReLU", "LReLU-0.3", "ReLU-ReDo-tuned", "ReLU-CBP-tuned", "ReLU-SnP", "ReLU-L2Init"]
    runs = {a: load(R / "step2_ci" / "cimg" / a) for a in ARMS}
    acc = {a: {s: r["summary"]["last_acc"] for s, r in v.items()} for a, v in runs.items()}
    L += ["## E1 Continual ImageNet (seeds 10-15)", "", "| arm | n | last_acc mean | sd | plasticity drop | dead frac |",
          "|---|---|---|---|---|---|"]
    for a in ARMS:
        x = np.array(list(acc[a].values()))
        dr = np.mean([r["summary"]["plasticity_drop"] for r in runs[a].values()])
        dd = np.mean([r["summary"]["final_dead_frac"] for r in runs[a].values()])
        L.append(f"| {a} | {len(x)} | {x.mean():.4f} | {x.std(ddof=1):.4f} | {dr:.3f} | {dd:.3f} |")
    s, x, y = paired(acc[NEW], acc[OLD])
    p1a = wilcoxon(x, y, alternative="greater").pvalue
    comp = ARMS[2:]
    best = max(comp, key=lambda a: np.mean(list(acc[a].values())))
    gap = x.mean() - np.mean(list(acc[best].values()))
    P1 = bool(p1a < 0.05 and gap >= -0.01)
    L += ["", f"**P1**: {NEW} vs {OLD}: diff {np.mean(x - y):+.4f}, wins {int((x > y).sum())}/{len(s)}, one-sided p {p1a:.4f}; "
          f"gap to best competitor ({best}) {gap:+.4f} (need >= -0.01) -> **{'MET' if P1 else 'NOT MET'}**", ""]
    L += ["| competitor | diff (DARL-L2Init - it) | seeds won | two-sided p | Holm p |", "|---|---|---|---|---|"]
    rows, ps = [], []
    for a in comp:
        s2, x2, y2 = paired(acc[NEW], acc[a])
        rows.append((a, np.mean(x2 - y2), int((x2 > y2).sum()), len(s2)))
        ps.append(wilcoxon(x2, y2).pvalue)
    for (a, d, w, n), p, h in zip(rows, ps, holm(np.array(ps))):
        L.append(f"| {a} | {d:+.4f} | {w}/{n} | {p:.4f} | {h:.4f} |")
    gn = {a: {sd: growth(r) for sd, r in runs[a].items() if r.get("diag")} for a in (NEW, OLD)}
    s3, gN, gO = paired(gn[NEW], gn[OLD])
    P2 = bool(len(s3) > 0 and np.all(gN < gO))
    L += ["", f"**P2**: parameter-norm growth (late/early) {NEW} {gN.mean():.2f} vs {OLD} {gO.mean():.2f}; lower on "
          f"{int((gN < gO).sum())}/{len(s3)} seeds -> **{'MET' if P2 else 'NOT MET'}**", ""]
    V["P1"] = dict(met=P1, diff=float(np.mean(x - y)), p=float(p1a), best=best, gap=float(gap),
                   means={a: float(np.mean(list(acc[a].values()))) for a in ARMS})
    V["P2"] = dict(met=P2, growth_new=gN.tolist(), growth_old=gO.tolist())

    # ---- E2 MLP
    MA = [NEW, OLD, "ReLU", "ReLU-ReDo-tuned-w", "ReLU-SnP-w", "ReLU-L2Init-w", "ReLU-CBP-w"]
    V["S1"], s1ok = {}, True
    L += ["## E2 MLP width 1024 (seeds 10-19)", ""]
    for t in ("randlabel_hard", "cifar_randlabel"):
        a2 = {a: {s: r["summary"]["last_acc"] for s, r in load(R / "step2_mlp" / t / a).items()} for a in MA}
        L += [f"### {t}", "", "| arm | n | last_acc mean | diff (DARL-L2Init - arm) | seeds won | p | Holm p |",
              "|---|---|---|---|---|---|---|"]
        ps, rows = [], []
        for a in MA[1:]:
            s2, x2, y2 = paired(a2[NEW], a2[a])
            rows.append((a, len(y2), y2.mean(), np.mean(x2 - y2), int((x2 > y2).sum()), len(s2)))
            ps.append(wilcoxon(x2, y2).pvalue if np.any(x2 != y2) else 1.0)
        L.append(f"| {NEW} | {len(a2[NEW])} | {np.mean(list(a2[NEW].values())):.4f} | - | - | - | - |")
        for (a, n, m, d, w, nn), p, h in zip(rows, ps, holm(np.array(ps))):
            L.append(f"| {a} | {n} | {m:.4f} | {d:+.4f} | {w}/{nn} | {p:.4f} | {h:.4f} |")
        keep = np.mean(list(a2[NEW].values())) >= np.mean(list(a2[OLD].values())) - 0.01
        s1ok &= bool(keep)
        V["S1"][t] = {a: float(np.mean(list(a2[a].values()))) for a in MA}
        L += ["", f"No-break check ({NEW} >= {OLD} - 0.01): {'yes' if keep else 'NO'}", ""]
    V["S1"]["no_break"] = s1ok

    # ---- E3 DQN
    games = ("breakout", "space_invaders")
    norm = {g: np.mean([r["summary"]["final_return"] for r in load(R / "step2_rl4" / g / "ReLU").values()]) for g in games}
    RA = [NEW, OLD, "ReLU", "ReLU-ReDo"]
    sc = {}
    for a in RA:
        per = [{s: r["summary"]["final_return"] / norm[g] for s, r in load(R / "step2_rl16" / g / a).items()} for g in games]
        sc[a] = {s: (per[0][s] + per[1][s]) / 2 for s in set(per[0]) & set(per[1])}
    L += ["## E3 DQN replay ratio 16 (seeds 10-15), normalised by ReLU rr4 on the same seeds", "",
          f"rr4 ReLU raw final return: {', '.join(f'{g} {norm[g]:.2f}' for g in games)}", "",
          "| arm | n | normalised score | sd |", "|---|---|---|---|"]
    for a in RA:
        v = np.array(list(sc[a].values()))
        L.append(f"| {a} | {len(v)} | {v.mean():.3f} | {v.std(ddof=1):.3f} |")
    s4, xn, yo = paired(sc[NEW], sc[OLD])
    pO = wilcoxon(xn, yo, alternative="greater").pvalue
    s5, xr, yr = paired(sc[NEW], sc["ReLU-ReDo"])
    pR = wilcoxon(xr, yr).pvalue
    relu16 = np.mean(list(sc["ReLU"].values()))
    bar = relu16 + 0.5 * (1 - relu16)
    half = bool(xn.mean() >= bar)
    L += ["", f"**S2**: vs {OLD}: diff {np.mean(xn - yo):+.3f}, wins {int((xn > yo).sum())}/{len(s4)}, one-sided p {pO:.4f}; "
          f"vs ReDo: diff {np.mean(xr - yr):+.3f}, wins {int((xr > yr).sum())}/{len(s5)}, two-sided p {pR:.4f}; "
          f"half-recovery bar {bar:.3f}: {'MET' if half else 'NOT MET'} ({xn.mean():.3f})", ""]
    V["S2"] = dict(scores={a: float(np.mean(list(sc[a].values()))) for a in RA}, p_vs_old=float(pO), p_vs_redo=float(pR),
                   bar=float(bar), half_met=half)

    (R / "step2_report.md").write_text("\n".join(L) + "\n")
    json.dump(V, open(R / "step2_verdict.json", "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
