"""Step-3 report: judges Q1, Q2, Q3 and the replication check of proposal/PREREG_STEP3.md.

    .venv/bin/python scripts/step3_report.py
Pooled seeds 10-23 (step2_* folders for 10-15, step3_* for 16-23); seeds 16-23 alone as replication.
Writes results/step3_report.md and results/step3_verdict.json.
"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

R = Path(__file__).resolve().parents[1] / "results"
NEW, OLD = "DARL-L2Init", "DARL-B-tuned"
COMP = ["ReLU", "LReLU-0.3", "ReLU-ReDo-tuned", "ReLU-CBP-tuned", "ReLU-SnP", "ReLU-L2Init"]
GAMES = ("breakout", "space_invaders")


def load(folder):
    out = {}
    for f in sorted(folder.glob("seed_*.json")):
        r = json.load(open(f))
        if r.get("status") == "completed":
            out[int(f.stem.split("_")[1])] = r
    return out


def pool(rel, arm, stage):
    d = {}
    for s in stage:
        d.update(load(R / f"step{s}_{rel}" / arm))
    return d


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


def growth(r):
    d = r["diag"]
    return np.mean([x["param_norm"] for x in d if x["task"] >= 359]) / np.mean([x["param_norm"] for x in d if 9 <= x["task"] <= 49])


def analyse(stages, label, L):
    V = {}
    arms = [NEW, OLD] + COMP
    runs = {a: pool("ci/cimg", a, stages) for a in arms}
    acc = {a: {s: r["summary"]["last_acc"] for s, r in v.items()} for a, v in runs.items()}
    L += [f"## {label}", "", "### Continual ImageNet", "", "| arm | n | last_acc mean | sd |", "|---|---|---|---|"]
    for a in arms:
        x = np.array(list(acc[a].values()))
        L.append(f"| {a} | {len(x)} | {x.mean():.4f} | {x.std(ddof=1):.4f} |")
    rows, ps = [], []
    for a in COMP:
        s, x, y = paired(acc[NEW], acc[a])
        rows.append((a, np.mean(x - y), int((x > y).sum()), len(s)))
        ps.append(wilcoxon(x, y).pvalue)
    hp = holm(ps)
    L += ["", "| competitor | diff (DARL-L2Init - it) | seeds won | two-sided p | Holm p |", "|---|---|---|---|---|"]
    for (a, d, w, n), p, h in zip(rows, ps, hp):
        L.append(f"| {a} | {d:+.4f} | {w}/{n} | {p:.2g} | {h:.2g} |")
    q1 = bool(all(h < 0.05 for h in hp) and all(r[1] > 0 for r in rows))
    s, x, y = paired(acc[NEW], acc[OLD])
    p2 = wilcoxon(x, y, alternative="greater").pvalue
    gn = {a: {sd: growth(r) for sd, r in runs[a].items() if r.get("diag")} for a in (NEW, OLD)}
    sg, gN, gO = paired(gn[NEW], gn[OLD])
    q2 = bool(p2 < 0.05 and len(sg) > 0 and np.all(gN < gO))
    L += ["", f"**Q1** (all Holm p < 0.05, all diffs > 0): **{'MET' if q1 else 'NOT MET'}**", "",
          f"**Q2**: vs {OLD} diff {np.mean(x - y):+.4f}, wins {int((x > y).sum())}/{len(s)}, one-sided p {p2:.2g}; "
          f"weight growth {gN.mean():.2f} vs {gO.mean():.2f}, lower on {int((gN < gO).sum())}/{len(sg)} seeds -> **{'MET' if q2 else 'NOT MET'}**", ""]
    V["ci"] = dict(q1=q1, q2=q2, means={a: float(np.mean(list(acc[a].values()))) for a in arms},
                   diffs={r[0]: float(r[1]) for r in rows}, holm={a: float(h) for a, h in zip(COMP, hp)},
                   diff_old=float(np.mean(x - y)), p_old=float(p2))
    # RL
    norm = {}
    for g in GAMES:
        v = [r["summary"]["final_return"] for r in pool(f"rl4/{g}", "ReLU", stages).values()]
        norm[g] = np.mean(v)
    sc = {}
    for a in [NEW, OLD, "ReLU", "ReLU-ReDo"]:
        per = [{s: r["summary"]["final_return"] / norm[g] for s, r in pool(f"rl16/{g}", a, stages).items()} for g in GAMES]
        sc[a] = {s: (per[0][s] + per[1][s]) / 2 for s in set(per[0]) & set(per[1])}
    L += ["### DQN replay ratio 16 (normalised by ReLU rr4 of the same seed pool)", "", "| arm | n | score | sd |", "|---|---|---|---|"]
    for a in sc:
        v = np.array(list(sc[a].values()))
        L.append(f"| {a} | {len(v)} | {v.mean():.3f} | {v.std(ddof=1):.3f} |")
    res = []
    for a in (OLD, "ReLU-ReDo"):
        s, x, y = paired(sc[NEW], sc[a])
        res.append((a, np.mean(x - y), int((x > y).sum()), len(s), wilcoxon(x, y).pvalue))
    hp = holm([r[4] for r in res])
    relu = np.mean(list(sc["ReLU"].values()))
    bar = relu + 0.5 * (1 - relu)
    q3 = bool(all(h < 0.05 for h in hp) and all(r[1] > 0 for r in res))
    L.append("")
    for (a, d, w, n, p), h in zip(res, hp):
        L.append(f"- vs {a}: diff {d:+.3f}, wins {w}/{n}, two-sided p {p:.2g}, Holm p {h:.2g}")
    L += [f"- half-recovery bar {bar:.3f}: {'met' if np.mean(list(sc[NEW].values())) >= bar else 'not met'}", "",
          f"**Q3**: **{'MET' if q3 else 'NOT MET'}**", ""]
    V["rl"] = dict(q3=q3, scores={a: float(np.mean(list(v.values()))) for a, v in sc.items()},
                   diffs={r[0]: float(r[1]) for r in res}, holm=[float(h) for h in hp], bar=float(bar))
    return V


def main():
    L = ["# Step-3 report", "", "Criteria: proposal/PREREG_STEP3.md (written before the runs). Nothing re-tuned.", ""]
    pooled = analyse((2, 3), "Pooled seeds 10-23 (primary)", L)
    new = analyse((3,), "New seeds 16-23 only (replication)", L)
    s2 = json.load(open(R / "step2_verdict.json"))
    same = all(np.sign(new["ci"]["diffs"][a]) == np.sign(s2["P1"]["means"][NEW] - s2["P1"]["means"][a]) for a in COMP)
    same &= np.sign(new["ci"]["diff_old"]) == np.sign(s2["P1"]["diff"])
    same &= all(np.sign(new["rl"]["diffs"][a]) == np.sign(s2["S2"]["scores"][NEW] - s2["S2"]["scores"][a]) for a in (OLD, "ReLU-ReDo"))
    L += [f"## Replication check (signs on seeds 16-23 match step 2): **{'YES' if same else 'NO'}**", ""]
    (R / "step3_report.md").write_text("\n".join(L) + "\n")
    json.dump({"pooled": pooled, "new": new, "replicates": bool(same)}, open(R / "step3_verdict.json", "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
