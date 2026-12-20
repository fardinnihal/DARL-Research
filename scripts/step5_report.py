"""Step-5 report: judges H1, H1b, H2 and H3 of proposal/PREREG_STEP5.md.

    .venv/bin/python scripts/step5_report.py
Writes results/step5_report.md and results/step5_verdict.json.
"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

R = Path(__file__).resolve().parents[1] / "results"
NEW, OLD = "DARL-L2Init", "DARL-B-tuned"
MV8 = [NEW, OLD, "ReLU", "LReLU-0.3", "ReLU-ReDo-tuned", "ReLU-CBP-tuned", "ReLU-SnP", "ReLU-L2Init"]
COMBOS = {OLD: NEW, "LReLU-0.3": "LReLU-0.3-L2Init", "ReLU-ReDo-tuned": "ReLU-ReDo-L2Init"}
GAMES = ("breakout", "space_invaders", "asterix", "freeway", "seaquest")
SEEDS = set(range(10, 20))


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


def test(a, b):
    s = sorted(set(a) & set(b))
    x, y = np.array([a[k] for k in s]), np.array([b[k] for k in s])
    return dict(diff=float(np.mean(x - y)), won=int((x > y).sum()), n=len(s), p=float(wilcoxon(x, y).pvalue))


def rows(L, label, tests, use_holm=True):
    hp = holm([t["p"] for t in tests.values()]) if use_holm else [t["p"] for t in tests.values()]
    L += ["", f"| comparison | diff | seeds won | two-sided p | Holm p |", "|---|---|---|---|---|"]
    for (k, t), h in zip(tests.items(), hp):
        t["holm"] = float(h)
        L.append(f"| {k} | {t['diff']:+.4f} | {t['won']}/{t['n']} | {t['p']:.2g} | {h:.2g} |")
    return all(t["holm"] < 0.05 and t["diff"] > 0 for t in tests.values()), sum(t["holm"] < 0.05 and t["diff"] > 0 for t in tests.values())


def acc_table(L, runs):
    L += ["| arm | n | first_acc | last_acc | sd | drop |", "|---|---|---|---|---|---|"]
    out = {}
    for a, v in runs.items():
        f = np.array([r["summary"]["first_acc"] for r in v.values()])
        x = np.array([r["summary"]["last_acc"] for r in v.values()])
        L.append(f"| {a} | {len(x)} | {f.mean():.4f} | {x.mean():.4f} | {x.std(ddof=1):.4f} | {np.mean(f - x):+.4f} |")
        out[a] = dict(n=len(x), first=float(f.mean()), last=float(x.mean()))
    return out


def main():
    L = ["# Step-5 report", "", "Criteria: proposal/PREREG_STEP5.md (written before the runs). Nothing re-tuned.", ""]
    V = {}
    new = {a: load(R / "step5_mvtec/mvtec" / a) for a in MV8 + list(COMBOS.values())[1:]}
    old = {a: load(R / "step4_mvtec/mvtec" / a) for a in MV8}

    # C1 / H1: new seeds 20-29 only
    s20 = {a: {s: r for s, r in new[a].items() if s >= 20} for a in MV8}
    L += ["## C1: MVTec AD, new seeds 20-29 (confirmatory)", ""]
    m = acc_table(L, s20)
    drop = m["ReLU"]["first"] - m["ReLU"]["last"]
    gate = drop >= 0.05
    acc20 = {a: {s: r["summary"]["last_acc"] for s, r in v.items()} for a, v in s20.items()}
    t = test(acc20[NEW], acc20[OLD])
    h1 = bool(gate and t["p"] < 0.05 and t["diff"] > 0)
    L += ["", f"Gate (ReLU drop >= 0.05): {drop:+.4f} -> **{'PASSED' if gate else 'FAILED'}**", "",
          f"**H1** DARL-L2Init vs DARL-B-tuned on seeds 20-29: diff {t['diff']:+.4f}, wins {t['won']}/{t['n']}, "
          f"two-sided p {t['p']:.2g} -> **{'MET' if h1 else 'NOT MET'}**", ""]
    V["H1"] = dict(met=h1, gate=bool(gate), relu_drop=float(drop), means=m, test=t)

    # H1b: pooled 10-29
    pool = {a: {**{s: r["summary"]["last_acc"] for s, r in old[a].items()},
                **{s: r["summary"]["last_acc"] for s, r in new[a].items() if s >= 20}} for a in MV8}
    L += ["## H1b: pooled seeds 10-29 (secondary)", "", "| arm | n | last_acc |", "|---|---|---|"]
    for a in MV8:
        L.append(f"| {a} | {len(pool[a])} | {np.mean(list(pool[a].values())):.4f} |")
    tests = {f"{NEW} vs {a}": test(pool[NEW], pool[a]) for a in MV8[1:]}
    h1b, k = rows(L, "", tests)
    L += ["", f"**H1b** (all 7 Holm p < 0.05): **{'MET' if h1b else 'NOT MET'}** ({k}/7)", ""]
    V["H1b"] = dict(met=bool(h1b), n_met=int(k), means={a: float(np.mean(list(v.values()))) for a, v in pool.items()}, tests=tests)

    # C2 / H2: two-cause rule on MVTec, seeds 10-29
    for c in list(COMBOS.values())[1:]:
        pool[c] = {s: r["summary"]["last_acc"] for s, r in new[c].items()}
    L += ["## C2: two-cause rule on MVTec AD (seeds 10-29)", "", "| arm | n | last_acc |", "|---|---|---|"]
    for a in list(COMBOS.values())[1:]:
        L.append(f"| {a} | {len(pool[a])} | {np.mean(list(pool[a].values())):.4f} |")
    tests = {}
    for x, xc in COMBOS.items():
        tests[f"{xc} vs {x}"] = test(pool[xc], pool[x])
        tests[f"{xc} vs ReLU-L2Init"] = test(pool[xc], pool["ReLU-L2Init"])
    h2, k = rows(L, "", tests)
    L += ["", f"**H2** (all 6 Holm p < 0.05): **{'MET' if h2 else 'NOT MET'}** ({k}/6)", ""]
    V["H2"] = dict(met=bool(h2), n_met=int(k), means={a: float(np.mean(list(pool[a].values()))) for a in COMBOS.values()}, tests=tests)

    # C3 / H3: RL
    def rl(g, arm, rr):
        src = [f"step2_rl{rr}", f"step3_rl{rr}"] if g in ("breakout", "space_invaders") else [f"step4_rl{rr}"]
        if arm.startswith("LReLU"):
            src = ["step5_rl16"]
        d = {}
        for s in src:
            d.update({k: r["summary"]["final_return"] for k, r in load(R / s / g / arm).items() if k in SEEDS})
        return d
    norm = {g: float(np.mean(list(rl(g, "ReLU", 4).values()))) for g in GAMES}
    arms = ["LReLU-0.3-L2Init", "LReLU-0.3", NEW, OLD, "ReLU", "ReLU-ReDo"]
    raw = {a: {g: rl(g, a, 16) for g in GAMES} for a in arms}
    L += ["## C3: two-cause rule in RL (DQN rr16, seeds 10-19, 5 games)", "",
          "| arm | " + " | ".join(GAMES) + " | mean normalised |", "|---|" + "---|" * (len(GAMES) + 1)]
    sc = {}
    for a in arms:
        seeds = set.intersection(*[set(raw[a][g]) for g in GAMES])
        sc[a] = {s: float(np.mean([raw[a][g][s] / norm[g] for g in GAMES])) for s in seeds}
        L.append(f"| {a} | " + " | ".join(f"{np.mean(list(raw[a][g].values())) / norm[g]:.3f}" for g in GAMES)
                 + f" | {np.mean(list(sc[a].values())):.3f} (n={len(seeds)}) |")
    t = test(sc["LReLU-0.3-L2Init"], sc["LReLU-0.3"])
    h3 = bool(t["p"] < 0.05 and t["diff"] > 0)
    t2 = test(sc[NEW], sc["LReLU-0.3-L2Init"])
    L += ["", f"**H3** LReLU-0.3-L2Init vs LReLU-0.3: diff {t['diff']:+.3f}, wins {t['won']}/{t['n']}, p {t['p']:.2g} "
          f"-> **{'MET' if h3 else 'NOT MET'}**", "",
          f"Reported: DARL-L2Init vs LReLU-0.3-L2Init: diff {t2['diff']:+.3f}, wins {t2['won']}/{t2['n']}, p {t2['p']:.2g}", ""]
    V["H3"] = dict(met=h3, test=t, darl_vs_lrelu_l2=t2, scores={a: float(np.mean(list(v.values()))) for a, v in sc.items()},
                   per_game={a: {g: float(np.mean(list(raw[a][g].values())) / norm[g]) for g in GAMES} for a in arms})

    (R / "step5_report.md").write_text("\n".join(L) + "\n")
    json.dump(V, open(R / "step5_verdict.json", "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
