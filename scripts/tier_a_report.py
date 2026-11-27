"""Tier A report: main table per setting, paired tests vs DARL-B, gate, H1/H2.

    python scripts/tier_a_report.py --config configs/tier_a/main.json
Writes <results>/summary.json and <results>/report.md.
"""
import argparse
import json
import math

from darl_study.tier_a.runner import exp_root, load
from darl_study.tier_a import stats as S


def f(v, fmt=".3f"):
    return "–" if v is None or (isinstance(v, float) and math.isnan(v)) else format(v, fmt)


def ci(m, fmt=".3f"):
    return f"{f(m['mean'], fmt)} [{f(m['ci95'][0], fmt)}, {f(m['ci95'][1], fmt)}]"


def p(v):
    return "–" if v is None else ("<0.001" if v < 0.001 else f"{v:.3f}")


ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--ref", default="DARL-B")
a = ap.parse_args()
exp = load(a.config)
root = exp_root(exp)
res = S.load_results(root)
order = [x["name"] for x in exp["arms"]]
out = {"experiment": exp["name"], "settings": {}}
for st in exp["settings"]:
    runs = res.get(st["name"], {})
    arms = {k: S.arm_summary(runs[k]) for k in order if k in runs}
    out["settings"][st["name"]] = {"setting": st, "arms": arms,
                                   "compare": S.compare({k: runs[k] for k in order if k in runs}, a.ref)}
s1 = exp["settings"][0]["name"]
out["gate"] = S.gate(res, s1)
out["hypotheses"] = S.hypotheses(out["settings"], ref=a.ref)
(root / "summary.json").write_text(json.dumps(out, indent=2))

L = [f"# Tier A report — experiment `{exp['name']}`", "",
     f"Seeds {exp['seeds']['start']}–{exp['seeds']['start'] + exp['seeds']['count'] - 1}. "
     "All metrics on the held-out test set at the end of training. Means with 95% bootstrap CIs. "
     f"p-values: paired two-sided test against **{a.ref}**, Holm-corrected within setting and metric.", ""]
g = out["gate"]
L += ["## Replication gate (Lu et al. 2020, setting " + s1 + ")", "",
      "| Arm | collapsed | rate | exact 95% CI | Lu et al. | pass |", "|---|---|---|---|---|---|"]
for k in ("ReLU-He", "ReLU-RAI"):
    v = g[k]
    L.append(f"| {k} | {v['collapsed']}/{v['n']} | {f(v['rate'])} | [{f(v['ci95'][0])}, {f(v['ci95'][1])}] | {v['lu']} | {'✅' if v['pass'] else '❌'} |")
L += ["", f"**Gate {'PASSED' if g['pass'] else 'FAILED'}.**", ""]
h = out["hypotheses"]
L += ["## Hypotheses (Tier A)", "",
      f"- **H1** ({h['H1']['rule']}): **{h['H1']['verdict']}** — significant in {h['H1']['settings_significant']} of {len(h['H1']['rows'])} settings.",
      f"- **H2** ({h['H2']['rule']}): **{h['H2']['verdict']}** — all three controls beaten in {h['H2']['settings_all_controls_beaten']} of {len(h['H2']['rows'])} settings.",
      "- H3 (plasticity), H4 (sparsity after DARL-anneal), H5 (normalisation) need Tiers B–D and are not tested here.", ""]
for name, sd in out["settings"].items():
    st = sd["setting"]
    L += [f"## {name}: target {st['target']}, {st['n_layers']} layers, width {st['width']}", "",
          "| Arm | done | dead-unit frac | dormant τ=.025 | test MSE | collapse | success | revival (pooled) | p dead | p MSE | p collapse |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    cmp = sd["compare"]
    for arm, s in sd["arms"].items():
        pd, pm, pc = (cmp[m].get(arm, {}).get("p_holm") for m in ("dead_frac", "test_mse", "collapsed"))
        L.append(f"| {'**' + arm + '**' if arm == a.ref else arm} | {s['completed']}/{s['n']} | {ci(s['dead_frac'])} | "
                 f"{ci(s['dormant_025'])} | {ci(s['test_mse'], '.2e')} | {ci(s['collapsed'], '.2f')} | "
                 f"{f(s['success']['mean'], '.2f')} | {f(s['revival_rate']['pooled'])} | {p(pd)} | {p(pm)} | {p(pc)} |")
    L += [""]
    darl = sd["arms"].get(a.ref, {})
    if "alpha_time_mean" in darl:
        L += [f"{a.ref}: mean slope over training {darl['alpha_time_mean']:.4f}; largest per-step slope change "
              f"{darl['prop2_max_dalpha']:.2e} vs Proposition 2 bound {darl['prop2_bound']:.2e} "
              f"({'within' if darl['prop2_max_dalpha'] <= darl['prop2_bound'] + 1e-9 else 'VIOLATES'} bound).", ""]
    L += ["Causal controls (H2):", "", "| Control | Δ dead vs DARL-B | p | Δ MSE vs DARL-B | p | beaten |", "|---|---|---|---|---|---|"]
    for c, r in h["H2"]["rows"][name]["controls"].items():
        if r is None:
            L.append(f"| {c} | – | – | – | – | – |")
            continue
        L.append(f"| {c} | {cmp['dead_frac'][c]['mean_diff']:+.3f} | {p(r['death']['p_holm'])} | "
                 f"{cmp['test_mse'][c]['mean_diff']:+.2e} | {p(r['task']['p_holm'])} | {'yes' if r['beaten'] else 'no'} |")
    L += [""]
(root / "report.md").write_text("\n".join(L))
print("\n".join(L))
