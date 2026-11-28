"""Re-tests of H2, H4, H5 with the proposal's own decision criteria (Table: pre-registered hypotheses).

    python scripts/hypotheses_report.py
Writes results/hypotheses_report.md. Criteria were written into this script before the runs finished:
  H4  sparsity after DARL-anneal within 5 points of ReLU (|diff| <= 0.05) while dead units are
      significantly fewer than ReLU; refuted if sparsity drops to the LeakyReLU level (0).
  H2  (Tier C) DARL beats the slope-matched, frozen and shuffled controls on the task metric
      (last-task accuracy), paired Wilcoxon, Holm over the three controls, p < 0.05.
  H5  the DARL-minus-ReLU effect (paired by seed) is smaller with LayerNorm than without:
      Wilcoxon on per-seed (effect_noLN - effect_LN) > 0, p < 0.05.
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
from darl_study.tier_a.stats import holm, paired_test  # noqa: E402
from paper_tables import SETTINGS, load_a, load_c  # noqa: E402

RES = REPO / "results"
out = ["# Hypothesis re-tests (H2, H4, H5)", "",
       "Criteria fixed before the runs finished; see the docstring of scripts/hypotheses_report.py.", ""]


def pt(a, b):
    return paired_test(list(a), list(b), False)


# ------------------------------------------------------------------ H4
A = load_a("anneal")
if A:
    out += ["## H4: sparsity after DARL-anneal (Tier A, seeds 100-149, 2000 + 200 anneal epochs)", "",
            "| setting | arm | n | sparsity (exact zeros) | live-unit sparsity | dead | median MSE | "
            "sparsity before anneal | MSE before anneal | |Δ sparsity vs ReLU| | dead vs ReLU p | verdict |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in SETTINGS:
        d = A.get(s, {})
        if "ReLU-He" not in d:
            continue
        relu = d["ReLU-He"]
        sp_relu = np.mean([v["sparsity"] for v in relu.values()])
        for arm in ["ReLU-He", "LReLU-0.01", "DARL-B", "DARL-B-tuned", "Noise-0.05"]:
            if arm not in d:
                continue
            r = d[arm]
            sp = np.mean([v["sparsity"] for v in r.values()])
            ls = np.mean([v["live_sparsity"] for v in r.values() if v.get("live_sparsity") is not None])
            dead = np.mean([v["dead_frac"] for v in r.values()])
            mse = np.median([v["test_mse"] for v in r.values()])
            pre = [json.loads(f.read_text()).get("pre_anneal") for f in (RES / "tier_a/anneal" / s / arm).glob("*.json")]
            pre = [p for p in pre if p]
            sp_pre = f"{np.mean([p['sparsity'] for p in pre]):.3f}" if pre else "–"
            mse_pre = f"{np.median([p['test_mse'] for p in pre]):.1e}" if pre else "–"
            verdict, pdead = "", "–"
            if arm.startswith(("DARL", "Noise")):
                common = sorted(set(r) & set(relu))
                t = pt([relu[k]["dead_frac"] for k in common], [r[k]["dead_frac"] for k in common])
                pdead = f"{t['p']:.1e}"
                fewer_dead = t["p"] < 0.05 and dead < np.mean([relu[k]["dead_frac"] for k in common])
                verdict = "SUPPORTED" if (abs(sp - sp_relu) <= 0.05 and fewer_dead) else (
                    "REFUTED (LeakyReLU level)" if sp < 0.01 else "NOT SUPPORTED")
            out.append(f"| {s} | {arm} | {len(r)} | {sp:.3f} | {ls:.3f} | {dead:.3f} | {mse:.1e} | {sp_pre} | "
                       f"{mse_pre} | {abs(sp - sp_relu):.3f} | {pdead} | {verdict} |")
    out.append("")

# ------------------------------------------------------------------ H2 (Tier C)
C = load_c(RES / "tier_c")
H2 = load_c(RES / "tier_c_h2")
if H2:
    out += ["## H2: placement vs causal controls in continual learning (Tier C, 10 seeds)", "",
            "Δ = DARL − control in last-task accuracy; Holm over the three controls.", "",
            "| task | DARL | DARL acc | control | control acc | Δ | p (Holm) | DARL better? |", "|---|---|---|---|---|---|---|---|"]
    for task in ("randlabel_hard", "cifar_randlabel"):
        for src, suf, shuf in (("DARL-B", "", "Shuffle"), ("DARL-B-tuned", "-tuned", "Shuffle-tuned")):
            ref = H2.get(task, {}).get(src)
            if not ref:
                continue
            # check the recorded re-run reproduces the original run
            orig = C.get(task, {}).get(src, {})
            same = all(abs(orig[k]["last_acc"] - ref[k]["last_acc"]) < 1e-9 for k in ref if k in orig)
            ctl = {"slope-matched": H2[task].get(f"Ctl-slope_matched{suf}"), "frozen": H2[task].get(f"Ctl-frozen{suf}"),
                   "shuffled": C.get(task, {}).get(shuf)}
            rows, ps = [], []
            for name, c in ctl.items():
                if not c:
                    continue
                k = sorted(set(ref) & set(c))
                t = pt([ref[i]["last_acc"] for i in k], [c[i]["last_acc"] for i in k])
                rows.append((name, np.mean([c[i]["last_acc"] for i in k]), np.mean([ref[i]["last_acc"] for i in k]), t))
                ps.append(t["p"])
            all_better = True
            for (name, cm, rm, t), ph in zip(rows, holm(ps)):
                better = ph < 0.05 and rm > cm
                all_better &= better
                out.append(f"| {task} | {src}{'' if same else ' (re-run differs!)'} | {rm:.3f} | {name} | {cm:.3f} | "
                           f"{rm - cm:+.3f} | {ph:.3f} | {'yes' if better else 'no'} |")
            out.append(f"| | **{src}: H2 {'SUPPORTED' if all_better and len(rows) == 3 else 'NOT SUPPORTED'}** | | | | | | |")
    out.append("")

# ------------------------------------------------------------------ H5
H5 = load_c(RES / "tier_c_h5")
if H5:
    out += ["## H5: does LayerNorm shrink DARL's effect? (Tier C, 10 seeds)", "",
            "effect = DARL − ReLU in last-task accuracy, paired by seed.", "",
            "| task | DARL arm | effect, no norm | effect, LayerNorm | shrink (no norm − LN) | p | verdict |",
            "|---|---|---|---|---|---|---|"]
    for task in H5:
        for arm in ("DARL-B", "DARL-B-tuned"):
            try:
                a0, r0, a1, r1 = C[task][arm], C[task]["ReLU"], H5[task][arm], H5[task]["ReLU"]
            except KeyError:
                continue
            k = sorted(set(a0) & set(r0) & set(a1) & set(r1))
            e0 = np.array([a0[i]["last_acc"] - r0[i]["last_acc"] for i in k])
            e1 = np.array([a1[i]["last_acc"] - r1[i]["last_acc"] for i in k])
            t = pt(e0, e1)
            v = "SUPPORTED" if (t["p"] < 0.05 and e0.mean() > e1.mean()) else "NOT SUPPORTED"
            out.append(f"| {task} | {arm} | {e0.mean():+.3f} | {e1.mean():+.3f} | {(e0 - e1).mean():+.3f} | {t['p']:.3f} | {v} |")
    out += ["", "Full LayerNorm results (last-task accuracy, mean over seeds; dead fraction):", "",
            "| task | arm | no norm | LayerNorm |", "|---|---|---|---|"]
    for task in H5:
        for arm in H5[task]:
            n0 = C.get(task, {}).get(arm)
            f = lambda d: f"{np.mean([v['last_acc'] for v in d.values()]):.3f} ({np.mean([v['final_dead_frac'] for v in d.values()]):.2f})"
            out.append(f"| {task} | {arm} | {f(n0) if n0 else '–'} | {f(H5[task][arm])} |")

(RES / "hypotheses_report.md").write_text("\n".join(out) + "\n")
print("\n".join(out))
