"""Generate the LaTeX tables of paper/darl_paper.tex from the result files.

    python scripts/paper_tables.py
Every number in the tables comes from results/ (no hand-typed values).
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from darl_study.tier_a.stats import holm, paired_test  # noqa: E402

OUT = REPO / "paper" / "tables"
RES = REPO / "results"
SETTINGS = ["S1-abs-L10-W2", "S2-abs-L20-W4", "S3-abs2d-L20-W4"]


def load_a(exp):
    data = {}
    for f in (RES / "tier_a" / exp).glob("*/*/seed_*.json"):
        r = json.loads(f.read_text())
        if r.get("status") == "completed":
            data.setdefault(f.parts[-3], {}).setdefault(f.parts[-2], {})[r["spec"]["seed"]] = r["final"]
    return data


def sig(ref, other, metric, arms_tested, all_tests):
    return all_tests.get((other, metric))


def tests_vs(data_s, ref, arms, metrics):
    out = {}
    if ref not in data_s:
        return out
    for m in metrics:
        keys, ps = [], []
        for a in arms:
            if a == ref or a not in data_s:
                continue
            common = sorted(set(data_s[a]) & set(data_s[ref]))
            if len(common) < 3:
                continue
            t = paired_test([data_s[ref][k][m] for k in common], [data_s[a][k][m] for k in common], False)
            keys.append(a)
            ps.append(t)
        for a, t, p in zip(keys, ps, holm([t["p"] for t in ps])):
            t["p_holm"] = p
            out[(a, m)] = t
    return out


def mark(t, better_low=True):
    """dagger: significantly better than reference; asterisk: significantly worse."""
    if t is None or t["p_holm"] >= 0.05:
        return ""
    lower = t["mean_diff"] < 0
    return r"$^{\dagger}$" if lower == better_low else r"$^{*}$"


def tier_a_main():
    d = load_a("main")
    arms = ["ReLU-He", "ReLU-RAI", "LReLU-0.01", "LReLU-tuned", "PReLU", "RReLU", "ELU", "GELU", "SiLU",
            "SmoothLeaky", "ReLU-ReDo", "DARL-B", "DARL-S", "DARL-B-RAI",
            "Ctl-SlopeMatched", "Ctl-Frozen", "Ctl-Shuffle"]
    names = {"Ctl-SlopeMatched": "Control: slope-matched", "Ctl-Frozen": "Control: frozen",
             "Ctl-Shuffle": "Control: shuffled", "DARL-B": r"\textbf{DARL-B}"}
    tests = {s: tests_vs(d[s], "DARL-B", arms, ["dead_frac", "test_mse"]) for s in SETTINGS}
    lines = [r"\begin{table}[t]\centering\footnotesize\setlength{\tabcolsep}{4pt}",
             r"\caption{Tier A (50 seeds per arm). Dead-unit fraction, median test MSE and collapse rate at the end of "
             r"training. $^{\dagger}$/$^{*}$: significantly lower/higher than DARL-B (paired Wilcoxon, Holm-corrected, "
             r"$p<0.05$).}\label{tab:tierA}",
             r"\begin{tabular}{l" + "ccc" * 3 + "}", r"\toprule",
             r" & \multicolumn{3}{c}{S1: $|x|$, 10$\times$2} & \multicolumn{3}{c}{S2: $|x|$, 20$\times$4} & "
             r"\multicolumn{3}{c}{S3: 2-D, 20$\times$4}\\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
             r"Arm" + r" & dead & MSE & coll." * 3 + r"\\", r"\midrule"]
    for a in arms:
        cells = []
        for s in SETTINGS:
            r = list(d[s][a].values())
            dead = np.mean([x["dead_frac"] for x in r])
            mse = np.median([x["test_mse"] for x in r])
            col = np.mean([x["collapsed"] for x in r])
            t = tests[s]
            cells += [f"{dead:.3f}" + mark(t.get((a, "dead_frac"))),
                      f"{mse:.1e}".replace("e-0", "e-") + mark(t.get((a, "test_mse"))), f"{col:.0%}".replace("%", r"\%")]
        lines.append(names.get(a, a) + " & " + " & ".join(cells) + r"\\")
        if a in ("ReLU-ReDo", "DARL-B-RAI"):
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT / "tier_a_main.tex").write_text("\n".join(lines) + "\n")


def load_c(root):
    data = {}
    for f in root.glob("*/*/seed_*.json"):
        r = json.loads(f.read_text())
        if r.get("status") == "completed":
            data.setdefault(f.parts[-3], {}).setdefault(f.parts[-2], {})[r["spec"]["seed"]] = r["summary"]
    return data


def tier_c():
    d = load_c(RES / "tier_c")
    tasks = [("permuted", "Permuted MNIST"), ("randlabel", "Rand.\\ labels"), ("randlabel_hard", "Rand.\\ labels (hard)"),
             ("cifar_randlabel", "CIFAR rand.\\ labels"), ("cifar_labelperm", "CIFAR label perm.")]
    tasks = [t for t in tasks if t[0] in d]
    arms = ["ReLU", "LReLU-0.01", "LReLU-0.3", "PReLU", "RReLU", "GELU", "ReLU-ReDo", "DARL-B", "DARL-B-tuned",
            "DARL-N-tuned", "Shuffle-tuned", "Random-iid", "Inverse"]
    ref = "DARL-B-tuned"
    tests = {t: tests_vs(d[t], ref, [a for a in arms if a in d[t]], ["last_acc"]) for t, _ in tasks}
    names = {"DARL-B-tuned": r"\textbf{DARL-tuned}", "DARL-N-tuned": "Noisy-DARL-tuned",
             "Shuffle-tuned": "Control: shuffled (tuned)", "Random-iid": "Control: random", "Inverse": "Control: inverse"}
    lines = [r"\begin{table}[t]\centering\scriptsize\setlength{\tabcolsep}{3pt}",
             r"\caption{Tier C: accuracy on the last 10\% of tasks (mean over 10 seeds; dead-unit fraction at the end "
             r"in parentheses). $^{\dagger}$/$^{*}$: significantly higher/lower than DARL-tuned (paired Wilcoxon, "
             r"Holm-corrected, $p<0.05$). -- : not run.}\label{tab:tierC}",
             r"\begin{tabular}{l" + "c" * len(tasks) + "}", r"\toprule",
             "Arm & " + " & ".join(n for _, n in tasks) + r"\\", r"\midrule"]
    for a in arms:
        cells = []
        for t, _ in tasks:
            if a not in d[t]:
                cells.append("--")
                continue
            r = list(d[t][a].values())
            acc = np.mean([x["last_acc"] for x in r])
            dead = np.mean([x["final_dead_frac"] for x in r])
            cells.append(f"{acc:.3f}" + mark(tests[t].get((a, "last_acc")), better_low=False) + f" ({dead:.2f})")
        lines.append(names.get(a, a) + " & " + " & ".join(cells) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT / "tier_c.tex").write_text("\n".join(lines) + "\n")


def mechanism():
    d = load_a("mechanism")
    arms = ["ReLU-He", "RReLU", "ReLU-ReDo", "DARL-B", "Shuffle-k1", "Shuffle-k10", "Shuffle-k100", "Shuffle-k1000",
            "Inverse", "Random-fixed", "Random-iid", "Noise-0.05", "Noise-0.1", "DARL-B-tuned"]
    names = {"DARL-B": r"\textbf{DARL-B}", "Shuffle-k1": "Shuffled, $k=1$", "Shuffle-k10": "Shuffled, $k=10$",
             "Shuffle-k100": "Shuffled, $k=100$", "Shuffle-k1000": "Shuffled, $k=1000$", "Inverse": "Inverse",
             "Random-fixed": "Random, fixed per unit", "Random-iid": "Random, i.i.d.~per step",
             "Noise-0.05": r"Noisy-DARL, $\sigma=0.05$", "Noise-0.1": r"Noisy-DARL, $\sigma=0.1$",
             "DARL-B-tuned": "DARL-tuned"}
    tests = {s: tests_vs(d[s], "DARL-B", arms, ["dead_frac"]) for s in SETTINGS}
    lines = [r"\begin{table}[t]\centering\scriptsize\setlength{\tabcolsep}{3pt}",
             r"\caption{Mechanism study (fresh seeds 100--149, 50 per arm). Dead-unit fraction, mean slope on dead "
             r"($\bar\alpha_{\mathrm{d}}$) and live ($\bar\alpha_{\mathrm{l}}$) units, and success rate (test MSE "
             r"$<10^{-3}$). $k$: steps between reshuffles of DARL's slopes across units. $^{\dagger}$/$^{*}$: "
             r"significantly fewer/more dead units than DARL-B (paired Wilcoxon, Holm, $p<0.05$).}\label{tab:mech}",
             r"\begin{tabular}{l" + "cccc" * 2 + "cc}", r"\toprule",
             r" & \multicolumn{4}{c}{S1: $|x|$, 10$\times$2} & \multicolumn{4}{c}{S2: $|x|$, 20$\times$4} & "
             r"\multicolumn{2}{c}{S3: 2-D}\\",
             r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(lr){10-11}",
             r"Arm" + r" & dead & $\bar\alpha_{\mathrm{d}}$ & $\bar\alpha_{\mathrm{l}}$ & succ." * 2 + r" & dead & succ.\\",
             r"\midrule"]
    def nz(v):
        v = [x for x in v if x is not None and x == x]
        return f"{np.mean(v):.3f}" if v else "--"
    for a in arms:
        cells = []
        for i, s in enumerate(SETTINGS):
            r = list(d[s][a].values())
            dead = f"{np.mean([x['dead_frac'] for x in r]):.3f}" + mark(tests[s].get((a, "dead_frac")))
            succ = f"{np.mean([x['success'] for x in r]):.0%}".replace("%", r"\%")
            if i < 2:
                cells += [dead, nz([x.get("dead_alpha_mean") for x in r]), nz([x.get("alive_alpha_mean") for x in r]), succ]
            else:
                cells += [dead, succ]
        lines.append(names.get(a, a) + " & " + " & ".join(cells) + r"\\")
        if a in ("ReLU-ReDo", "Shuffle-k1000", "Random-iid"):
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT / "mechanism.tex").write_text("\n".join(lines) + "\n")


def baselines():
    """B1/B2/B4/A2 (proposal/PREREG_BASELINES.md): tuned baselines at width 256 and 1024."""
    T = [("randlabel_hard", "tier_c"), ("cifar_randlabel", "tier_c"),
         ("randlabel_hard", "tier_c_w1024"), ("cifar_randlabel", "tier_c_w1024")]
    rows = [("ReLU", "ReLU"), ("LReLU-0.3", "LeakyReLU 0.3"), ("ReLU-ReDo", "ReDo (default)"),
            ("ReLU-ReDo-tuned", "ReDo (tuned)"), ("ReLU-CBP-tuned", "Continual backprop (tuned)"),
            ("ReLU-SnP", "Shrink \\& Perturb (tuned)"), ("ReLU-SnP-ext", "Shrink \\& Perturb (ext.\\ grid)"),
            ("ReLU-L2Init", "L2-init (tuned)"), ("CReLU", "CReLU"),
            ("ReLU-ReDo-tuned-w", "ReDo (re-tuned at 1024)"), ("ReLU-CBP-w", "Cont.\\ backprop (re-tuned at 1024)"),
            ("ReLU-SnP-w", "Shrink \\& Perturb (re-tuned at 1024)"), ("ReLU-L2Init-w", "L2-init (re-tuned at 1024)"),
            ("DARL-B-tuned", "\\textbf{DARL-tuned}")]
    data = {(t, r): load_c(RES / r).get(t, {}) for t, r in T}
    ref = "DARL-B-tuned"
    tests = {k: tests_vs(v, ref, [a for a, _ in rows if a in v], ["last_acc"]) for k, v in data.items()}
    pm = load_c(RES / "tier_c_crelu_pm")
    lines = [r"\begin{table}[t]\centering\footnotesize\setlength{\tabcolsep}{4pt}",
             r"\caption{Stronger baselines and width. Accuracy on the last 10\% of tasks, mean over 10 seeds (seeds "
             r"0--9). Baseline hyperparameters were selected on held-out seeds 100--102 (width 256, or width 1024 for "
             r"the re-tuned rows); DARL-tuned was selected on Tier A only. $^{\dagger}$/$^{*}$: significantly "
             r"higher/lower than DARL-tuned in that column (paired Wilcoxon, Holm-corrected over the rows of the column, "
             r"$p<0.05$). --: not run.}\label{tab:baselines}",
             r"\begin{tabular}{lcccc}", r"\toprule",
             r" & \multicolumn{2}{c}{Width 256} & \multicolumn{2}{c}{Width 1024}\\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
             r"Method & MNIST hard & CIFAR & MNIST hard & CIFAR\\", r"\midrule"]
    for a, name in rows:
        cells = []
        for k in T:
            v = data[k].get(a)
            if not v:
                cells.append("--")
                continue
            cells.append(f"{np.mean([x['last_acc'] for x in v.values()]):.3f}"
                         + mark(tests[k].get((a, "last_acc")), better_low=False))
        if all(c == "--" for c in cells):
            continue
        lines.append(name + " & " + " & ".join(cells) + r"\\")
        if a == "CReLU" and pm:
            c = [f"{np.mean([x['last_acc'] for x in pm[t]['CReLU'].values()]):.3f}" if t in pm else "--"
                 for t in ("randlabel_hard", "cifar_randlabel")]
            lines.append(r"CReLU, parameter-matched$^{\ddagger}$ & " + " & ".join(c) + r" & -- & --\\")
    lines += [r"\bottomrule", r"\multicolumn{5}{l}{\scriptsize $^{\ddagger}$Exploratory (decided after seeing "
              r"the width-256 results); not included in the tests.}", r"\end{tabular}", r"\end{table}"]
    (OUT / "baselines.tex").write_text("\n".join(lines) + "\n")


def tier_b():
    root = RES / "tier_b_final"
    data = {}
    for f in root.glob("*/*/seed_*.json"):
        r = json.loads(f.read_text())
        if r.get("status") == "completed":
            data.setdefault(f.parts[-3], {}).setdefault(f.parts[-2], []).append(r)
    arms = ["ReLU", "LReLU-0.01", "PReLU", "RReLU", "GELU", "ReLU-ReDo", "DARL-B", "DARL-B-tuned", "DARL-N",
            "Shuffle", "Random-iid"]
    tasks = [t for t in ("plain", "bn") if t in data]
    lines = [r"\begin{table}[t]\centering\footnotesize",
             r"\caption{Tier B: CIFAR-10, 13-layer CNN, 20 epochs. Test accuracy, mean $\pm$ s.d.\ over seeds "
             r"(10 seeds for the main arms, 5 for GELU, RReLU and the controls, 2 for the remaining BatchNorm arms; "
             r"the number is given in brackets). No arm has dead channels at the end of training.}\label{tab:tierB}",
             r"\begin{tabular}{l" + "c" * len(tasks) + "}", r"\toprule",
             "Arm & " + " & ".join({"plain": "Plain", "bn": "BatchNorm"}[t] for t in tasks) + r"\\", r"\midrule"]
    def key(r):
        return r.get("final", r.get("summary", {}))
    for a in arms:
        cells = []
        for t in tasks:
            v = [key(r)["test_acc"] for r in data[t].get(a, [])]
            cells.append(f"{np.mean(v):.3f} $\\pm$ {np.std(v, ddof=1):.3f} [{len(v)}]" if len(v) > 1 else "--")
        lines.append({"DARL-B": r"\textbf{DARL-B}", "DARL-B-tuned": "DARL-tuned", "DARL-N": "Noisy-DARL",
                      "Shuffle": "Control: shuffled", "Random-iid": "Control: random"}.get(a, a)
                     + " & " + " & ".join(cells) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT / "tier_b.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    tier_a_main()
    tier_c()
    mechanism()
    tier_b()
    baselines()
    print("wrote", sorted(p.name for p in OUT.glob("*.tex")))
