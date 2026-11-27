"""Tier A figures (proposal Sec. 5.1, items 2-4), one PNG per setting.

    python scripts/tier_a_figures.py --config configs/tier_a/main.json
Writes <results>/fig_<setting>.png.
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from darl_study.tier_a.runner import exp_root, load
from darl_study.tier_a.stats import bootstrap_ci, load_results

CURVE_ARMS = ["ReLU-He", "LReLU-0.01", "PReLU", "ReLU-ReDo", "DARL-B"]
CONTROL_ARMS = ["DARL-B", "Ctl-SlopeMatched", "Ctl-Frozen", "Ctl-Shuffle", "ReLU-He"]
HL = {"DARL-B": "#d62728", "ReLU-He": "#1f77b4"}
CURVE_COLORS = {"ReLU-He": "#1f77b4", "LReLU-0.01": "#9467bd", "PReLU": "#ff7f0e",
                "ReLU-ReDo": "#2ca02c", "DARL-B": "#d62728"}

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
a = ap.parse_args()
exp = load(a.config)
root = exp_root(exp)
res = load_results(root)

for st in exp["settings"]:
    runs = res.get(st["name"], {})
    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    # (2) dead-unit fraction over training
    for arm in CURVE_ARMS:
        rs = [r for r in runs.get(arm, {}).values() if r["status"] == "completed"]
        if not rs:
            continue
        ep = [c["epoch"] for c in rs[0]["curve"]]
        m = np.mean([[c["dead_frac"] for c in r["curve"]] for r in rs], 0)
        ax[0].plot(ep, m, label=arm, lw=2.5 if arm == "DARL-B" else 1.5, color=CURVE_COLORS[arm])
    ax[0].set(xlabel="epoch", ylabel="dead-unit fraction (test set)", title="Dead units over training")
    ax[0].legend(fontsize=8)
    # (3) causal controls
    names, means, lo, hi = [], [], [], []
    for arm in CONTROL_ARMS:
        v = [r["final"]["dead_frac"] for r in runs.get(arm, {}).values() if r["status"] == "completed"]
        if v:
            c = bootstrap_ci(v)
            names.append(arm), means.append(np.mean(v)), lo.append(np.mean(v) - c[0]), hi.append(c[1] - np.mean(v))
    ax[1].bar(names, means, yerr=[lo, hi], capsize=4,
              color=[HL.get(n, "#7f7f7f") for n in names])
    ax[1].set(ylabel="final dead-unit fraction (mean, 95% CI)", title="DARL-B vs causal controls")
    ax[1].tick_params(axis="x", rotation=30)
    # (4) death vs task plane (sparsity needs DARL-anneal, Tier D)
    for arm, rr in runs.items():
        rs = [r for r in rr.values() if r["status"] == "completed"]
        if not rs:
            continue
        x = np.mean([r["final"]["dead_frac"] for r in rs])
        y = np.median([r["final"]["test_mse"] for r in rs])
        ax[2].scatter(x, y, color=HL.get(arm, "#7f7f7f"), s=60 if arm in HL else 25)
        ax[2].annotate(arm, (x, y), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax[2].set(xlabel="mean final dead-unit fraction", ylabel="median test MSE", yscale="log",
              title="Death vs task performance")
    fig.suptitle(f"Tier A {st['name']}: target {st['target']}, {st['n_layers']} layers, width {st['width']}")
    fig.tight_layout()
    out = root / f"fig_{st['name']}.png"
    fig.savefig(out, dpi=130)
    print("wrote", out)
