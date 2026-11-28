"""Tier C figures: per-task score and dead-unit fraction over the task sequence.

    python scripts/tier_c_figures.py
Writes results/tier_c/fig_<task>.png (mean over seeds, shaded band = ±1 s.e.).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "results" / "tier_c"
ARMS = [("ReLU", "#7f7f7f"), ("ReLU-ReDo", "#2ca02c"), ("RReLU", "#9467bd"), ("LReLU-0.3", "#8c564b"),
        ("Inverse", "#d62728"), ("Shuffle-tuned", "#1f77b4"), ("DARL-B", "#ffbf80"), ("DARL-B-tuned", "#ff7f0e")]
YLAB = {"permuted": "test accuracy on task", "randlabel": "train accuracy on task (fit)",
        "randlabel_hard": "train accuracy on task (fit)", "cifar_randlabel": "train accuracy on task (fit)", "cifar_labelperm": "test accuracy on task"}


def curves(task, arm, key):
    out = []
    for f in sorted((ROOT / task / arm).glob("seed_*.json")):
        r = json.loads(f.read_text())
        if r["status"] == "completed":
            out.append([p[key] for p in r["per_task"]])
    return np.array(out)


def main():
    for task in ("randlabel_hard", "randlabel", "permuted", "cifar_randlabel", "cifar_labelperm"):
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
        for arm, col in ARMS:
            for i, key in enumerate(("acc", "dead_frac")):
                c = curves(task, arm, key)
                if not len(c):
                    continue
                m, se = c.mean(0), c.std(0, ddof=1) / np.sqrt(len(c)) if len(c) > 1 else 0 * c.mean(0)
                t = np.arange(1, len(m) + 1)
                lw = 2.4 if arm.startswith("DARL") else 1.4
                ax[i].plot(t, m, color=col, lw=lw, label=arm if i == 0 else None)
                ax[i].fill_between(t, m - se, m + se, color=col, alpha=0.15, lw=0)
        ax[0].set(xlabel="task", ylabel=YLAB[task], title=f"{task}: plasticity")
        ax[1].set(xlabel="task", ylabel="dead-unit fraction", title="dead units (end of each task)")
        for a in ax:
            a.grid(alpha=0.3)
            a.spines[["top", "right"]].set_visible(False)
        fig.legend(loc="lower center", ncol=len(ARMS), frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.02))
        fig.tight_layout(rect=(0, 0.07, 1, 1))
        out = ROOT / f"fig_{task}.png"
        fig.savefig(out, dpi=160)
        print("wrote", out)


if __name__ == "__main__":
    main()
