"""Figure: last-task accuracy at width 256 vs 1024 (paper Fig. fig_width).

    python scripts/fig_width.py   -> paper/figures/fig_width.png
Each baseline is shown with its best available tuning at each width (transferred from width 256,
or re-tuned at width 1024 when those runs exist, whichever has the higher mean).
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from darl_study.tier_a.stats import bootstrap_ci  # noqa: E402

RES = REPO / "results"
TEXT, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
SERIES = [  # (label, colour, {width: [candidate arm names]})
    ("DARL-tuned", "#f47230", {256: ["DARL-B-tuned"], 1024: ["DARL-B-tuned"]}),
    ("ReDo", "#257de0", {256: ["ReLU-ReDo-tuned", "ReLU-ReDo"], 1024: ["ReLU-ReDo-tuned", "ReLU-ReDo-tuned-w", "ReLU-ReDo"]}),
    ("CReLU", "#00b894", {256: ["CReLU"], 1024: ["CReLU"]}),
    ("Shrink & Perturb", "#6a4ce2", {256: ["ReLU-SnP-ext", "ReLU-SnP"], 1024: ["ReLU-SnP-ext", "ReLU-SnP", "ReLU-SnP-w"]}),
    ("ReLU", "#8a8a8a", {256: ["ReLU"], 1024: ["ReLU"]}),
]


def vals(root, task, arm):
    out = []
    for f in (RES / root / task / arm).glob("seed_*.json"):
        r = json.loads(f.read_text())
        if r.get("status") == "completed" and r["spec"]["seed"] < 10:
            out.append(r["summary"]["last_acc"])
    return out


def best(task, width, arms):
    root = "tier_c" if width == 256 else "tier_c_w1024"
    cands = [v for a in arms if (v := vals(root, task, a)) and len(v) == 10]
    return max(cands, key=np.mean) if cands else None


plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "xtick.color": MUTED,
                     "ytick.color": MUTED, "font.family": "DejaVu Sans"})
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
for ax, (task, title) in zip(axes, [("randlabel_hard", "Random-label MNIST (hard)"),
                                    ("cifar_randlabel", "Random-label CIFAR-10")]):
    labels = []
    for label, col, arms in SERIES:
        pts = [(w, best(task, w, arms[w])) for w in (256, 1024)]
        pts = [(w, v) for w, v in pts if v is not None]
        x = [0 if w == 256 else 1 for w, _ in pts]
        m = [np.mean(v) for _, v in pts]
        ci = [bootstrap_ci(v) for _, v in pts]
        lw = 2.4 if label == "DARL-tuned" else 1.6
        ax.plot(x, m, color=col, lw=lw, zorder=3 if label == "DARL-tuned" else 2)
        ax.errorbar(x, m, yerr=[[a - lo for a, (lo, _) in zip(m, ci)], [hi - a for a, (_, hi) in zip(m, ci)]],
                    fmt="o", ms=5, color=col, mec="white", mew=1.2, capsize=0, elinewidth=1.2, zorder=4)
        if len(m) == 2:
            labels.append([m[1], m[1], label])
    labels.sort()  # spread end labels so they never overlap (min gap 0.065 in accuracy units)
    for i in range(1, len(labels)):
        labels[i][1] = max(labels[i][1], labels[i - 1][1] + 0.065)
    for y, ly, label in labels:
        ax.annotate(label, (1, y), xytext=(1.09, ly), textcoords="data", va="center", fontsize=8, color=TEXT,
                    arrowprops=dict(arrowstyle="-", color=GRID, lw=0.8) if abs(ly - y) > 0.01 else None)
    ax.set_title(title, fontsize=9.5, color=TEXT, loc="left")
    ax.set_xticks([0, 1], ["width 256", "width 1024"])
    ax.set_xlim(-0.25, 1.75)
    ax.set_ylim(0, 1.02)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
axes[0].set_ylabel("accuracy on the last tasks")
handles = [plt.Line2D([], [], color=c, marker="o", lw=2, label=l) for l, c, _ in SERIES]
fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.07, 1, 1))
out = REPO / "paper" / "figures" / "fig_width.png"
fig.savefig(out, dpi=220, bbox_inches="tight")
print("wrote", out)
