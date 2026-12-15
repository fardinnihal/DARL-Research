"""Figures for the revised paper from the fresh-seed runs (steps 2 + 3, seeds 10-23).

    .venv/bin/python scripts/fig_step3.py
Writes paper/figures/fig_two_causes.png and paper/figures/fig_rl_final.png.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R, OUT = ROOT / "results", ROOT / "paper" / "figures"
# fixed categorical order and colours (identity follows the method, never its rank)
STYLE = {"DARL-L2Init": ("DARL + L2-Init (ours)", "#1f5fbf", "-"),
         "DARL-B-tuned": ("DARL", "#7aa6e8", "--"),
         "ReLU-ReDo-tuned": ("ReDo", "#d9822b", "-"),
         "ReLU-L2Init": ("L2-Init", "#2e9e6a", "-"),
         "ReLU-CBP-tuned": ("CBP", "#9b59b6", "-"),
         "ReLU-SnP": ("Shrink & Perturb", "#c0392b", "-"),
         "LReLU-0.3": ("LeakyReLU 0.3", "#8c8c8c", "-"),
         "ReLU": ("ReLU", "#333333", ":")}


def runs(arm, rel="ci/cimg"):
    out = []
    for st in (2, 3):
        for f in sorted((R / f"step{st}_{rel}" / arm).glob("seed_*.json")):
            r = json.load(open(f))
            if r.get("status") == "completed":
                out.append(r)
    return out


def ma(x, k=40):
    return np.convolve(x, np.ones(k) / k, "valid")


def main():
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for arm, (lab, col, ls) in STYLE.items():
        rs = runs(arm)
        A = np.array([ma(np.array(r["accs"])) for r in rs])
        x = np.arange(A.shape[1]) + 40
        m, se = A.mean(0), A.std(0, ddof=1) / np.sqrt(len(A))
        ax[0].plot(x, m, color=col, ls=ls, lw=2 if arm == "DARL-L2Init" else 1.2, label=f"{lab}")
        ax[0].fill_between(x, m - se, m + se, color=col, alpha=0.15, lw=0)
    ax[0].set_xlabel("task"); ax[0].set_ylabel("test accuracy (40-task moving average)")
    ax[0].set_title("(a) Continual ImageNet, 14 fresh seeds")
    ax[0].set_ylim(0.45, 0.92); ax[0].legend(frameon=False, fontsize=7, ncol=2, loc="lower left")
    for arm in ("DARL-B-tuned", "DARL-L2Init"):
        lab, col, ls = STYLE[arm]
        rs = [r for r in runs(arm) if r.get("diag")]
        P = np.array([[d["param_norm"] for d in r["diag"]] for r in rs])
        t = np.array([d["task"] for d in rs[0]["diag"]]) + 1
        ax[1].plot(t, P.mean(0), color=col, ls=ls, lw=2, label=lab)
        ax[1].fill_between(t, P.min(0), P.max(0), color=col, alpha=0.15, lw=0)
    ax[1].set_xlabel("task"); ax[1].set_ylabel("parameter norm")
    ax[1].set_title("(b) The second cause: weight growth")
    ax[1].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "fig_two_causes.png", dpi=200); plt.close(fig)

    # RL: normalised score per seed, rr16, pooled seeds 10-23
    games = ("breakout", "space_invaders")
    norm = {g: np.mean([r["summary"]["final_return"] for r in runs("ReLU", f"rl4/{g}")]) for g in games}
    arms = [("DARL-L2Init", "DARL + L2-Init (ours)", "#1f5fbf"), ("ReLU-ReDo", "ReDo", "#d9822b"),
            ("DARL-B-tuned", "DARL", "#7aa6e8"), ("ReLU", "ReLU", "#333333")]
    fig, ax = plt.subplots(figsize=(5, 3.2))
    for i, (arm, lab, col) in enumerate(arms):
        per = []
        for g in games:
            d = {}
            for st in (2, 3):
                for f in sorted((R / f"step{st}_rl16" / g / arm).glob("seed_*.json")):
                    d[f.stem] = json.load(open(f))["summary"]["final_return"] / norm[g]
            per.append(d)
        v = np.array([(per[0][k] + per[1][k]) / 2 for k in per[0]])
        ax.bar(i, v.mean(), color=col, width=0.6, alpha=0.85)
        ax.scatter(np.full(len(v), i) + np.linspace(-0.18, 0.18, len(v)), v, s=8, color="black", zorder=3)
    ax.axhline(1.0, color="#8c8c8c", lw=1, ls="--"); ax.text(3.45, 1.005, "ReLU, replay ratio 4", ha="right", va="bottom", fontsize=7, color="#555")
    ax.set_xticks(range(len(arms))); ax.set_xticklabels([a[1] for a in arms], fontsize=8)
    ax.set_ylabel("normalised final return"); ax.set_ylim(0.6, 1.1)
    ax.set_title("DQN at replay ratio 16 (MinAtar, 14 seeds)", fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / "fig_rl_final.png", dpi=200); plt.close(fig)
    print("ok")


if __name__ == "__main__":
    main()
