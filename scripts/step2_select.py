"""Step-2 selection of the L2-Init strength c for DARL-L2Init (proposal/PREREG_STEP2.md).

    python scripts/step2_select.py ci|mlp|rl
Reads the held-out tuning runs and merges the pick into results/step2_tuned.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1] / "results"
GRID = ["1e-05", "0.0001", "0.001"]
OUT = R / "step2_tuned.json"


def vals(folder, key):
    v = []
    for f in sorted(folder.glob("seed_*.json")):
        r = json.load(open(f))
        if r.get("status") != "completed":
            return None  # a failed run disqualifies the setting
        v.append(r["summary"][key])
    return v


def main(mode):
    score = {}
    for c in GRID:
        if mode == "ci":
            v = vals(R / f"step2_tune_ci_{c}" / "cimg" / "DARL-L2Init", "last_acc")
            s = np.mean(v) if v and len(v) == 1 else None
        elif mode == "mlp":
            per = [vals(R / f"step2_tune_mlp_{c}" / t / "DARL-L2Init", "last_acc") for t in ("randlabel_hard", "cifar_randlabel")]
            s = np.mean([np.mean(p) for p in per]) if all(p and len(p) == 3 for p in per) else None
        else:
            games = ("breakout", "space_invaders")
            norm = {g: np.mean(vals(R / "tier_rl_rr4" / g / "ReLU", "final_return")) for g in games}
            per = [vals(R / f"step2_tune_rl_{c}" / g / "DARL-L2Init", "final_return") for g in games]
            s = np.mean([np.mean(p) / norm[g] for p, g in zip(per, games)]) if all(p and len(p) == 1 for p in per) else None
        score[c] = None if s is None else float(s)
    ok = {c: s for c, s in score.items() if s is not None}
    if not ok:
        print("SELECT_FAILED", score)
        sys.exit(1)
    pick = max(ok, key=ok.get)
    d = json.load(open(OUT)) if OUT.exists() else {}
    d[mode] = {"l2init": float(pick), "scores": score}
    json.dump(d, open(OUT, "w"), indent=1)
    print(mode, "scores", score, "-> l2init", pick)


if __name__ == "__main__":
    main(sys.argv[1])
