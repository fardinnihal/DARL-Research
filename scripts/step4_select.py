"""Step-4 N1 selection of the L2-Init strength c for the combination arms (proposal/PREREG_STEP4.md).

    python scripts/step4_select.py
Reads results/step4_tune_<arm>_<c>/cimg/<arm> (held-out seed 100), picks by last_acc, writes
results/step4_tuned.json.
"""
import json
import sys
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "results"
GRID = ["1e-05", "0.0001", "0.001"]
ARMS = ["ReLU-ReDo-L2Init", "LReLU-0.3-L2Init"]


def main():
    out = {}
    for arm in ARMS:
        score = {}
        for c in GRID:
            f = R / f"step4_tune_{arm}_{c}" / "cimg" / arm / "seed_0100.json"
            r = json.load(open(f)) if f.exists() else {}
            score[c] = r["summary"]["last_acc"] if r.get("status") == "completed" else None
        ok = {c: s for c, s in score.items() if s is not None}
        if not ok:
            print("SELECT_FAILED", arm, score)
            sys.exit(1)
        out[arm] = {"l2init": float(max(ok, key=ok.get)), "scores": score}
        print(arm, score, "->", out[arm]["l2init"])
    json.dump(out, open(R / "step4_tuned.json", "w"), indent=1)


if __name__ == "__main__":
    main()
