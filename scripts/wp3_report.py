"""WP3 report with the criteria of proposal/PREREG_WP3.md.

    python scripts/wp3_report.py       -> results/wp3_report.md
"""
import json
from pathlib import Path

import numpy as np
from scipy import stats as ss

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "results" / "tier_rlc" / "continual"
GAMES = ("breakout", "space_invaders", "asterix", "freeway", "seaquest")
ARMS = ["ReLU", "ReLU-ReDo", "LReLU-0.3", "DARL-B-tuned"]


def load(arm):
    out = {}
    for f in sorted((RES / arm).glob("seed_*.json")):
        r = json.loads(f.read_text())
        if r.get("status") == "completed":
            out[r["spec"]["seed"]] = r["summary"]
    return out


data = {a: load(a) for a in ARMS}
L = ["# WP3 report: continual MinAtar", "", "Criteria: proposal/PREREG_WP3.md (written before the runs).", ""]
if not data["ReLU"]:
    L.append("No completed ReLU runs yet.")
    print("\n".join(L))
    raise SystemExit
norm = {g: np.mean([s[f"c1_{g}"] for s in data["ReLU"].values()]) for g in GAMES}
L += ["Normaliser (ReLU cycle-1 mean return): " + ", ".join(f"{g} {v:.2f}" for g, v in norm.items()), ""]


def cyc(s, c):
    return float(np.mean([s[f"c{c}_{g}"] / norm[g] for g in GAMES]))


L += ["| arm | n | cycle 1 | cycle 2 | c2 per game (normalised) |", "|---|---|---|---|---|"]
c2 = {}
for a, rs in data.items():
    if not rs:
        continue
    c1v = [cyc(s, 1) for s in rs.values()]
    c2v = {k: cyc(s, 2) for k, s in rs.items()}
    c2[a] = c2v
    pg = ", ".join(f"{g[:5]} {np.mean([s[f'c2_{g}'] / norm[g] for s in rs.values()]):.2f}" for g in GAMES)
    L.append(f"| {a} | {len(rs)} | {np.mean(c1v):.3f} | {np.mean(list(c2v.values())):.3f} ± "
             f"{np.std(list(c2v.values()), ddof=1) if len(rs) > 1 else 0:.3f} | {pg} |")
L.append("")

relu = data["ReLU"]
relu_c2 = np.mean(list(c2["ReLU"].values()))
games_down = sum(np.mean([s[f"c2_{g}"] for s in relu.values()]) < np.mean([s[f"c1_{g}"] for s in relu.values()])
                 for g in GAMES)
loss = relu_c2 <= 0.9 and games_down >= 3
L += [f"1. ReLU cycle-2 score {relu_c2:.3f} (cycle 1 = 1.0), lower on {games_down}/5 games -> "
      f"plasticity loss {'PRESENT' if loss else 'NOT PRESENT'}", ""]
if not loss:
    L += ["**WP3: regime shows no plasticity loss; no claim about DARL is made.**", ""]
for a in ["DARL-B-tuned", "ReLU-ReDo", "LReLU-0.3"]:
    if a not in c2:
        continue
    common = sorted(set(c2[a]) & set(c2["ReLU"]))
    d = np.array([c2[a][s] - c2["ReLU"][s] for s in common])
    p = ss.wilcoxon(d, alternative="greater").pvalue if len(d) >= 2 and np.any(d != 0) else float("nan")
    m = np.mean([c2[a][s] for s in common])
    target = relu_c2 + 0.5 * (1 - relu_c2)
    tag = ""
    if a == "DARL-B-tuned" and loss:
        ok = m >= target and p < 0.05
        tag = f" -> **DARL success criterion {'MET' if ok else 'NOT MET'}** (needs >= {target:.3f} and p < 0.05)"
    L.append(f"- {a}: cycle-2 {m:.3f}, Δ vs ReLU {d.mean():+.3f}, one-sided Wilcoxon p {p:.3g} (n {len(d)}){tag}")
L.append("")
(REPO / "results" / "wp3_report.md").write_text("\n".join(L))
print("\n".join(L))
