"""Always-on-top overlay for all running experiments (Tier A mechanism, B vision, C plasticity).

    python scripts/live_overlay.py          # floating window: drag to move, double-click to close
    python scripts/live_overlay.py --text   # print one frame to the terminal

Reads only logs and finished result files. Numbers are running previews over
finished seeds, not the final analysis.
"""
import argparse
import json
import re
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "results"
PROG = re.compile(r"^\[\s*(\d+)/(\d+)\].*elapsed ([\d.]+)m eta ([\d.]+)m")
TODO = re.compile(r"runs to do")
JOBS = [("D  Transformer GPT (GPU)", RES / "tier_d.log"),
        ("RL MinAtar DQN (CPU)", RES / "tier_rl.log"),
        ("C  CBP rate tuning, held-out (CPU)", RES / "cbp_tune.log")]
_cache = {}


def progress(log):
    try:
        lines = log.read_text(errors="replace").splitlines()
    except FileNotFoundError:
        return None
    done = total = 0
    eta, chunks, offset = None, 0, 0
    for ln in lines:
        if TODO.search(ln):  # a new chunk (e.g. Tier B plain then bn)
            n = int(re.search(r"(\d+) runs to do", ln).group(1))
            offset, chunks = done, chunks + 1
            total = offset + n if chunks > 1 else n
        m = PROG.match(ln)
        if m:
            done = offset + int(m.group(1))
            eta = float(m.group(4))
    finished = sum("ALL_DONE" in ln for ln in lines)
    return {"done": done, "total": total, "eta": eta, "finished": finished}


def _read(f, key):
    k = str(f)
    if k not in _cache:
        try:
            r = json.loads(f.read_text())
            _cache[k] = r.get(key) if r.get("status") == "completed" else None
        except Exception:
            return None
    return _cache[k]


def mean_of(folder, key, metric):
    vals = [v[metric] for f in folder.glob("seed_*.json") if (v := _read(f, key)) and v.get(metric) is not None]
    return (sum(vals) / len(vals), len(vals)) if vals else None


def previews():
    out = []
    d, da = RES / "tier_d" / "shakespeare_small", RES / "tier_d_anneal" / "shakespeare_small"
    rows = [(arm, [mean_of(d / arm, "summary", "val_loss"), mean_of(d / arm, "summary", "sparsity")])
            for arm in ("ReLU", "GELU", "DARL-B", "DARL-B-tuned")]
    rows += [(arm + "+ann", [mean_of(da / arm, "summary", "val_loss"), mean_of(da / arm, "summary", "sparsity")])
             for arm in ("DARL-B", "DARL-B-tuned")]
    out.append(("Tier D GPT — val loss / sparsity (H4)", rows))
    rl = RES / "tier_rl"
    games = ("breakout", "space_invaders", "asterix", "freeway", "seaquest")
    out.append(("RL — final return (brk / spc / ast / frw / sqt)", [
        (arm, [mean_of(rl / g / arm, "summary", "final_return") for g in games])
        for arm in ("ReLU", "ReLU-ReDo", "LReLU-0.3", "DARL-B", "DARL-B-tuned")]))
    c = RES / "tier_c"
    out.append(("Tier C — last-task acc (MNIST-hard / CIFAR rand)", [
        (arm, [mean_of(c / t / arm, "summary", "last_acc") for t in ("randlabel_hard", "cifar_randlabel")])
        for arm in ("ReLU", "ReLU-ReDo", "ReLU-CBP", "Shuffle", "DARL-B", "DARL-B-tuned")]))
    return out


def fmt_eta(m):
    if m is None:
        return "–"
    h, mm = divmod(int(round(m)), 60)
    return f"{h}h{mm:02d}m" if h else f"{mm}m"


def frame():
    rows = []
    for name, log in JOBS:
        p = progress(log)
        if p is None:
            rows.append((name, 0.0, "not started"))
            continue
        pct = p["done"] / p["total"] if p["total"] else 0
        txt = "done ✓" if p["total"] and p["done"] >= p["total"] and p["finished"] else \
            f"{p['done']}/{p['total']}  ETA {fmt_eta(p['eta'])}"
        rows.append((name, pct, txt))
    return rows, previews()


def cell(v):
    if v is None:
        return "   –  "
    return f"{v[0]:6.3f}" if abs(v[0]) < 10 else f"{v[0]:6.1f}"


def text():
    rows, prev = frame()
    for name, pct, txt in rows:
        print(f"{name:<26} {'█' * int(pct * 30):<30} {pct:4.0%}  {txt}")
    for title, tbl in prev:
        print(f"\n{title}")
        for arm, vals in tbl:
            print(f"  {arm:<20}" + "  ".join(cell(v) for v in vals))


def overlay(every):
    import tkinter as tk
    from tkinter import font as tkfont

    BG, FG, DIM, ACC, HI, BAR = "#14161b", "#e6e8ee", "#8a90a0", "#4c9aff", "#ff8f6b", "#262a33"
    root = tk.Tk()
    root.title("DARL experiments")
    root.attributes("-topmost", True)
    root.attributes("-alpha", 0.93)
    root.overrideredirect(True)
    root.configure(bg=BG)
    W, H = 560, 660
    root.geometry(f"{W}x{H}+{root.winfo_screenwidth() - W - 24}+48")
    mono = tkfont.Font(family="Menlo", size=11)
    small = tkfont.Font(family="Menlo", size=10)
    bold = tkfont.Font(family="Helvetica", size=13, weight="bold")
    drag = {}
    root.bind("<ButtonPress-1>", lambda e: drag.update(x=e.x, y=e.y))
    root.bind("<B1-Motion>", lambda e: root.geometry(f"+{e.x_root - drag['x']}+{e.y_root - drag['y']}"))
    root.bind("<Double-Button-1>", lambda e: root.destroy())
    tk.Label(root, text="DARL — live experiments", font=bold, fg=FG, bg=BG, anchor="w").pack(fill="x", padx=12, pady=(10, 4))
    bars = []
    for name, _ in JOBS:
        lab = tk.Label(root, font=small, fg=DIM, bg=BG, anchor="w")
        lab.pack(fill="x", padx=12)
        cv = tk.Canvas(root, height=10, bg=BG, highlightthickness=0)
        cv.pack(fill="x", padx=12, pady=(1, 6))
        bars.append((lab, cv))
    tbl = tk.Text(root, font=mono, fg=FG, bg=BG, bd=0, highlightthickness=0, wrap="none")
    tbl.pack(fill="both", expand=True, padx=12, pady=(4, 4))
    tbl.tag_configure("dim", foreground=DIM)
    tbl.tag_configure("darl", foreground=HI)
    tk.Label(root, font=small, fg=DIM, bg=BG, anchor="w",
             text="preview over finished seeds · drag · double-click to close").pack(fill="x", padx=12, pady=(0, 8))

    def refresh():
        rows, prev = frame()
        for (lab, cv), (name, pct, txt) in zip(bars, rows):
            lab.config(text=f"{name}   {txt}")
            cv.delete("all")
            w = cv.winfo_width() or (W - 24)
            cv.create_rectangle(0, 0, w, 10, fill=BAR, width=0)
            cv.create_rectangle(0, 0, int(w * pct), 10, fill=ACC, width=0)
        tbl.config(state="normal")
        tbl.delete("1.0", "end")
        for title, t in prev:
            tbl.insert("end", title + "\n", "dim")
            for arm, vals in t:
                tbl.insert("end", f" {arm:<20}" + "  ".join(cell(v) for v in vals) + "\n",
                           "darl" if arm.startswith("DARL") else ())
            tbl.insert("end", "\n")
        tbl.config(state="disabled")
        root.after(every * 1000, refresh)

    root.after(100, refresh)
    root.mainloop()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", action="store_true")
    ap.add_argument("--every", type=int, default=10)
    a = ap.parse_args()
    text() if a.text else overlay(a.every)
