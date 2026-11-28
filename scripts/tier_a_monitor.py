"""Live always-on-top overlay for the Tier A runs.

    python scripts/tier_a_monitor.py            # floating window (drag to move, double-click to close)
    python scripts/tier_a_monitor.py --text     # same information in the terminal

Reads only the run logs and finished result files; it never touches the runs.
The live table is a running preview over finished seeds, not the final analysis.
"""
import argparse
import json
import re
import subprocess
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "results"
LOGS = [("Main", RES / "tier_a_main.log", "main"), ("Ablation", RES / "tier_a_ablation.log", "ablation")]
EXP_ARMS = {
    "main": ["ReLU-He", "LReLU-0.01", "PReLU", "ReLU-ReDo", "DARL-B", "Ctl-SlopeMatched", "Ctl-Frozen", "Ctl-Shuffle"],
    "mechanism": ["ReLU-He", "RReLU", "ReLU-ReDo", "DARL-B", "Shuffle-k1", "Shuffle-k100", "Inverse",
                  "Noise-0.1", "Random-iid", "Random-fixed", "DARL-B-tuned", "Shuffle-tuned"],
}
SETTINGS = ["S1-abs-L10-W2", "S2-abs-L20-W4", "S3-abs2d-L20-W4"]
EXP, ARMS = "main", None  # set in __main__
PROG = re.compile(r"^\[\s*(\d+)/(\d+)\]\s+(\S+)\s+(\S+)\s+seed\s+(\d+)\s+(\S+).*elapsed ([\d.]+)m eta ([\d.]+)m")
PHASE = re.compile(r"^\[(\w+)\] phase (\d): (\d+) runs to do")

_cache = {}


def tail(path, n=40):
    try:
        return path.read_text(errors="replace").splitlines()[-n:]
    except FileNotFoundError:
        return []


def status():
    st = {"stage": "waiting", "done": 0, "total": 0, "elapsed": 0.0, "eta": None, "last": "", "phase": None}
    for label, log, _ in LOGS:
        lines = tail(log, 100000)
        if not lines:
            continue
        st["stage"] = label
        for ln in lines:
            m = PHASE.match(ln)
            if m:
                st["phase"] = int(m.group(2))
                st["done"], st["total"], st["eta"] = 0, int(m.group(3)), None
            m = PROG.match(ln)
            if m:
                st["done"], st["total"] = int(m.group(1)), int(m.group(2))
                st["elapsed"], st["eta"] = float(m.group(7)), float(m.group(8))
                st["last"] = f"{m.group(3)}  {m.group(4)}  seed {m.group(5)}  {m.group(6)}"
        if any("ALL_DONE" in ln for ln in lines):
            st["stage"] = "All done"
    if st["stage"] == "Main" and st["phase"] == 2 and st["done"] == st["total"] and st["total"]:
        st["stage"] = "Main (report/figures)"
    try:
        out = subprocess.run(["pgrep", "-f", "multiprocessing.spawn"], capture_output=True, text=True).stdout
        st["workers"] = len(out.split())
    except Exception:
        st["workers"] = None
    return st


def table():
    """{setting: {arm: (n, mean dead frac, collapse rate)}} over finished runs of EXP."""
    out = {}
    for s in SETTINGS:
        row = {}
        for a in ARMS:
            vals = []
            for f in (RES / "tier_a" / EXP / s / a).glob("seed_*.json"):
                key = str(f)
                if key not in _cache:
                    try:
                        r = json.loads(f.read_text())
                        _cache[key] = (r["final"]["dead_frac"], r["final"]["collapsed"]) if r["status"] == "completed" else None
                    except Exception:
                        continue
                if _cache[key] is not None:
                    vals.append(_cache[key])
            if vals:
                row[a] = (len(vals), sum(v[0] for v in vals) / len(vals), sum(v[1] for v in vals) / len(vals))
        out[s] = row
    return out


def fmt_min(m):
    if m is None:
        return "–"
    h, mm = divmod(int(round(m)), 60)
    return f"{h}h {mm:02d}m" if h else f"{mm}m"


# ------------------------------------------------------------------- text mode
def text_loop(every):
    while True:
        st, tb = status(), table()
        pct = st["done"] / st["total"] if st["total"] else 0
        bar = "█" * int(pct * 40) + "░" * (40 - int(pct * 40))
        print("\033[2J\033[H", end="")
        print(f"DARL Tier A — {st['stage']}" + (f" (phase {st['phase']})" if st["phase"] else ""))
        print(f"{bar} {st['done']}/{st['total']} ({pct:.0%})  elapsed {fmt_min(st['elapsed'])}  ETA {fmt_min(st['eta'])}  workers {st['workers']}")
        print(f"last: {st['last']}\n")
        print("Preview: mean dead-unit fraction / collapse rate (finished seeds)")
        print(f"{'arm':<18}" + "".join(f"{s[:2]:>22}" for s in SETTINGS))
        for a in ARMS:
            cells = []
            for s in SETTINGS:
                v = tb[s].get(a)
                cells.append(f"{v[1]:.3f} / {v[2]:4.0%} (n={v[0]:2d})" if v else "–")
            print(f"{a:<18}" + "".join(f"{c:>22}" for c in cells))
        time.sleep(every)


# ------------------------------------------------------------------ overlay mode
def overlay(every):
    import tkinter as tk
    from tkinter import font as tkfont

    BG, FG, DIM, ACC, RED, BAR = "#14161b", "#e6e8ee", "#8a90a0", "#4c9aff", "#ff6b6b", "#262a33"
    root = tk.Tk()
    root.title("DARL Tier A")
    root.attributes("-topmost", True)
    root.attributes("-alpha", 0.93)
    root.overrideredirect(True)
    root.configure(bg=BG)
    W = 520
    root.geometry(f"{W}x{200 + 20 * len(ARMS)}+{root.winfo_screenwidth() - W - 24}+48")

    mono = tkfont.Font(family="Menlo", size=11)
    small = tkfont.Font(family="Menlo", size=10)
    bold = tkfont.Font(family="Helvetica", size=13, weight="bold")

    drag = {}
    root.bind("<ButtonPress-1>", lambda e: drag.update(x=e.x, y=e.y))
    root.bind("<B1-Motion>", lambda e: root.geometry(f"+{e.x_root - drag['x']}+{e.y_root - drag['y']}"))
    root.bind("<Double-Button-1>", lambda e: root.destroy())

    title = tk.Label(root, font=bold, fg=FG, bg=BG, anchor="w")
    title.pack(fill="x", padx=12, pady=(10, 2))
    cv = tk.Canvas(root, height=14, bg=BG, highlightthickness=0)
    cv.pack(fill="x", padx=12, pady=4)
    info = tk.Label(root, font=small, fg=DIM, bg=BG, anchor="w", justify="left")
    info.pack(fill="x", padx=12)
    tbl = tk.Text(root, font=mono, fg=FG, bg=BG, height=len(ARMS) + 2, bd=0, highlightthickness=0, wrap="none")
    tbl.pack(fill="both", expand=True, padx=12, pady=(6, 4))
    tbl.tag_configure("dim", foreground=DIM)
    tbl.tag_configure("darl", foreground=RED)
    foot = tk.Label(root, font=small, fg=DIM, bg=BG, anchor="w",
                    text="preview over finished seeds · drag to move · double-click to close")
    foot.pack(fill="x", padx=12, pady=(0, 8))

    def refresh():
        st, tb = status(), table()
        pct = st["done"] / st["total"] if st["total"] else 0
        title.config(text=f"DARL Tier A — {st['stage']}" + (f" · phase {st['phase']}" if st["phase"] else ""))
        cv.delete("all")
        w = cv.winfo_width() or (W - 24)
        cv.create_rectangle(0, 0, w, 14, fill=BAR, width=0)
        cv.create_rectangle(0, 0, int(w * pct), 14, fill=ACC, width=0)
        info.config(text=f"{st['done']}/{st['total']} runs ({pct:.0%})   elapsed {fmt_min(st['elapsed'])}   "
                         f"ETA {fmt_min(st['eta'])}   workers {st['workers']}\nlast: {st['last']}")
        tbl.config(state="normal")
        tbl.delete("1.0", "end")
        tbl.insert("end", "dead-unit frac / collapse   S1        S2        S3\n", "dim")
        for a in ARMS:
            cells = []
            for s in SETTINGS:
                v = tb[s].get(a)
                cells.append(f"{v[1]:.2f}/{v[2]:3.0%}" if v else "   –    ")
            tbl.insert("end", f"{a:<17}" + "  ".join(f"{c:>8}" for c in cells) + "\n",
                       "darl" if a.startswith("DARL") else ())
        tbl.config(state="disabled")
        root.after(every * 1000, refresh)

    root.after(100, refresh)
    root.mainloop()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", action="store_true")
    ap.add_argument("--every", type=int, default=5, help="refresh interval in seconds")
    ap.add_argument("--exp", default="main", choices=sorted(EXP_ARMS))
    a = ap.parse_args()
    EXP, ARMS = a.exp, EXP_ARMS[a.exp]
    if a.exp != "main":
        LOGS[:] = [(a.exp.capitalize(), RES / f"tier_a_{a.exp}.log", a.exp)]
    text_loop(a.every) if a.text else overlay(a.every)
