"""Always-on-top overlay for the running experiments (WP1 LayerNorm, WP2 diagnostics, WP3 continual RL).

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
# (name, log, known total over all chunks of that log)
JOBS = [("Step 4: combinations tuning, MVTec AD inspection, combinations eval (GPU)", RES / "step4_gpu.log", 114),
        ("Step 4: DQN on 3 more games (CPU)", RES / "step4_cpu.log", 150)]
# planned finish (10 Dec 04:45 launch, incl. 30-min rest every 2 h). Replaced by a measured
# estimate once runs complete: remaining runs x average time per finished run.
import datetime as _dt
PLAN = {JOBS[0][0]: _dt.datetime(2026, 12, 17, 8, 0), JOBS[1][0]: _dt.datetime(2026, 12, 17, 6, 0)}
START = {JOBS[0][0]: _dt.datetime(2026, 12, 15, 1, 13), JOBS[1][0]: _dt.datetime(2026, 12, 15, 1, 13)}


def finish_time(name, p):
    now = _dt.datetime.now()
    if p and p["done"] and p["total"] and now > START[name]:
        el = (now - START[name]).total_seconds()
        return now + _dt.timedelta(seconds=el / p["done"] * (p["total"] - p["done"])), "measured"
    return PLAN[name], "plan"


def fmt_when(t):
    d = t - _dt.datetime.now()
    h = max(d.total_seconds(), 0) / 3600
    return f"{h:.1f} h left · done ~{t.strftime('%a %H:%M')}"
_cache = {}


def progress(log, known=None):
    try:
        lines = log.read_text(errors="replace").splitlines()
    except FileNotFoundError:
        return None
    if known and (str(log).endswith("diag.log") or ("step2_" in str(log) or "step3_" in str(log) or "step4_" in str(log))):
        done = sum(" completed " in ln for ln in lines)
        return {"done": done, "total": known, "eta": None, "finished": done,
                "queue_done": any("QUEUE_DONE" in ln for ln in lines)}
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
    if known:
        total = max(total, known)
    return {"done": done, "total": total, "eta": eta, "finished": finished,
            "queue_done": any("QUEUE_DONE" in ln for ln in lines)}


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


def mean_last(folder, metric):
    vals = []
    for f in folder.glob("seed_*.json"):
        pt = _read(f, "per_task")
        if pt and pt[-1].get(metric) is not None:
            vals.append(pt[-1][metric])
    return (sum(vals) / len(vals), len(vals)) if vals else None


def previews():
    out = []
    ci = ("DARL-L2Init", "DARL-B-tuned", "ReLU", "LReLU-0.3", "ReLU-ReDo-tuned", "ReLU-CBP-tuned", "ReLU-SnP", "ReLU-L2Init")
    out.append(("Step 4 MVTec AD continual inspection (seeds 10-19) — last acc / drop", [
        (arm, [mean_of(RES / "step4_mvtec" / "mvtec" / arm, "summary", m) for m in ("last_acc", "plasticity_drop")]) for arm in ci]))
    out.append(("Step 4 Continual ImageNet, + L2-Init combinations (seeds 10-23) — last acc / drop", [
        (arm, [mean_of(RES / "step4_ci" / "cimg" / arm, "summary", m) for m in ("last_acc", "plasticity_drop")])
        for arm in ("ReLU-ReDo-L2Init", "LReLU-0.3-L2Init")]))
    out.append(("Step 4 DQN rr16 (seeds 10-19) — asterix / freeway / seaquest", [
        (arm, [mean_of(RES / "step4_rl16" / g / arm, "summary", "final_return") for g in ("asterix", "freeway", "seaquest")])
        for arm in ("DARL-L2Init", "DARL-B-tuned", "ReLU", "ReLU-ReDo")]))
    return out


def previews_s1():
    out = []
    ci = ("ReLU", "LReLU-0.3", "DARL-B-tuned", "ReLU-ReDo-tuned", "ReLU-CBP-tuned", "ReLU-SnP", "ReLU-L2Init")
    out.append(("CI pilot (seeds 100-101) — last acc / plasticity drop", [
        (f"ReLU {o}", [mean_of(RES / f"tier_ci_pilot_{o}" / "cimg" / "ReLU", "summary", m) for m in ("last_acc", "plasticity_drop")])
        for o in ("adam", "sgd")]))
    out.append(("Continual ImageNet (seeds 0-5) — last acc / drop", [
        (arm, [mean_of(RES / "tier_ci" / "cimg" / arm, "summary", m) for m in ("last_acc", "plasticity_drop")]) for arm in ci]))
    for rr in (4, 16):
        out.append((f"RL replay ratio {rr} — final return (breakout / space inv.)", [
            (arm, [mean_of(RES / f"tier_rl_rr{rr}" / g / arm, "summary", "final_return") for g in ("breakout", "space_invaders")])
            for arm in ("ReLU", "DARL-B-tuned", "ReLU-ReDo") if rr == 16 or arm != "ReLU-ReDo"]))
    return out


def previews_wp():
    out = []
    T = ("randlabel_hard", "cifar_randlabel")
    wp1 = ("ReLU", "ReLU-ReDo", "DARL-B-tuned", "DARL-S-tuned", "DARL-S", "DARL-ReDo-tuned")
    for title, name in (("WP1 LayerNorm — last acc (MNIST-hard / CIFAR)", "tier_c_h5"),
                        ("WP1 no norm — last acc (MNIST-hard / CIFAR)", "tier_c")):
        out.append((title, [(arm, [mean_of(RES / name / t / arm, "summary", "last_acc") for t in T]) for arm in wp1]))
    w2 = RES / "tier_c_wp2"
    out.append(("WP2 MNIST-hard — drop / srank / lin_frac / wnorm", [
        (arm, [mean_of(w2 / T[0] / arm, "summary", "plasticity_drop")]
         + [mean_last(w2 / T[0] / arm, m) for m in ("srank", "lin_frac", "wnorm")])
        for arm in ("ReLU", "LReLU-0.3", "RReLU", "ReLU-ReDo", "DARL-B", "DARL-B-tuned", "DARL-N-tuned",
                    "Shuffle-tuned", "Inverse")]))
    rc = RES / "tier_rlc" / "continual"
    out.append(("WP3 continual RL — cycle2/cycle1 return, final dead", [
        (arm, [mean_of(rc / arm, "summary", "ratio_mean"), mean_of(rc / arm, "summary", "final_dead_frac")])
        for arm in ("ReLU", "ReLU-ReDo", "LReLU-0.3", "DARL-B-tuned")]))
    return out


def previews_old():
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
        for arm in ("ReLU", "ReLU-ReDo", "ReLU-CBP", "ReLU-CBP-tuned", "Shuffle", "DARL-B", "DARL-B-tuned")]))
    return out


def fmt_eta(m):
    if m is None:
        return "–"
    h, mm = divmod(int(round(m)), 60)
    return f"{h}h{mm:02d}m" if h else f"{mm}m"


def frame():
    rows = []
    for name, log, known in JOBS:
        p = progress(log, known)
        if p is None:
            t, _ = finish_time(name, None)
            rows.append((name, 0.0, f"waiting · {fmt_when(t)} (plan)"))
            continue
        pct = p["done"] / p["total"] if p["total"] else 0
        t, how = finish_time(name, p)
        txt = "done ✓" if p["queue_done"] else f"{p['done']}/{p['total']} runs · {fmt_when(t)} ({how})"
        rows.append((name, pct, txt))
    ends = [finish_time(n, progress(l, k))[0] for n, l, k in JOBS]
    rows.append(("ALL EXPERIMENTS", 0.0, fmt_when(max(ends))))
    try:
        last = [ln for ln in (RES / "duty.log").read_text().splitlines() if ln.strip()][-1]
        rows.append(("Cooling cycle (2 h run / 30 min rest)", 0.0, last[11:]))
    except Exception:
        rows.append(("Cooling cycle", 0.0, "not running"))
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
    W, H = 600, 900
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
    for _ in range(len(JOBS) + 2):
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
