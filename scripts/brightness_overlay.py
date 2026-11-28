"""Small always-on-top brightness control for the built-in display (macOS).

    python scripts/brightness_overlay.py

Slider or -/+ buttons set the brightness. Built-in panels: real backlight. External
monitors: software dimming of the gamma curve (reset when the window closes); drag the window by its title to move it;
double-click the title to close.
"""
import ctypes
import ctypes.util
import tkinter as tk
from tkinter import font as tkfont

cg = ctypes.CDLL(ctypes.util.find_library("CoreGraphics"))
cg.CGMainDisplayID.restype = ctypes.c_uint32
cg.CGSetDisplayTransferByFormula.argtypes = [ctypes.c_uint32] + [ctypes.c_float] * 9
ds = ctypes.CDLL("/System/Library/PrivateFrameworks/DisplayServices.framework/DisplayServices")
ds.DisplayServicesSetBrightness.argtypes = [ctypes.c_uint32, ctypes.c_float]
ds.DisplayServicesGetBrightness.argtypes = [ctypes.c_uint32, ctypes.POINTER(ctypes.c_float)]
DISPLAY = cg.CGMainDisplayID()
_b = ctypes.c_float()
HARDWARE = ds.DisplayServicesGetBrightness(DISPLAY, ctypes.byref(_b)) == 0  # built-in panels only


def get_brightness(default=1.0):
    return _b.value if HARDWARE else default


def set_brightness(v):
    v = max(0.0, min(1.0, v))
    if HARDWARE:
        ds.DisplayServicesSetBrightness(DISPLAY, ctypes.c_float(v))
    else:  # external monitor: scale the gamma curve (software dimming), floor 5% so it never goes black
        top = 0.05 + 0.95 * v
        cg.CGSetDisplayTransferByFormula(DISPLAY, 0, top, 1, 0, top, 1, 0, top, 1)


def restore():
    if not HARDWARE:
        cg.CGDisplayRestoreColorSyncSettings()


BG, FG, DIM, ACC = "#14161b", "#e6e8ee", "#8a90a0", "#4c9aff"
root = tk.Tk()
root.title("Brightness")
root.attributes("-topmost", True)
root.attributes("-alpha", 0.93)
root.overrideredirect(True)
root.configure(bg=BG)
W, H = 300, 96
root.geometry(f"{W}x{H}+{root.winfo_screenwidth() - W - 24}+{root.winfo_screenheight() - H - 90}")
bold = tkfont.Font(family="Helvetica", size=12, weight="bold")
small = tkfont.Font(family="Menlo", size=10)

title = tk.Label(root, text="☀  Brightness", font=bold, fg=FG, bg=BG, anchor="w")
title.pack(fill="x", padx=12, pady=(8, 2))
drag = {}
title.bind("<ButtonPress-1>", lambda e: drag.update(x=e.x, y=e.y))
title.bind("<B1-Motion>", lambda e: root.geometry(f"+{e.x_root - drag['x'] - 12}+{e.y_root - drag['y'] - 8}"))
title.bind("<Double-Button-1>", lambda e: (restore(), root.destroy()))

row = tk.Frame(root, bg=BG)
row.pack(fill="x", padx=8)
val = tk.IntVar(value=int(round(get_brightness() * 100)))
pct = tk.Label(root, font=small, fg=DIM, bg=BG, anchor="w")


def apply(*_):
    set_brightness(val.get() / 100)
    mode = "" if HARDWARE else " (soft)"
    pct.config(text=f"{val.get()}%{mode} · drag title · double-click title to close")


def bump(d):
    val.set(max(0, min(100, val.get() + d)))
    apply()


tk.Button(row, text="–", width=2, command=lambda: bump(-10), highlightbackground=BG).pack(side="left")
tk.Scale(row, from_=0, to=100, orient="horizontal", variable=val, command=apply, showvalue=False,
         bg=BG, fg=FG, troughcolor="#262a33", activebackground=ACC, highlightthickness=0,
         bd=0, length=200).pack(side="left", padx=6, fill="x", expand=True)
tk.Button(row, text="+", width=2, command=lambda: bump(10), highlightbackground=BG).pack(side="left")
pct.pack(fill="x", padx=12, pady=(2, 6))
apply()
try:
    root.mainloop()
finally:
    restore()
