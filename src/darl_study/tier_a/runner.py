"""Tier A experiment runner: settings x arms x seeds, resumable, parallel.

Experiment JSON::

    {"name": ..., "seeds": {"start": 0, "count": 50},
     "settings": [{"name": "S1", "target": "abs", "n_layers": 10, "width": 2}, ...],
     "train": {...overrides of core.DEFAULT_TRAIN...},
     "tuned_slopes": "configs/tier_a/tuned_slopes.json",     (optional)
     "arms": [{"name": "ReLU-He", "activation": "relu", "init": "he"},
              {"name": "LReLU-tuned", "activation": "leaky_relu", "act_kwargs": {"negative_slope": "@tuned"}},
              {"name": "ReLU-ReDo", "activation": "relu", "redo": true},
              {"name": "Ctl-SlopeMatched", "control": "slope_matched", "source": "DARL-B"},
              {"name": "Ctl-Frozen", "control": "frozen", "source": "DARL-B"}, ...]}

Paired controls (proposal Sec. 3.5) are built per (setting, seed) from the
source arm's result for the SAME seed, so they share its initial weights and
batch order; they run in a second phase after all source runs.

Output: results/tier_a/<name>/<setting>/<arm>/seed_0000.json. A run is skipped
if its file exists with the same spec hash.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from darl_study.tier_a.core import spec_hash, train_run

REPO = Path(__file__).resolve().parents[3]


def load(path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text())


def exp_root(exp: Dict[str, Any]) -> Path:
    return REPO / exp.get("results_root", "results/tier_a") / exp["name"]


def result_path(exp, setting: str, arm: str, seed: int) -> Path:
    return exp_root(exp) / setting / arm / f"seed_{seed:04d}.json"


def _resolve_arm(exp, arm: Dict[str, Any], setting: Dict[str, Any], seed: int) -> Optional[Dict[str, Any]]:
    """Concrete arm dict for this run; None if a control's source run is unusable."""
    arm = json.loads(json.dumps(arm))
    kind = arm.pop("control", None)
    if kind is None:
        kw = arm.get("act_kwargs", {})
        if kw.get("negative_slope") == "@tuned":
            kw["negative_slope"] = load(REPO / exp["tuned_slopes"])["slopes"][setting["name"]]
        arm.setdefault("init", "he")
        return arm
    src_arm = next(a for a in exp["arms"] if a["name"] == arm["source"])
    src = result_path(exp, setting["name"], src_arm["name"], seed)
    if not src.exists():
        return None
    r = load(src)
    if r["status"] != "completed":
        return None
    init = src_arm.get("init", "he")
    if kind == "slope_matched":  # Sec. 3.5(a): per-layer mean over units and steps
        return {"name": arm["name"], "activation": "leaky_relu", "init": init,
                "act_kwargs": {"negative_slopes": r["darl"]["alpha_time_mean_layers"]},
                "source": arm["source"]}
    if kind == "frozen":  # Sec. 3.5(b): each unit's final slope alpha_j(T), from step 0
        kw = {k: v for k, v in src_arm.get("act_kwargs", {}).items() if k not in ("control",)}
        kw["frozen_alpha_layers"] = r["darl"]["alpha_final"]
        return {"name": arm["name"], "activation": "darl", "init": init, "act_kwargs": kw,
                "source": arm["source"]}
    raise ValueError(f"unknown control {kind!r}")


def _job(args):
    spec, out = args
    res = train_run(spec)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(res))
    os.replace(tmp, out)
    f = res.get("final") or {}
    return (f"{spec['setting']['name']:<10} {spec['arm']['name']:<18} seed {spec['seed']:4d}  "
            f"{res['status']:<9} dead={f.get('dead_frac', float('nan')):.3f} "
            f"mse={f.get('test_mse', float('nan')):.2e} coll={f.get('collapsed', '-')}  "
            f"{res['wall_seconds']:.0f}s")


def plan(exp, phase: int, settings=None, arms=None) -> List:
    jobs, missing = [], 0
    seeds = range(exp["seeds"]["start"], exp["seeds"]["start"] + exp["seeds"]["count"])
    for st in exp["settings"]:
        if settings and st["name"] not in settings:
            continue
        for arm in exp["arms"]:
            if arms and arm["name"] not in arms:
                continue
            if (("control" in arm) and arm["control"] in ("slope_matched", "frozen")) != (phase == 2):
                continue
            for seed in seeds:
                concrete = _resolve_arm(exp, arm, st, seed)
                if concrete is None:
                    missing += 1
                    continue
                spec = {"setting": st, "arm": concrete, "seed": seed, "train": exp.get("train", {})}
                out = result_path(exp, st["name"], arm["name"], seed)
                if out.exists():
                    try:
                        if load(out)["spec_hash"] == spec_hash(spec):
                            continue
                    except (json.JSONDecodeError, KeyError):
                        pass
                jobs.append((spec, str(out)))
    return jobs, missing


def run(exp_path, workers: int = max(1, (os.cpu_count() or 2) - 1), settings=None, arms=None,
        dry_run: bool = False) -> None:
    exp = load(exp_path)
    root = exp_root(exp)
    root.mkdir(parents=True, exist_ok=True)
    (root / "experiment.json").write_text(json.dumps(exp, indent=2))
    for phase in (1, 2):
        jobs, missing = plan(exp, phase, settings, arms)
        # longest first: deeper/wider settings, so the pool drains evenly
        jobs.sort(key=lambda j: -j[0]["setting"]["n_layers"] * j[0]["setting"]["width"])
        print(f"[{exp['name']}] phase {phase}: {len(jobs)} runs to do"
              + (f", {missing} skipped (source run missing/nonfinite)" if missing else ""), flush=True)
        if dry_run or not jobs:
            continue
        t0, done = time.time(), 0
        ctx = mp.get_context("spawn")
        with ctx.Pool(workers, maxtasksperchild=50) as pool:
            for line in pool.imap_unordered(_job, jobs):
                done += 1
                el = time.time() - t0
                eta = el / done * (len(jobs) - done)
                print(f"[{done:5d}/{len(jobs)}] {line}  | elapsed {el / 60:.1f}m eta {eta / 60:.1f}m", flush=True)
