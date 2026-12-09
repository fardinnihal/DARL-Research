"""Generic resumable runner for Tiers B and C.

    python scripts/tier_run.py --tier c --tasks permuted randlabel --arms ReLU DARL-B --seeds 0-9 --workers 4
    python scripts/tier_run.py --tier b --tasks plain bn --arms ReLU DARL-B --seeds 0-2 --workers 1

Results: results/tier_<tier>/<task>/<arm>/seed_XXXX.json; existing completed runs are skipped.
Extra keys for the spec (e.g. a shortened smoke schedule) go in --override as JSON.
"""
import argparse
import importlib
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
MODULES = {"b": "darl_study.tier_b.vision", "c": "darl_study.tier_c.plasticity", "d": "darl_study.tier_d.gpt", "rl": "darl_study.tier_rl.dqn", "rlc": "darl_study.tier_rl.continual", "ci": "darl_study.tier_ci.continual_imagenet"}


def _job(args):
    mod, spec, out = args
    res = importlib.import_module(mod).train_run(spec)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(res))
    os.replace(tmp, out)
    s = res.get("summary") or {}
    return (f"{spec['task']:<10} {spec['arm']:<14} seed {spec['seed']:3d} {res['status']:<9} "
            + " ".join(f"{k}={v:.3f}" for k, v in s.items() if isinstance(v, float))
            + f"  {res['wall_seconds']:.0f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", choices=MODULES, required=True)
    ap.add_argument("--tasks", nargs="+", required=True)
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--override", default="{}")
    ap.add_argument("--name", default=None, help="results subfolder (default tier_<tier>)")
    a = ap.parse_args()
    lo, hi = map(int, a.seeds.split("-"))
    root = REPO / "results" / (a.name or f"tier_{a.tier}")
    override = json.loads(a.override)
    jobs = []
    for task in a.tasks:
        for seed in range(lo, hi + 1):  # seed-major so partial results stay balanced across arms
            for arm in a.arms:
                out = root / task / arm / f"seed_{seed:04d}.json"
                spec = {"task": task, "arm": arm, "seed": seed, "override": override}
                if out.exists():
                    try:
                        r = json.loads(out.read_text())
                        if r["spec"] == spec and r["status"] == "completed":
                            continue
                    except (json.JSONDecodeError, KeyError):
                        pass
                jobs.append((MODULES[a.tier], spec, str(out)))
    print(f"[tier_{a.tier}] {len(jobs)} runs to do", flush=True)
    t0 = time.time()
    if a.workers == 1:
        it = map(_job, jobs)
    else:
        pool = mp.get_context("spawn").Pool(a.workers, maxtasksperchild=20)
        it = pool.imap(_job, jobs)
    for i, line in enumerate(it, 1):
        el = time.time() - t0
        print(f"[{i:4d}/{len(jobs)}] {line} | elapsed {el / 60:.1f}m eta {el / i * (len(jobs) - i) / 60:.1f}m", flush=True)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
