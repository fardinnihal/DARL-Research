"""Run a Tier A experiment (resumable: finished runs are skipped).

    python scripts/tier_a_run.py --config configs/tier_a/main.json --workers 11
    python scripts/tier_a_run.py --config configs/tier_a/main.json --dry-run
"""
import argparse
import os

from darl_study.tier_a.runner import run

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--settings", nargs="+")
    ap.add_argument("--arms", nargs="+")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    run(a.config, a.workers, a.settings, a.arms, a.dry_run)
