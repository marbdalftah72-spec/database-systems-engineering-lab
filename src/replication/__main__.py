"""CLI demo: run every chaos scenario and print measured numbers.

Usage:  PYTHONPATH=src python3 -m replication [--seed N]
"""
from __future__ import annotations

import argparse
import json

from .chaos import run_all


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    reports = run_all(seed=args.seed)
    for name, report in reports.items():
        print(f"=== {name} (seed={args.seed}) ===")
        trimmed = {k: v for k, v in report.items() if k != "metrics"}
        print(json.dumps(trimmed, indent=2, default=str))
        metrics = report.get("metrics")
        if metrics:
            print("  commit latency ticks:", metrics["commit_latency_ticks"])
            print("  ack delay ticks:     ", metrics["ack_delay_ticks"])
            print("  max lag entries ever:", metrics["max_lag_entries_ever"])
    print("\nAll times are simulation ticks, not wall-clock seconds.")


if __name__ == "__main__":
    main()
