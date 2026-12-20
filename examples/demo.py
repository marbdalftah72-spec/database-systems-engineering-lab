#!/usr/bin/env python3
"""Runnable tour: B+tree storage + CPU scheduling. Zero dependencies.

    python3 examples/demo.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from oslab.scheduler import Process, fcfs, round_robin  # noqa: E402
from storage import BPlusTree  # noqa: E402


def btree_demo() -> None:
    print("== B+tree (order=4) ==")
    tree = BPlusTree(order=4)
    for key in (10, 20, 5, 6, 12, 30, 7, 17):
        tree.insert(key, f"row-{key}")
    print("len:", len(tree), "height:", tree.height, "valid:", tree.validate())
    print("search(12):", tree.search(12), "| search(99):", tree.search(99))
    print("range_scan(6, 17):", list(tree.range_scan(6, 17)))
    tree.delete(10)
    print("after delete(10), keys:", list(tree.keys()))


def scheduler_demo() -> None:
    print("\n== CPU scheduling ==")
    procs = [Process("P1", arrival=0, burst=5),
             Process("P2", arrival=1, burst=3),
             Process("P3", arrival=2, burst=8)]
    for name, result in (("FCFS", fcfs(procs)),
                         ("Round-Robin q=2", round_robin(procs, quantum=2))):
        print(f"{name}: avg waiting={result.avg_waiting:.2f} "
              f"avg turnaround={result.avg_turnaround:.2f} "
              f"utilization={result.cpu_utilization:.0%}")
        print(" ", result.gantt_str())


if __name__ == "__main__":
    btree_demo()
    scheduler_demo()
