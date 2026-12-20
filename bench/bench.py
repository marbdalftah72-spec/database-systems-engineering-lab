#!/usr/bin/env python3
"""Mega 5/5 -- Database + OS: insert/query benchmark harness.

Pure stdlib.  Runs against the integrated engine when a sibling part
provides one, and otherwise against :class:`StandaloneEngine` (a sorted-key
store built on ``bisect``) so the harness always works standalone:

    python3 bench/bench.py --rows 5000 --queries 2000
    python3 bench/bench.py --rows 1000 --json --output bench.json
    python3 cli.py bench --rows 5000

Integrated-engine contract (any one of these is enough):
  * module ``engine`` / ``database`` / ``db`` / ``storage`` / ``btree``
    in the project root (or ``src/``) exposing ``Database`` / ``Engine`` /
    ``BPlusTree`` / ``BTree`` with ``insert(k, v)`` (or ``put``) and
    ``get(k)`` (or ``search`` / ``lookup``); optional ``range_query`` /
    ``scan`` for range queries (falls back to repeated point lookups).
"""
from __future__ import annotations

import argparse
import bisect
import importlib
import json
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

PROJECT_DIR = Path(__file__).resolve().parent.parent


# --------------------------------------------------------------------------
# Standalone fallback engine
# --------------------------------------------------------------------------
class StandaloneEngine:
    """Sorted-key store: dict payload + bisect-maintained key list.

    Point lookup is O(1) via the dict; range scan is O(log n + k) via
    bisect on the sorted keys -- a fair stand-in for a B+tree leaf chain.
    """

    name = "standalone-fallback"

    def __init__(self) -> None:
        self._data: dict[int, Any] = {}
        self._keys: list[int] = []

    def insert(self, key: int, value: Any) -> None:
        if key not in self._data:
            bisect.insort(self._keys, key)
        self._data[key] = value

    put = insert

    def get(self, key: int) -> Any:
        return self._data.get(key)

    search = get
    lookup = get

    def delete(self, key: int) -> bool:
        if key not in self._data:
            return False
        del self._data[key]
        idx = bisect.bisect_left(self._keys, key)
        if idx < len(self._keys) and self._keys[idx] == key:
            del self._keys[idx]
        return True

    def range_query(self, lo: int, hi: int) -> list[tuple[int, Any]]:
        start = bisect.bisect_left(self._keys, lo)
        stop = bisect.bisect_right(self._keys, hi)
        return [(k, self._data[k]) for k in self._keys[start:stop]]

    scan = range_query

    def __len__(self) -> int:
        return len(self._data)

    def __contains__(self, key: int) -> bool:
        return key in self._data


# --------------------------------------------------------------------------
# Integrated-engine discovery
# --------------------------------------------------------------------------
class _EngineAdapter:
    """Normalise any integrated engine to insert/get/range_query."""

    def __init__(self, instance: Any, name: str) -> None:
        self._obj = instance
        self.name = name
        self._insert = self._pick("insert", "put", "set", "__setitem__")
        self._get = self._pick("get", "search", "lookup", "__getitem__")
        self._range = self._pick("range_query", "range_scan", "scan", "range")

    def _pick(self, *names: str) -> Optional[Callable]:
        for name in names:
            fn = getattr(self._obj, name, None)
            if callable(fn):
                return fn
        return None

    @property
    def usable(self) -> bool:
        return self._insert is not None and self._get is not None

    def insert(self, key: int, value: Any) -> None:
        self._insert(key, value)

    def get(self, key: int) -> Any:
        try:
            return self._get(key)
        except KeyError:
            return None

    def range_query(self, lo: int, hi: int) -> list:
        if self._range is not None:
            try:
                return list(self._range(lo, hi))
            except TypeError:
                pass  # signature mismatch -> point-lookup fallback below
        return [(k, self.get(k)) for k in range(lo, hi + 1)
                if self.get(k) is not None]


def try_load_integrated_engine() -> Optional[_EngineAdapter]:
    """Best-effort discovery; returns None when nothing usable is present."""
    for path in (str(PROJECT_DIR), str(PROJECT_DIR / "src")):
        if Path(path).is_dir() and path not in sys.path:
            sys.path.insert(0, path)
    for mod_name in ("engine", "database", "db", "storage", "btree", "bplus_tree"):
        try:
            module = importlib.import_module(mod_name)
        except Exception:
            continue
        for cls_name in ("Database", "Engine", "BPlusTree", "BTree", "Store"):
            cls = getattr(module, cls_name, None)
            if cls is None:
                continue
            try:
                adapter = _EngineAdapter(cls(), f"{mod_name}.{cls_name}")
            except Exception:
                continue
            if adapter.usable:
                return adapter
    return None


def make_engine(prefer: str = "auto") -> Any:
    """``prefer``: 'auto' (integrated if present), 'standalone', 'integrated'."""
    if prefer == "standalone":
        return StandaloneEngine()
    integrated = try_load_integrated_engine()
    if integrated is not None:
        return integrated
    if prefer == "integrated":
        raise RuntimeError(
            "no integrated engine found (engine/database/db/storage/btree); "
            "use --engine standalone or finish the engine part first")
    return StandaloneEngine()


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------
def percentile(values: Sequence[float], pct: float) -> float:
    """Nearest-rank percentile; ``pct`` in [0, 100]. Empty input -> 0.0."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if pct <= 0:
        return ordered[0]
    rank = max(1, int(round(pct / 100.0 * len(ordered))))
    return ordered[min(rank, len(ordered)) - 1]


def summarize(latencies_ms: Sequence[float]) -> dict[str, Any]:
    count = len(latencies_ms)
    total_s = sum(latencies_ms) / 1000.0
    return {
        "count": count,
        "total_s": round(total_s, 6),
        "ops_per_sec": round(count / total_s, 1) if total_s > 0 else float("inf"),
        "mean_ms": round(statistics.fmean(latencies_ms), 4) if count else 0.0,
        "p50_ms": round(percentile(latencies_ms, 50), 4),
        "p95_ms": round(percentile(latencies_ms, 95), 4),
        "p99_ms": round(percentile(latencies_ms, 99), 4),
        "min_ms": round(min(latencies_ms), 4) if count else 0.0,
        "max_ms": round(max(latencies_ms), 4) if count else 0.0,
    }


def _timed(fn: Callable[[], Any]) -> float:
    """Run ``fn`` once, return elapsed milliseconds."""
    start = time.perf_counter_ns()
    fn()
    return (time.perf_counter_ns() - start) / 1e6


# --------------------------------------------------------------------------
# Benchmark
# --------------------------------------------------------------------------
def run_benchmark(rows: int = 5000, queries: int = 2000, seed: int = 42,
                  engine: Any = None, range_width: int = 50) -> dict[str, Any]:
    """Measure inserts, point queries and range queries.

    Keys are a seeded shuffle of ``0..rows-1`` (random B+tree insertion
    order); point queries hit a seeded mix of present keys.  Returns a
    JSON-serialisable dict; see :func:`format_report` for a text table.
    """
    if rows <= 0 or queries <= 0:
        raise ValueError("rows and queries must be positive")
    rng = random.Random(seed)
    eng = engine if engine is not None else make_engine("auto")
    keys = list(range(rows))
    rng.shuffle(keys)

    insert_ms = [_timed(lambda k=k: eng.insert(k, f"value-{k}")) for k in keys]

    probe_keys = [rng.randrange(rows) for _ in range(queries)]
    hits = 0

    def point(k: int) -> None:
        nonlocal hits
        if eng.get(k) is not None:
            hits += 1

    point_ms = [_timed(lambda k=k: point(k)) for k in probe_keys]

    range_count = max(10, queries // 10)
    scanned = 0

    def scan(lo: int) -> None:
        nonlocal scanned
        scanned += len(eng.range_query(lo, lo + range_width - 1))

    range_ms = [_timed(lambda lo=rng.randrange(max(1, rows - range_width)):
                        scan(lo)) for _ in range(range_count)]

    return {
        "engine": getattr(eng, "name", type(eng).__name__),
        "rows": rows,
        "queries": queries,
        "seed": seed,
        "range_width": range_width,
        "inserts": summarize(insert_ms),
        "point_queries": {**summarize(point_ms), "hits": hits},
        "range_queries": {**summarize(range_ms), "rows_scanned": scanned},
    }


def format_report(result: dict[str, Any]) -> str:
    lines = [
        f"Benchmark / قياس الأداء  engine={result['engine']}  "
        f"rows={result['rows']}  queries={result['queries']}  seed={result['seed']}",
        f"{'phase':<16}{'count':>8}{'ops/s':>12}{'mean ms':>10}"
        f"{'p50 ms':>10}{'p95 ms':>10}{'p99 ms':>10}",
        "-" * 76,
    ]
    for phase in ("inserts", "point_queries", "range_queries"):
        s = result[phase]
        lines.append(
            f"{phase:<16}{s['count']:>8}{s['ops_per_sec']:>12,.1f}"
            f"{s['mean_ms']:>10.4f}{s['p50_ms']:>10.4f}"
            f"{s['p95_ms']:>10.4f}{s['p99_ms']:>10.4f}")
    lines.append(
        f"point hits={result['point_queries'].get('hits', 0)}/"
        f"{result['point_queries']['count']}  "
        f"range rows scanned={result['range_queries'].get('rows_scanned', 0)}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bench.py",
        description="Insert/query benchmark / قياس أداء الإدخال والاستعلام")
    parser.add_argument("--rows", type=int, default=5000)
    parser.add_argument("--queries", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--range-width", type=int, default=50)
    parser.add_argument("--engine", choices=("auto", "standalone", "integrated"),
                        default="auto")
    parser.add_argument("--json", action="store_true", help="print JSON")
    parser.add_argument("--output", metavar="PATH",
                        help="also write the JSON result to PATH")
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        engine = make_engine(args.engine)
    except RuntimeError as exc:
        print(f"Error / خطأ: {exc}", file=sys.stderr)
        return 1
    result = run_benchmark(rows=args.rows, queries=args.queries, seed=args.seed,
                           engine=engine, range_width=args.range_width)
    if args.output:
        Path(args.output).write_text(
            json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False) if args.json
          else format_report(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
