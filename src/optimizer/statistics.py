"""Table/column statistics, histograms and cardinality estimation.

Collected by ``analyze``-style passes over in-memory rows and used by the
optimizer to estimate how many rows a predicate will return (selectivity).
Estimates follow the usual textbook/PostgreSQL-flavoured rules:

* equality: most-common-value frequency if the value is an MCV, else
  ``(1 - null_frac - mcv_mass) / (ndistinct - n_mcv)``;
* range: histogram interpolation (equi-depth preferred), else a uniform
  assumption between min and max;
* AND/OR/NOT/IN: independence assumption;
* joins: ``|R| * |S| / max(ndistinct_R, ndistinct_S)`` for equijoins.
"""
from __future__ import annotations

import bisect
import hashlib
import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional


# --------------------------------------------------------------------------
# Histograms
# --------------------------------------------------------------------------
@dataclass
class Histogram:
    """Equi-width or equi-depth histogram over a numeric column.

    ``bounds`` has ``len(counts) + 1`` entries; bucket i covers
    ``[bounds[i], bounds[i+1])`` (last bucket inclusive) and holds
    ``counts[i]`` rows.  Equi-depth buckets hold ~equal counts with
    varying widths; equi-width buckets have equal widths.
    """

    bounds: list
    counts: list
    kind: str = "equi-depth"

    @property
    def total(self) -> int:
        return sum(self.counts)

    @property
    def buckets(self) -> int:
        return len(self.counts)

    @classmethod
    def equi_width(cls, values: list, buckets: int = 10) -> "Histogram":
        vals = sorted(v for v in values if v is not None)
        if not vals:
            return cls([], [], "equi-width")
        lo, hi = vals[0], vals[-1]
        if lo == hi:
            return cls([lo, hi], [len(vals)], "equi-width")
        width = (hi - lo) / buckets
        bounds = [lo + i * width for i in range(buckets)] + [hi]
        counts = [0] * buckets
        for v in vals:
            i = min(int((v - lo) / width), buckets - 1)
            counts[i] += 1
        return cls(bounds, counts, "equi-width")

    @classmethod
    def equi_depth(cls, values: list, buckets: int = 10) -> "Histogram":
        vals = sorted(v for v in values if v is not None)
        if not vals:
            return cls([], [], "equi-depth")
        buckets = max(1, min(buckets, len(vals)))
        bounds, counts = [vals[0]], []
        per = len(vals) / buckets
        start = 0
        for b in range(buckets):
            end = len(vals) if b == buckets - 1 else round((b + 1) * per)
            end = max(end, start + 1)
            counts.append(end - start)
            bounds.append(vals[end - 1] if b == buckets - 1 else vals[end])
            start = end
            if start >= len(vals):
                break
        return cls(bounds, counts, "equi-depth")

    def fraction_below(self, x) -> float:
        """Estimated fraction of values < x (linear within a bucket)."""
        if not self.counts or self.total == 0:
            return 0.0
        if x <= self.bounds[0]:
            return 0.0
        if x > self.bounds[-1]:
            return 1.0
        i = bisect.bisect_right(self.bounds, x) - 1
        i = min(i, len(self.counts) - 1)
        below = sum(self.counts[:i])
        lo, hi = self.bounds[i], self.bounds[i + 1]
        if hi > lo:
            below += self.counts[i] * (x - lo) / (hi - lo)
        else:
            below += self.counts[i]
        return min(1.0, below / self.total)

    def fraction_between(self, lo, hi) -> float:
        """Estimated fraction with lo <= v <= hi."""
        if hi is not None and lo is not None and hi < lo:
            return 0.0
        upper = 1.0 if hi is None else self.fraction_below(hi)
        # fraction_below(hi) excludes values == hi; for a continuous
        # estimate that is negligible, and it keeps <= consistent.
        lower = 0.0 if lo is None else self.fraction_below(lo)
        return max(0.0, upper - lower)


# --------------------------------------------------------------------------
# Distinct-count estimation (HyperLogLog)
# --------------------------------------------------------------------------
class HyperLogLog:
    """HyperLogLog distinct counter (p=12 -> 4096 registers, ~1.6% error)."""

    def __init__(self, p: int = 12):
        if not 4 <= p <= 18:
            raise ValueError("p must be in [4, 18]")
        self.p = p
        self.m = 1 << p
        self.registers = bytearray(self.m)

    def add(self, value) -> None:
        h = int.from_bytes(
            hashlib.sha1(repr(value).encode()).digest()[:8], "big")
        idx = h >> (64 - self.p)
        w = (h << self.p) & ((1 << 64) - 1)
        rank = 65 - w.bit_length() if w else 64 - self.p + 1
        if rank > self.registers[idx]:
            self.registers[idx] = rank

    def estimate(self) -> float:
        m = self.m
        alpha = {16: 0.673, 32: 0.697, 64: 0.709}.get(m, 0.7213 / (1 + 1.079 / m))
        inv = sum(2.0 ** -r for r in self.registers)
        est = alpha * m * m / inv
        zeros = self.registers.count(0)
        if est <= 2.5 * m and zeros:            # small-range correction
            est = m * math.log(m / zeros)
        return est


# --------------------------------------------------------------------------
# Column / table statistics
# --------------------------------------------------------------------------
@dataclass
class ColumnStats:
    name: str
    row_count: int = 0
    null_count: int = 0
    ndistinct: int = 0
    min_value: Any = None
    max_value: Any = None
    avg_width: float = 8.0                 # average stored bytes
    mcv: list = field(default_factory=list)        # [(value, frequency 0..1)]
    histogram: Optional[Histogram] = None

    @property
    def null_frac(self) -> float:
        return self.null_count / self.row_count if self.row_count else 0.0

    @property
    def mcv_mass(self) -> float:
        return sum(f for _, f in self.mcv)

    def mcv_frequency(self, value) -> Optional[float]:
        for v, f in self.mcv:
            if v == value:
                return f
        return None

    @classmethod
    def from_values(cls, name: str, values: list, mcv_limit: int = 10,
                    histogram_buckets: int = 20) -> "ColumnStats":
        non_null = [v for v in values if v is not None]
        stats = cls(name=name, row_count=len(values),
                    null_count=len(values) - len(non_null))
        if not non_null:
            return stats
        counter = Counter(non_null)
        stats.ndistinct = len(counter)
        try:
            stats.min_value, stats.max_value = min(non_null), max(non_null)
        except TypeError:
            pass
        sample = non_null[::max(1, len(non_null) // 1000)][:1000]
        stats.avg_width = sum(len(repr(v)) for v in sample) / len(sample)
        # Keep MCVs only when they beat the uniform expectation clearly.
        uniform = 1.0 / stats.ndistinct
        stats.mcv = [(v, c / len(values)) for v, c in counter.most_common(mcv_limit)
                     if c / len(non_null) > 1.5 * uniform]
        if all(isinstance(v, (int, float)) and not isinstance(v, bool)
               for v in non_null):
            stats.histogram = Histogram.equi_depth(non_null, histogram_buckets)
        return stats

    # -- selectivity of single-column predicates ---------------------------
    def selectivity_eq(self, value) -> float:
        if value is None:
            return self.null_frac
        freq = self.mcv_frequency(value)
        if freq is not None:
            return freq
        remaining_rows = max(0.0, 1.0 - self.null_frac - self.mcv_mass)
        remaining_distinct = max(1, self.ndistinct - len(self.mcv))
        return remaining_rows / remaining_distinct

    def selectivity_range(self, lo=None, hi=None,
                          lo_inclusive: bool = True,
                          hi_inclusive: bool = True) -> float:
        """Fraction of rows with lo (</<=) col (</<=) hi. NULLs never match."""
        non_null = 1.0 - self.null_frac
        if self.histogram is not None and self.histogram.total:
            frac = self.histogram.fraction_between(lo, hi)
            # A strict bound excludes the boundary value itself; approximate
            # that with one equality selectivity when the bound is an MCV.
            if lo is not None and not lo_inclusive:
                frac -= min(frac, self.selectivity_eq(lo))
            if hi is not None and not hi_inclusive:
                frac -= min(frac, self.selectivity_eq(hi))
            return max(0.0, min(non_null, frac * non_null))
        if (isinstance(self.min_value, (int, float))
                and isinstance(self.max_value, (int, float))
                and self.max_value > self.min_value):
            span = self.max_value - self.min_value
            lo_v = self.min_value if lo is None else max(lo, self.min_value)
            hi_v = self.max_value if hi is None else min(hi, self.max_value)
            return max(0.0, (hi_v - lo_v) / span) * non_null
        return non_null / 3.0     # default range selectivity (no stats)


@dataclass
class IndexInfo:
    name: str
    columns: list
    index_type: str = "btree"       # btree | hash | bitmap | composite
    unique: bool = False
    pages: int = 0                  # 0 = unknown / derive from rows


@dataclass
class TableStats:
    name: str
    row_count: int = 0
    page_count: int = 0
    columns: dict = field(default_factory=dict)     # name -> ColumnStats
    indexes: list = field(default_factory=list)     # list[IndexInfo]
    row_width: float = 64.0

    @classmethod
    def from_rows(cls, name: str, rows: list, page_size: int = 8192,
                  indexes: Optional[list] = None) -> "TableStats":
        cols: dict[str, list] = {}
        for row in rows:
            for k, v in row.items():
                cols.setdefault(k, []).append(v)
        table = cls(name=name, row_count=len(rows),
                    indexes=list(indexes or []))
        table.columns = {c: ColumnStats.from_values(c, vals)
                         for c, vals in cols.items()}
        table.row_width = sum(c.avg_width for c in table.columns.values()) or 64.0
        table.page_count = max(1, math.ceil(len(rows) * table.row_width / page_size)) \
            if rows else 0
        return table

    def column(self, name: str) -> ColumnStats:
        if name in self.columns:
            return self.columns[name]
        # Unknown column: fabricate weak defaults (10% distinct).
        return ColumnStats(name=name, row_count=self.row_count,
                           ndistinct=max(1, self.row_count // 10))

    def indexes_on(self, column: str) -> list:
        """Indexes whose leading column is ``column`` (usable for it)."""
        return [ix for ix in self.indexes if ix.columns and ix.columns[0] == column]


# --------------------------------------------------------------------------
# Cardinality estimation over predicates / joins
# --------------------------------------------------------------------------
def clamp_rows(rows: float, table_rows: Optional[float] = None) -> float:
    rows = max(1.0, rows)
    if table_rows:
        rows = min(rows, float(table_rows))
    return rows


class CardinalityEstimator:
    """Selectivity/cardinality for the expression trees in ``plan.py``.

    Duck-typed on node class names to avoid a circular import.
    """

    DEFAULT_EQ = 0.005
    DEFAULT_RANGE = 1.0 / 3.0
    DEFAULT_NEQ = 0.9
    DEFAULT_LIKE_PREFIX = 0.005

    def __init__(self, catalog: dict):
        self.catalog = catalog          # table name -> TableStats

    def selectivity(self, expr, table: Optional[str] = None) -> float:
        """Fraction of rows of ``table`` satisfying ``expr`` (0..1)."""
        if expr is None:
            return 1.0
        kind = type(expr).__name__
        if kind == "And":
            sel = 1.0
            for part in expr.parts:
                sel *= self.selectivity(part, table)
            return sel
        if kind == "Or":
            sel = 0.0
            for part in expr.parts:
                s = self.selectivity(part, table)
                sel = sel + s - sel * s
            return min(1.0, sel)
        if kind == "Not":
            return max(0.0, 1.0 - self.selectivity(expr.inner, table))
        if kind == "Literal":
            return 1.0 if expr.value else 0.0
        if kind == "IsNull":
            col = self._column(expr.column, table)
            return col.null_frac if col else 0.01
        if kind == "InList":
            col = self._column(expr.column, table)
            if col is None:
                return min(1.0, len(expr.values) * self.DEFAULT_EQ)
            return min(1.0, sum(col.selectivity_eq(v) for v in expr.values))
        if kind == "Compare":
            return self._compare_selectivity(expr, table)
        return 0.1

    def _column(self, column, table) -> Optional[ColumnStats]:
        name = getattr(column, "name", column)
        tbl = getattr(column, "table", None) or table
        if tbl and tbl in self.catalog:
            return self.catalog[tbl].column(name)
        for stats in self.catalog.values():     # unqualified: first match
            if name in stats.columns:
                return stats.columns[name]
        return None

    def _compare_selectivity(self, expr, table) -> float:
        left, right, op = expr.left, expr.right, expr.op
        # Normalise to  column <op> literal
        flip = {"<": ">", ">": "<", "<=": ">=", ">=": "<=", "=": "=", "!=": "!="}
        if type(left).__name__ == "Literal" and type(right).__name__ == "Column":
            left, right, op = right, left, flip[op]
        if type(left).__name__ == "Column" and type(right).__name__ == "Literal":
            col = self._column(left, table)
            value = right.value
            if col is None:
                return {"=": self.DEFAULT_EQ, "!=": self.DEFAULT_NEQ}.get(
                    op, self.DEFAULT_RANGE)
            if op == "=":
                return col.selectivity_eq(value)
            if op == "!=":
                return max(0.0, 1.0 - col.null_frac - col.selectivity_eq(value))
            if op in ("<", "<="):
                return col.selectivity_range(hi=value, hi_inclusive=(op == "<="))
            if op in (">", ">="):
                return col.selectivity_range(lo=value, lo_inclusive=(op == ">="))
        if type(left).__name__ == "Column" and type(right).__name__ == "Column":
            # Column = column (join predicate handled separately); within one
            # table use 1/max(ndistinct).
            a, b = self._column(left, table), self._column(right, table)
            if op == "=" and a and b:
                return 1.0 / max(1, a.ndistinct, b.ndistinct)
            return self.DEFAULT_RANGE if op != "=" else self.DEFAULT_EQ
        return 0.1

    def estimate_rows(self, expr, table: str) -> float:
        stats = self.catalog.get(table)
        base = stats.row_count if stats else 1000
        return clamp_rows(base * self.selectivity(expr, table), base)

    def join_rows(self, left_rows: float, right_rows: float,
                  left_col=None, right_col=None,
                  left_table: Optional[str] = None,
                  right_table: Optional[str] = None) -> float:
        """Equijoin cardinality: |R|*|S| / max(ndistinct_R, ndistinct_S)."""
        nd_l = nd_r = None
        if left_col is not None:
            col = self._column(left_col, left_table)
            nd_l = col.ndistinct if col else None
        if right_col is not None:
            col = self._column(right_col, right_table)
            nd_r = col.ndistinct if col else None
        denom = max(nd_l or 0, nd_r or 0)
        if denom <= 0:
            denom = max(left_rows, right_rows, 1)
        return clamp_rows(left_rows * right_rows / denom)
