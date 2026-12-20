"""Cost model: I/O + CPU costs in arbitrary units (PostgreSQL-flavoured
defaults: seq_page_cost=1, random_page_cost=4, cpu_tuple_cost=0.01)."""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class Cost:
    startup: float = 0.0
    total: float = 0.0
    rows: float = 0.0
    width: int = 64

    def __add__(self, other: "Cost") -> "Cost":
        return Cost(startup=self.startup + other.startup,
                    total=self.total + other.total,
                    rows=other.rows, width=other.width)


@dataclass
class CostModel:
    seq_page_cost: float = 1.0
    random_page_cost: float = 4.0
    cpu_tuple_cost: float = 0.01
    cpu_index_tuple_cost: float = 0.005
    cpu_operator_cost: float = 0.0025
    hash_build_cost_per_row: float = 0.01
    sort_cost_per_row_log: float = 0.01
    page_size: int = 8192
    index_fanout: int = 100          # entries per index page (approx)
    effective_cache_pages: int = 100_000

    # -- scans --------------------------------------------------------------
    def seq_scan(self, pages: int, rows: float, predicate_ops: int = 0) -> Cost:
        io = pages * self.seq_page_cost
        cpu = rows * (self.cpu_tuple_cost
                      + predicate_ops * self.cpu_operator_cost)
        return Cost(startup=0.0, total=io + cpu, rows=rows)

    def index_height(self, table_rows: float) -> int:
        if table_rows <= self.index_fanout:
            return 1
        return max(1, math.ceil(math.log(table_rows, self.index_fanout)))

    def index_scan(self, table_rows: float, table_pages: int,
                   matched_rows: float, index_only: bool = False,
                   correlation: float = 0.0) -> Cost:
        """Random heap fetches, discounted by index/heap correlation and by
        the chance a page is already cached (effective_cache_size effect)."""
        descent = self.index_height(table_rows) * self.random_page_cost
        index_pages = max(1.0, matched_rows / self.index_fanout)
        if index_only:
            heap_pages = 0.0
        else:
            heap_pages = self._pages_fetched(matched_rows, table_pages)
        # Correlated index -> heap accesses become near-sequential.
        per_page = self.random_page_cost - correlation * (
            self.random_page_cost - self.seq_page_cost)
        io = descent + index_pages * self.seq_page_cost + heap_pages * per_page
        cpu = matched_rows * (self.cpu_index_tuple_cost + self.cpu_tuple_cost)
        startup = descent
        return Cost(startup=startup, total=io + cpu, rows=matched_rows)

    def bitmap_scan(self, table_rows: float, table_pages: int,
                    matched_rows: float) -> Cost:
        """Bitmap heap scan: pages fetched once, in physical order, so the
        per-page cost interpolates between random and sequential."""
        descent = self.index_height(table_rows) * self.random_page_cost
        index_pages = max(1.0, matched_rows / self.index_fanout)
        heap_pages = self._pages_fetched(matched_rows, table_pages)
        # Mackert-Lohman style discount: as the bitmap covers more of the
        # table, fetching approaches sequential cost.
        frac = heap_pages / table_pages if table_pages else 0.0
        per_page = self.random_page_cost - frac * (
            self.random_page_cost - self.seq_page_cost)
        # Fixed bitmap setup (allocating + building the bitmap) is why a
        # bitmap scan never wins for a handful of rows.
        io = descent + self.random_page_cost \
            + index_pages * self.seq_page_cost + heap_pages * per_page
        cpu = matched_rows * (self.cpu_index_tuple_cost + self.cpu_tuple_cost)
        return Cost(startup=io * 0.5, total=io + cpu, rows=matched_rows)

    def _pages_fetched(self, matched_rows: float, table_pages: int) -> float:
        """Expected distinct heap pages touched by ``matched_rows`` random
        row fetches:  pages * (1 - (1 - 1/pages) ** rows)."""
        if table_pages <= 0 or matched_rows <= 0:
            return 0.0
        if matched_rows >= table_pages * 20:
            return float(table_pages)
        return table_pages * (1.0 - (1.0 - 1.0 / table_pages) ** matched_rows)

    # -- joins ----------------------------------------------------------------
    def nested_loop_join(self, outer: Cost, inner: Cost,
                         out_rows: float, indexed_inner: bool = False) -> Cost:
        """Inner rescanned (or index-probed) once per outer row."""
        inner_per = inner.total if not indexed_inner else inner.total
        total = outer.total + outer.rows * inner_per \
            + out_rows * self.cpu_tuple_cost
        return Cost(startup=outer.startup + inner.startup, total=total,
                    rows=out_rows)

    def hash_join(self, outer: Cost, inner: Cost, out_rows: float) -> Cost:
        """Build hash on the inner (smaller) side, probe with the outer."""
        build = inner.total + inner.rows * self.hash_build_cost_per_row
        probe = outer.total + outer.rows * (self.cpu_operator_cost
                                            + self.cpu_tuple_cost)
        return Cost(startup=build, total=build + probe
                    + out_rows * self.cpu_tuple_cost, rows=out_rows)

    def merge_join(self, left: Cost, right: Cost, out_rows: float,
                   left_sorted: bool = False, right_sorted: bool = False) -> Cost:
        total = left.total + right.total
        startup = left.startup + right.startup
        if not left_sorted:
            s = self.sort(left.rows, left.width)
            total += s.total
            startup += s.total
        if not right_sorted:
            s = self.sort(right.rows, right.width)
            total += s.total
            startup += s.total
        total += out_rows * self.cpu_tuple_cost
        return Cost(startup=startup, total=total, rows=out_rows)

    def best_join(self, left: Cost, right: Cost, out_rows: float,
                  has_equi_condition: bool = True,
                  left_sorted: bool = False,
                  right_sorted: bool = False) -> tuple:
        """Return (algorithm, Cost, swapped) for the cheapest join method.

        Hash joins need an equijoin condition; merge joins need a sortable
        (in)equality; nested loop always works and wins for tiny outers.
        ``swapped`` means the cheaper orientation puts ``right`` outside /
        builds the hash on ``left``.
        """
        candidates = []
        candidates.append(("nested_loop",
                           self.nested_loop_join(left, right, out_rows), False))
        candidates.append(("nested_loop",
                           self.nested_loop_join(right, left, out_rows), True))
        if has_equi_condition:
            # Build on the smaller side.
            if right.rows <= left.rows:
                candidates.append(("hash",
                                   self.hash_join(left, right, out_rows), False))
            else:
                candidates.append(("hash",
                                   self.hash_join(right, left, out_rows), True))
            candidates.append(("merge",
                               self.merge_join(left, right, out_rows,
                                               left_sorted, right_sorted),
                               False))
        return min(candidates, key=lambda c: c[1].total)

    # -- other operators --------------------------------------------------------
    def sort(self, rows: float, width: int = 64) -> Cost:
        if rows <= 1:
            return Cost(total=rows * self.cpu_tuple_cost, rows=rows, width=width)
        comparisons = rows * math.log2(rows)
        total = comparisons * self.sort_cost_per_row_log \
            + rows * self.cpu_tuple_cost
        # Spill to disk when the sort does not fit in work_mem (4 MB).
        bytes_needed = rows * width
        if bytes_needed > 4 * 1024 * 1024:
            pages = bytes_needed / self.page_size
            total += 2 * pages * self.seq_page_cost
        return Cost(startup=total, total=total, rows=rows, width=width)

    def aggregate(self, input_rows: float, groups: float,
                  hashed: bool = True) -> Cost:
        per_row = self.cpu_operator_cost + self.cpu_tuple_cost
        total = input_rows * per_row + groups * self.cpu_tuple_cost
        startup = total if hashed else 0.0
        return Cost(startup=startup, total=total, rows=groups)

    def filter(self, input_rows: float, out_rows: float,
               predicate_ops: int = 1) -> Cost:
        total = input_rows * predicate_ops * self.cpu_operator_cost
        return Cost(startup=0.0, total=total, rows=out_rows)

    def limit(self, child_total: float, child_rows: float,
              limit_rows: float) -> Cost:
        """A limit only pays for the fraction of the child it consumes
        (unless the child has a large startup cost, paid in full)."""
        frac = min(1.0, limit_rows / child_rows) if child_rows else 1.0
        return Cost(startup=0.0, total=child_total * frac, rows=limit_rows)
