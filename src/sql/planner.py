"""Query planner: turns a SELECT AST into a physical plan tree.

Decisions made here (and only here -- the executor follows the plan):

* **Seq scan vs index scan** for the base table: if a top-level AND
  conjunct of WHERE is ``indexed_col <op> literal`` (or the mirrored
  ``literal <op> indexed_col``) with op in ``=, <, <=, >, >=``, an
  :class:`IndexScan` is chosen; the most selective such conjunct
  wins (equality beats range).  Otherwise a :class:`SeqScan`.
* **Join order**: consecutive INNER/CROSS joins are reordered
  smallest-table-first (greedy, by estimated row count) so the
  driving side stays small.  LEFT/RIGHT/FULL joins keep their
  written order -- reordering them would change semantics.
* **Join algorithm**: hash join when the ON clause contains an
  equality between columns of the two sides and the combined size
  is non-trivial; nested-loop otherwise (and always for CROSS /
  non-equi conditions).

Costs are rough row-count based estimates, enough to compare plans
and to print a readable ``EXPLAIN`` tree via :meth:`Plan.explain`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from . import ast_nodes as ast
from .interfaces import TableStats

_RANGE_SELECTIVITY = 0.25
_HASH_JOIN_MIN_ROWS = 16
_FLIP_OP = {"<": ">", ">": "<", "<=": ">=", ">=": "<=", "=": "="}


# --------------------------------------------------------------------------
# Plan nodes
# --------------------------------------------------------------------------
@dataclass
class Plan:
    kind: str
    detail: str = ""
    children: list = field(default_factory=list)
    est_rows: float = 0.0
    est_cost: float = 0.0
    # payload used by the executor
    table: Optional[str] = None        # base table name (scans)
    alias: Optional[str] = None
    index_name: Optional[str] = None
    index_column: Optional[str] = None
    index_op: Optional[str] = None
    index_value: object = None
    join_kind: Optional[str] = None
    join_algo: Optional[str] = None    # "hash" | "nested_loop"
    on: Optional[ast.Expr] = None

    def explain(self, indent: int = 0) -> str:
        head = "  " * indent + self.kind
        if self.detail:
            head += f" {self.detail}"
        head += f"  (est_rows={self.est_rows:.0f} cost={self.est_cost:.1f})"
        lines = [head]
        for child in self.children:
            lines.append(child.explain(indent + 1))
        return "\n".join(lines)

    def find(self, kind: str) -> Optional["Plan"]:
        """First node of *kind* in this tree (depth-first), or None."""
        if self.kind == kind:
            return self
        for child in self.children:
            found = child.find(kind)
            if found is not None:
                return found
        return None

    def kinds(self) -> list:
        out = [self.kind]
        for child in self.children:
            out.extend(child.kinds())
        return out


# --------------------------------------------------------------------------
# Predicate analysis helpers
# --------------------------------------------------------------------------
def indexable_conjuncts(where: Optional[ast.Expr], stats: TableStats,
                        qualifier: str) -> list:
    """Return [(selectivity, column, op, value, index_name), ...] for
    conjuncts an index on the base table could serve, best first."""
    out = []
    for conj in ast.conjuncts(where):
        if not isinstance(conj, ast.BinaryOp) or conj.op not in _FLIP_OP:
            continue
        col_ref, literal, op = None, None, conj.op
        if isinstance(conj.left, ast.ColumnRef) and isinstance(conj.right, ast.Literal):
            col_ref, literal = conj.left, conj.right
        elif isinstance(conj.right, ast.ColumnRef) and isinstance(conj.left, ast.Literal):
            col_ref, literal, op = conj.right, conj.left, _FLIP_OP[conj.op]
        else:
            continue
        if literal.value is None:
            continue
        if col_ref.table and col_ref.table.lower() != qualifier.lower():
            continue
        index_name = stats.indexed_columns.get(col_ref.name.lower())
        if index_name is None:
            continue
        sel = stats.selectivity_eq(col_ref.name) if op == "=" else _RANGE_SELECTIVITY
        out.append((sel, col_ref.name, op, literal.value, index_name))
    out.sort(key=lambda item: item[0])
    return out


def _where_selectivity(where: Optional[ast.Expr], stats: TableStats) -> float:
    if where is None:
        return 1.0
    sel = 1.0
    for conj in ast.conjuncts(where):
        if isinstance(conj, ast.BinaryOp) and conj.op == "=":
            sel *= 0.1
        elif isinstance(conj, ast.BinaryOp) and conj.op in ("<", "<=", ">", ">="):
            sel *= _RANGE_SELECTIVITY
        elif isinstance(conj, ast.IsNull):
            sel *= 0.05
        elif isinstance(conj, ast.InList):
            sel *= min(0.1 * max(len(conj.items), 1), 1.0)
        else:
            sel *= 0.5
    return max(sel, 1.0 / max(stats.row_count, 1))


def equi_join_keys(on: Optional[ast.Expr]) -> list:
    """[(left ColumnRef, right ColumnRef), ...] equality pairs in ON."""
    keys = []
    for conj in ast.conjuncts(on):
        if (isinstance(conj, ast.BinaryOp) and conj.op == "="
                and isinstance(conj.left, ast.ColumnRef)
                and isinstance(conj.right, ast.ColumnRef)):
            keys.append((conj.left, conj.right))
    return keys


# --------------------------------------------------------------------------
# Planner
# --------------------------------------------------------------------------
class Planner:
    """Plans SELECTs against a ``{lower_name: TableStats}`` mapping."""

    def __init__(self, stats: Optional[dict] = None):
        self.stats = {k.lower(): v for k, v in (stats or {}).items()}

    def stats_for(self, table: str) -> TableStats:
        return self.stats.get(table.lower(), TableStats(name=table, row_count=100))

    # -- scan choice ------------------------------------------------------
    def plan_scan(self, ref: ast.TableRef,
                  where: Optional[ast.Expr]) -> Plan:
        stats = self.stats_for(ref.name)
        candidates = indexable_conjuncts(where, stats, ref.qualifier)
        if candidates:
            sel, column, op, value, index_name = candidates[0]
            rows = max(stats.row_count * sel, 1.0)
            return Plan(
                kind="IndexScan",
                detail=f"{ref.name} AS {ref.qualifier} USING {index_name} "
                       f"({column} {op} {value!r})",
                est_rows=rows,
                est_cost=1.0 + rows,          # index probe + row fetches
                table=ref.name, alias=ref.qualifier,
                index_name=index_name, index_column=column,
                index_op=op, index_value=value,
            )
        return Plan(
            kind="SeqScan",
            detail=f"{ref.name} AS {ref.qualifier}",
            est_rows=float(stats.row_count),
            est_cost=float(stats.row_count),
            table=ref.name, alias=ref.qualifier,
        )

    # -- join ordering ------------------------------------------------------
    def order_joins(self, stmt: ast.Select) -> list:
        """Return joins in execution order.

        Runs of INNER/CROSS joins are sorted by ascending table size;
        outer joins act as barriers and stay in place."""
        ordered: list = []
        run: list = []

        def flush():
            run.sort(key=lambda j: self.stats_for(j.table.name).row_count)
            ordered.extend(run)
            run.clear()

        for join in stmt.joins:
            if join.kind in ("INNER", "CROSS"):
                run.append(join)
            else:
                flush()
                ordered.append(join)
        flush()
        return ordered

    # -- whole SELECT ---------------------------------------------------------
    def plan_select(self, stmt: ast.Select) -> Plan:
        if stmt.from_table is None:
            plan = Plan(kind="Values", detail="(no FROM)",
                        est_rows=1.0, est_cost=0.0)
        else:
            # WHERE index push-down only applies to the base table and
            # only when there are no outer joins that could resurrect
            # filtered-out rows... actually filtering the base table
            # before any join is wrong for RIGHT/FULL joins, so only
            # push down for inner/cross/left joins.
            pushdown_ok = all(j.kind in ("INNER", "CROSS", "LEFT")
                              for j in stmt.joins)
            plan = self.plan_scan(stmt.from_table,
                                  stmt.where if pushdown_ok else None)
            for join in self.order_joins(stmt):
                right_stats = self.stats_for(join.table.name)
                right = Plan(
                    kind="SeqScan",
                    detail=f"{join.table.name} AS {join.table.qualifier}",
                    est_rows=float(right_stats.row_count),
                    est_cost=float(right_stats.row_count),
                    table=join.table.name, alias=join.table.qualifier,
                )
                keys = equi_join_keys(join.on)
                algo = ("hash" if keys and
                        plan.est_rows + right.est_rows >= _HASH_JOIN_MIN_ROWS
                        else "nested_loop")
                if join.kind == "CROSS":
                    est = plan.est_rows * right.est_rows
                elif keys:
                    est = max(plan.est_rows, right.est_rows)
                else:
                    est = plan.est_rows * right.est_rows * 0.1
                cost = (plan.est_cost + right.est_cost
                        + (plan.est_rows + right.est_rows if algo == "hash"
                           else plan.est_rows * right.est_rows))
                plan = Plan(
                    kind="Join",
                    detail=f"{join.kind} {algo}",
                    children=[plan, right],
                    est_rows=max(est, 1.0), est_cost=cost,
                    join_kind=join.kind, join_algo=algo, on=join.on,
                    table=join.table.name, alias=join.table.qualifier,
                )
            if stmt.where is not None:
                stats = self.stats_for(stmt.from_table.name)
                sel = _where_selectivity(stmt.where, stats)
                plan = Plan(kind="Filter", detail="WHERE", children=[plan],
                            est_rows=max(plan.est_rows * sel, 1.0),
                            est_cost=plan.est_cost + plan.est_rows)
        if stmt.group_by or any(ast.contains_aggregate(item.expr)
                                for item in stmt.items) \
                or ast.contains_aggregate(stmt.having):
            groups = max(plan.est_rows * 0.1, 1.0) if stmt.group_by else 1.0
            plan = Plan(kind="Aggregate",
                        detail="GROUP BY" if stmt.group_by else "global",
                        children=[plan], est_rows=groups,
                        est_cost=plan.est_cost + plan.est_rows)
            if stmt.having is not None:
                plan = Plan(kind="Filter", detail="HAVING", children=[plan],
                            est_rows=max(plan.est_rows * 0.5, 1.0),
                            est_cost=plan.est_cost + plan.est_rows)
        if stmt.distinct:
            plan = Plan(kind="Distinct", children=[plan],
                        est_rows=max(plan.est_rows * 0.8, 1.0),
                        est_cost=plan.est_cost + plan.est_rows)
        if stmt.order_by:
            n = max(plan.est_rows, 2.0)
            import math
            plan = Plan(kind="Sort", children=[plan], est_rows=plan.est_rows,
                        est_cost=plan.est_cost + n * math.log2(n))
        plan = Plan(kind="Project", children=[plan],
                    est_rows=plan.est_rows, est_cost=plan.est_cost)
        if stmt.limit is not None:
            plan = Plan(kind="Limit",
                        detail=f"LIMIT {stmt.limit} OFFSET {stmt.offset}",
                        children=[plan],
                        est_rows=float(min(stmt.limit, plan.est_rows)),
                        est_cost=plan.est_cost)
        return plan

    def plan(self, stmt: ast.Statement) -> Plan:
        """Plan any statement; non-SELECTs get a trivial one-node plan."""
        if isinstance(stmt, ast.Select):
            return self.plan_select(stmt)
        kind = type(stmt).__name__
        table = getattr(stmt, "table", getattr(stmt, "name", None))
        rows = float(self.stats_for(table).row_count) if table else 0.0
        return Plan(kind=kind, detail=str(table or ""), est_rows=rows,
                    est_cost=rows, table=table)
