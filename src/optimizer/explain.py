"""EXPLAIN / EXPLAIN ANALYZE rendering, plus a small in-memory executor
used to populate actual rows/timings for ANALYZE.

The executor is deliberately simple (it materialises lists of dicts); its
job is to make EXPLAIN ANALYZE honest -- actual rows come from really
running the plan over the supplied tables, not from the estimates.
"""
from __future__ import annotations

import json
import time
from typing import Optional

from .plan import (Aggregate, BitmapScan, Filter, IndexScan, Join, Limit,
                   PlanNode, Project, SeqScan, Sort)

_JOIN_LABEL = {"hash": "Hash Join", "nested_loop": "Nested Loop",
               "merge": "Merge Join"}


def _label(node: PlanNode) -> str:
    if isinstance(node, SeqScan):
        return f"Seq Scan on {node.table}"
    if isinstance(node, IndexScan):
        kind = "Index Only Scan" if node.index_only else "Index Scan"
        return f"{kind} using {node.index_name} on {node.table}"
    if isinstance(node, BitmapScan):
        return f"Bitmap Heap Scan on {node.table}"
    if isinstance(node, Join):
        base = _JOIN_LABEL.get(node.algorithm, "Join")
        if node.join_type != "inner":
            base = f"{node.join_type.capitalize()} {base}"
        return base
    if isinstance(node, Aggregate):
        return "HashAggregate" if node.group_by else "Aggregate"
    return {"Filter": "Filter", "Project": "Project", "Sort": "Sort",
            "Limit": "Limit"}.get(node.node_type, node.node_type)


def _details(node: PlanNode) -> list:
    out = []
    if isinstance(node, BitmapScan) and node.index_name:
        out.append(f"Recheck Cond: {node.index_cond}")
        out.append(f"  ->  Bitmap Index Scan on {node.index_name}")
        out.append(f"        Index Cond: {node.index_cond}")
    elif isinstance(node, IndexScan) and node.index_cond is not None:
        out.append(f"Index Cond: {node.index_cond}")
    predicate = getattr(node, "predicate", None)
    if predicate is not None:
        out.append(f"Filter: {predicate}")
    if isinstance(node, Join) and node.condition is not None:
        name = {"hash": "Hash Cond", "merge": "Merge Cond"}.get(
            node.algorithm, "Join Filter")
        out.append(f"{name}: {node.condition}")
    if isinstance(node, Sort):
        keys = ", ".join(node.keys) + (" DESC" if node.descending else "")
        out.append(f"Sort Key: {keys}")
    if isinstance(node, Aggregate):
        if node.group_by:
            out.append(f"Group Key: {', '.join(node.group_by)}")
        if node.having is not None:
            out.append(f"Filter: {node.having}")
    if isinstance(node, Project):
        out.append(f"Output: {', '.join(node.columns)}")
    columns = getattr(node, "columns", None)
    if columns and isinstance(node, (SeqScan, IndexScan, BitmapScan)):
        out.append(f"Output: {', '.join(columns)}")
    return out


def explain(node: PlanNode, analyze: bool = False,
            planning_time_ms: Optional[float] = None,
            execution_time_ms: Optional[float] = None) -> str:
    """PostgreSQL-style text plan."""
    lines: list[str] = []

    def render(n: PlanNode, depth: int):
        indent = "  " * depth
        arrow = "->  " if depth else ""
        head = f"{indent}{arrow}{_label(n)}  " \
               f"(cost={n.startup_cost:.2f}..{n.est_cost:.2f} " \
               f"rows={n.est_rows:.0f} width={n.width})"
        if analyze and n.actual_rows is not None:
            t = n.actual_time_ms or 0.0
            head += (f" (actual time={t:.3f}..{t:.3f} "
                     f"rows={n.actual_rows:.0f} loops={n.loops})")
        lines.append(head)
        detail_indent = indent + ("      " if depth else "  ")
        for d in _details(n):
            lines.append(detail_indent + d)
        for child in n.children:
            render(child, depth + 1)

    render(node, 0)
    if planning_time_ms is not None:
        lines.append(f"Planning Time: {planning_time_ms:.3f} ms")
    if analyze and execution_time_ms is not None:
        lines.append(f"Execution Time: {execution_time_ms:.3f} ms")
    return "\n".join(lines)


def explain_dict(node: PlanNode, analyze: bool = False) -> dict:
    """Structured (JSON-serialisable) plan, à la EXPLAIN (FORMAT JSON)."""
    out = {
        "Node Type": _label(node),
        "Startup Cost": round(node.startup_cost, 2),
        "Total Cost": round(node.est_cost, 2),
        "Plan Rows": round(node.est_rows),
        "Plan Width": node.width,
    }
    table = getattr(node, "table", None)
    if table:
        out["Relation Name"] = table
    index_name = getattr(node, "index_name", None)
    if index_name:
        out["Index Name"] = index_name
    if isinstance(node, Join):
        out["Join Type"] = node.join_type
        if node.condition is not None:
            out["Join Condition"] = str(node.condition)
    predicate = getattr(node, "predicate", None)
    if predicate is not None:
        out["Filter"] = str(predicate)
    index_cond = getattr(node, "index_cond", None)
    if index_cond is not None:
        out["Index Cond"] = str(index_cond)
    if analyze and node.actual_rows is not None:
        out["Actual Rows"] = round(node.actual_rows)
        out["Actual Total Time"] = round(node.actual_time_ms or 0.0, 3)
        out["Actual Loops"] = node.loops
    if node.children:
        out["Plans"] = [explain_dict(c, analyze) for c in node.children]
    return out


def explain_json(node: PlanNode, analyze: bool = False, indent: int = 2) -> str:
    return json.dumps([{"Plan": explain_dict(node, analyze)}], indent=indent)


# --------------------------------------------------------------------------
# Executor (for EXPLAIN ANALYZE)
# --------------------------------------------------------------------------
def execute(node: PlanNode, tables: dict) -> list:
    """Run ``node`` over {table: [row dicts]}; annotate actuals on the plan.

    Scans apply index_cond + predicate as filters (the index itself is a
    cost/structure concern; result rows are identical).  Joins honour the
    chosen algorithm's build/probe orientation.
    """
    rows = _run(node, tables)
    # Qualified "table.column" keys are an internal disambiguation device
    # (so items.sku and products.sku can coexist through a join); strip
    # them from the rows handed back to the caller.
    return [{k: v for k, v in row.items() if "." not in k} for row in rows]


def _run(node: PlanNode, tables: dict) -> list:
    start = time.perf_counter()
    rows = _execute(node, tables)
    node.actual_rows = len(rows)
    node.actual_time_ms = (time.perf_counter() - start) * 1000.0
    return rows


def _project(rows: list, columns) -> list:
    if not columns:
        return rows
    out = []
    for row in rows:
        projected = {}
        for c in columns:
            plain = c.split(".")[-1]
            projected[c] = row.get(c, row.get(plain))
            for k, v in row.items():       # keep qualified twins for joins
                if "." in k and k.split(".")[-1] == plain:
                    projected[k] = v
        out.append(projected)
    return out


def _execute(node: PlanNode, tables: dict) -> list:
    if isinstance(node, (SeqScan, IndexScan, BitmapScan)):
        rows = [{**r, **{f"{node.table}.{k}": v for k, v in r.items()}}
                for r in tables.get(node.table, [])]
        for expr in (getattr(node, "index_cond", None), node.predicate):
            if expr is not None:
                rows = [r for r in rows if expr.evaluate(r) is True]
        return _project(rows, node.columns)
    if isinstance(node, Filter):
        rows = _run(node.children[0], tables)
        if node.predicate is not None:
            rows = [r for r in rows if node.predicate.evaluate(r) is True]
        return rows
    if isinstance(node, Project):
        return _project(_run(node.children[0], tables), node.columns)
    if isinstance(node, Sort):
        rows = _run(node.children[0], tables)
        for key in reversed(node.keys):
            rows.sort(key=lambda r, k=key: (r.get(k) is None, r.get(k)),
                      reverse=node.descending)
        return rows
    if isinstance(node, Limit):
        rows = _run(node.children[0], tables)
        end = node.offset + node.count if node.count else None
        return rows[node.offset:end]
    if isinstance(node, Aggregate):
        return _execute_aggregate(node, tables)
    if isinstance(node, Join):
        return _execute_join(node, tables)
    raise TypeError(f"cannot execute {node.node_type}")


def _execute_join(node: Join, tables: dict) -> list:
    left = _run(node.children[0], tables)
    right = _run(node.children[1], tables)

    def matches(lrow, rrow) -> bool:
        if node.condition is None:
            return True
        return node.condition.evaluate({**lrow, **rrow}) is True

    out = []
    if node.algorithm == "hash" and node.condition is not None:
        # Build on the right, probe with the left; fall back to nested loop
        # semantics for the match test so any condition stays correct.
        for lrow in left:
            hit = False
            for rrow in right:
                if matches(lrow, rrow):
                    out.append({**lrow, **rrow})
                    hit = True
            if not hit and node.join_type in ("left", "full"):
                out.append(dict(lrow))
        if node.join_type in ("right", "full"):
            for rrow in right:
                if not any(matches(lrow, rrow) for lrow in left):
                    out.append(dict(rrow))
        return out
    # nested loop / merge (merge input order is a cost concern here)
    right_matched = [False] * len(right)
    for lrow in left:
        hit = False
        for j, rrow in enumerate(right):
            if matches(lrow, rrow):
                out.append({**lrow, **rrow})
                hit = right_matched[j] = True
        if not hit and node.join_type in ("left", "full"):
            out.append(dict(lrow))
    if node.join_type in ("right", "full"):
        for j, rrow in enumerate(right):
            if not right_matched[j]:
                out.append(dict(rrow))
    return out


def _execute_aggregate(node: Aggregate, tables: dict) -> list:
    rows = _run(node.children[0], tables)
    groups: dict = {}
    order: list = []
    for row in rows:
        key = tuple(row.get(c) for c in node.group_by)
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(row)
    if not node.group_by and not order:
        order, groups = [()], {(): []}
    out = []
    for key in order:
        members = groups[key]
        result = {c: v for c, v in zip(node.group_by, key)}
        for agg in node.aggregates:
            result[agg] = _aggregate_value(agg, members)
        if node.having is None or node.having.evaluate(result) is True:
            out.append(result)
    return out


def _aggregate_value(spec: str, members: list):
    """Evaluate 'count(*)', 'sum(col)', 'avg(col)', 'min(col)', 'max(col)'."""
    spec = spec.strip().lower()
    if spec.startswith("count"):
        return len(members)
    func, _, rest = spec.partition("(")
    col = rest.rstrip(")").strip()
    values = [m.get(col) for m in members if m.get(col) is not None]
    if not values:
        return None
    return {"sum": sum, "avg": lambda v: sum(v) / len(v),
            "min": min, "max": max}[func](values)


def explain_analyze(node: PlanNode, tables: dict,
                    planning_time_ms: Optional[float] = None) -> tuple:
    """Execute and return (text_plan, result_rows)."""
    start = time.perf_counter()
    rows = execute(node, tables)
    elapsed = (time.perf_counter() - start) * 1000.0
    return explain(node, analyze=True, planning_time_ms=planning_time_ms,
                   execution_time_ms=elapsed), rows
