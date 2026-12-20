"""Executor + reference in-memory database.

:class:`InMemoryDatabase` implements the Table/Catalog protocols from
``interfaces.py`` (tables of dict rows, hash indexes maintained on
every write).  :class:`Executor` runs parsed statements against any
catalog; writes require the catalog to be an InMemoryDatabase (or to
expose the same mutating methods), reads work over read-only
adapters too.

Semantics notes:
* SQL three-valued logic: comparisons with NULL yield NULL; WHERE /
  HAVING / ON keep only TRUE.
* Aggregates ignore NULL inputs (except COUNT(*)); SUM/AVG/MIN/MAX
  over no non-NULL input yield NULL, COUNT yields 0.
* A bare aggregate query always returns exactly one row.
* Division/modulo by zero yields NULL.
* LIKE is case-insensitive, ``%`` = any run, ``_`` = one char.
* ORDER BY puts NULLs first for ASC, last for DESC; an integer
  literal in ORDER BY refers to the output column position.
* Primary-key / UNIQUE / NOT NULL constraints are enforced on
  INSERT and UPDATE; a failed multi-row INSERT inserts nothing.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import cmp_to_key
from typing import Optional

from . import ast_nodes as ast
from .interfaces import TableStats, stats_from_table
from .parser import parse, parse_many
from .planner import Planner, equi_join_keys


class ExecutionError(Exception):
    """Semantic error at execution time (unknown table, constraint...)."""


@dataclass
class Result:
    columns: list = field(default_factory=list)   # list[str]
    rows: list = field(default_factory=list)      # list[tuple]
    rowcount: int = 0                             # rows affected / returned
    message: str = ""

    def dicts(self) -> list:
        return [dict(zip(self.columns, row)) for row in self.rows]

    def scalar(self):
        return self.rows[0][0] if self.rows else None


# --------------------------------------------------------------------------
# In-memory storage
# --------------------------------------------------------------------------
class Index:
    """Hash index: key tuple -> list of row positions."""

    def __init__(self, name: str, table: str, columns: list, unique: bool = False):
        self.name = name
        self.table = table
        self.columns = columns
        self.unique = unique
        self.map: dict = {}

    def key_for(self, row: dict) -> tuple:
        return tuple(_lookup(row, c) for c in self.columns)

    def rebuild(self, rows: list) -> None:
        self.map = {}
        for pos, row in enumerate(rows):
            self.map.setdefault(self.key_for(row), []).append(pos)

    def add(self, pos: int, row: dict) -> None:
        self.map.setdefault(self.key_for(row), []).append(pos)


def _lookup(row: dict, column: str):
    """Case-insensitive column lookup in a row dict."""
    if column in row:
        return row[column]
    low = column.lower()
    for key, value in row.items():
        if key.lower() == low:
            return value
    raise ExecutionError(f"unknown column {column!r}")


class InMemoryTable:
    def __init__(self, name: str, columns: list, primary_key: Optional[list] = None):
        self.name = name
        self.columns = columns                    # list[ColumnDef]
        self.rows: list = []                      # list[dict]
        self.indexes: dict = {}                   # lower name -> Index
        pk = list(primary_key or [])
        if not pk:
            pk = [c.name for c in columns if c.primary_key]
        self.primary_key = pk

    # -- Table protocol ---------------------------------------------------
    def scan(self):
        return iter([dict(r) for r in self.rows])

    def row_count(self) -> int:
        return len(self.rows)

    def indexed_columns(self) -> dict:
        out = {}
        for index in self.indexes.values():
            out.setdefault(index.columns[0].lower(), index.name)
        if self.primary_key:
            out.setdefault(self.primary_key[0].lower(), f"pk_{self.name}")
        for col in self.columns:
            if col.unique:
                out.setdefault(col.name.lower(), f"uq_{self.name}_{col.name}")
        return out

    def index_lookup(self, column: str, op: str, value: object):
        """Candidate rows via a single-column index / PK / unique col."""
        target = None
        for index in self.indexes.values():
            if len(index.columns) == 1 and index.columns[0].lower() == column.lower():
                target = index
                break
        if target is not None:
            if op == "=":
                positions = target.map.get((value,), [])
                return [dict(self.rows[p]) for p in positions]
            return [dict(r) for r in self.rows
                    if _compare(_lookup(r, column), op, value) is True]
        if self._is_key_column(column):
            return [dict(r) for r in self.rows
                    if _compare(_lookup(r, column), op, value) is True]
        return None

    def _is_key_column(self, column: str) -> bool:
        if any(c.lower() == column.lower() for c in self.primary_key):
            return True
        return any(c.unique and c.name.lower() == column.lower()
                   for c in self.columns)

    # -- maintenance --------------------------------------------------------
    def rebuild_indexes(self) -> None:
        for index in self.indexes.values():
            index.rebuild(self.rows)

    def column(self, name: str):
        for col in self.columns:
            if col.name.lower() == name.lower():
                return col
        return None


class InMemoryDatabase:
    """Catalog of InMemoryTables; the executor's write target."""

    def __init__(self) -> None:
        self.tables: dict = {}   # lower name -> InMemoryTable

    def get_table(self, name: str):
        return self.tables.get(name.lower())

    def table_names(self) -> list:
        return [t.name for t in self.tables.values()]

    def require_table(self, name: str) -> InMemoryTable:
        table = self.get_table(name)
        if table is None:
            raise ExecutionError(f"no such table: {name}")
        return table

    def stats(self) -> dict:
        return {name: stats_from_table(t) for name, t in self.tables.items()}


# --------------------------------------------------------------------------
# Expression evaluation
# --------------------------------------------------------------------------
def _truthy(value) -> Optional[bool]:
    if value is None:
        return None
    return bool(value)


def _compare(left, op: str, right):
    if left is None or right is None:
        return None
    try:
        if op == "=":
            return left == right
        if op == "<>":
            return left != right
        if op == "<":
            return left < right
        if op == "<=":
            return left <= right
        if op == ">":
            return left > right
        if op == ">=":
            return left >= right
    except TypeError:
        # incomparable types (e.g. str vs int): equality is False,
        # ordering comparisons are NULL rather than a crash
        if op == "=":
            return False
        if op == "<>":
            return True
        return None
    raise ExecutionError(f"unknown operator {op!r}")


def _arith(left, op: str, right):
    if left is None or right is None:
        return None
    if op in ("/", "%") and right == 0:
        return None
    try:
        if op == "+":
            return left + right
        if op == "-":
            return left - right
        if op == "*":
            return left * right
        if op == "/":
            return left / right
        if op == "%":
            return left % right
    except TypeError as exc:
        raise ExecutionError(f"bad operands for {op}: {left!r}, {right!r}") from exc
    raise ExecutionError(f"unknown operator {op!r}")


class _Context:
    """One joined row: ordered qualified keys 'alias.column' -> value."""

    __slots__ = ("values",)

    def __init__(self, values: Optional[dict] = None):
        self.values = values or {}

    def merged(self, other: "_Context") -> "_Context":
        merged = dict(self.values)
        merged.update(other.values)
        return _Context(merged)

    def get(self, ref: ast.ColumnRef):
        if ref.table:
            key = f"{ref.table}.{ref.name}".lower()
            for k, v in self.values.items():
                if k.lower() == key:
                    return v
            raise ExecutionError(f"unknown column {ref}")
        matches = [v for k, v in self.values.items()
                   if k.rsplit(".", 1)[-1].lower() == ref.name.lower()]
        if not matches:
            raise ExecutionError(f"unknown column {ref.name!r}")
        if len(matches) > 1 and len({repr(m) for m in matches}) > 1:
            # ambiguous bare name across joined tables
            raise ExecutionError(f"ambiguous column {ref.name!r}; qualify it")
        return matches[0]


def _like(value, pattern) -> Optional[bool]:
    if value is None or pattern is None:
        return None
    regex = "".join(".*" if c == "%" else "." if c == "_"
                    else re.escape(c) for c in str(pattern))
    return re.fullmatch(regex, str(value), re.IGNORECASE | re.DOTALL) is not None


def eval_expr(expr: ast.Expr, ctx: _Context, params: tuple = (),
              group: Optional[list] = None, aliases: Optional[dict] = None):
    """Evaluate *expr* against one row context.

    *group* (list of contexts) is supplied for aggregate queries;
    *aliases* maps SELECT aliases to already-computed values so
    HAVING / ORDER BY can reference them."""
    if isinstance(expr, ast.Literal):
        return expr.value
    if isinstance(expr, ast.Param):
        if expr.index >= len(params):
            raise ExecutionError(f"missing parameter ?{expr.index + 1}")
        return params[expr.index]
    if isinstance(expr, ast.ColumnRef):
        if aliases and expr.table is None and expr.name.lower() in aliases:
            return aliases[expr.name.lower()]
        return ctx.get(expr)
    if isinstance(expr, ast.Aggregate):
        if group is None:
            raise ExecutionError(f"aggregate {expr.func} outside aggregate query")
        return _eval_aggregate(expr, group, params)
    if isinstance(expr, ast.UnaryOp):
        val = eval_expr(expr.operand, ctx, params, group, aliases)
        if expr.op == "NOT":
            t = _truthy(val)
            return None if t is None else not t
        if expr.op == "-":
            return None if val is None else -val
        raise ExecutionError(f"unknown unary operator {expr.op!r}")
    if isinstance(expr, ast.IsNull):
        val = eval_expr(expr.operand, ctx, params, group, aliases)
        return (val is not None) if expr.negated else (val is None)
    if isinstance(expr, ast.InList):
        val = eval_expr(expr.operand, ctx, params, group, aliases)
        if val is None:
            return None
        found = any(_compare(val, "=", eval_expr(i, ctx, params, group, aliases))
                    for i in expr.items)
        return (not found) if expr.negated else found
    if isinstance(expr, ast.Between):
        val = eval_expr(expr.operand, ctx, params, group, aliases)
        lo = eval_expr(expr.low, ctx, params, group, aliases)
        hi = eval_expr(expr.high, ctx, params, group, aliases)
        result = _and(_compare(val, ">=", lo), _compare(val, "<=", hi))
        if result is None:
            return None
        return (not result) if expr.negated else result
    if isinstance(expr, ast.Like):
        result = _like(eval_expr(expr.operand, ctx, params, group, aliases),
                       eval_expr(expr.pattern, ctx, params, group, aliases))
        if result is None:
            return None
        return (not result) if expr.negated else result
    if isinstance(expr, ast.ScalarFunc):
        return _eval_scalar(expr, ctx, params, group, aliases)
    if isinstance(expr, ast.BinaryOp):
        if expr.op in ("AND", "OR"):
            left = _truthy(eval_expr(expr.left, ctx, params, group, aliases))
            right = _truthy(eval_expr(expr.right, ctx, params, group, aliases))
            return _and(left, right) if expr.op == "AND" else _or(left, right)
        left = eval_expr(expr.left, ctx, params, group, aliases)
        right = eval_expr(expr.right, ctx, params, group, aliases)
        if expr.op in ("=", "<>", "<", "<=", ">", ">="):
            return _compare(left, expr.op, right)
        return _arith(left, expr.op, right)
    raise ExecutionError(f"cannot evaluate {expr!r}")


def _and(a, b):
    if a is False or b is False:
        return False
    if a is None or b is None:
        return None
    return True


def _or(a, b):
    if a is True or b is True:
        return True
    if a is None or b is None:
        return None
    return False


def _eval_aggregate(expr: ast.Aggregate, group: list, params: tuple):
    if expr.arg is None:  # COUNT(*)
        return len(group)
    values = [eval_expr(expr.arg, ctx, params) for ctx in group]
    values = [v for v in values if v is not None]
    if expr.distinct:
        seen, uniq = set(), []
        for v in values:
            if v not in seen:
                seen.add(v)
                uniq.append(v)
        values = uniq
    if expr.func == "COUNT":
        return len(values)
    if not values:
        return None
    if expr.func == "SUM":
        return sum(values)
    if expr.func == "AVG":
        return sum(values) / len(values)
    if expr.func == "MIN":
        return min(values)
    if expr.func == "MAX":
        return max(values)
    raise ExecutionError(f"unknown aggregate {expr.func!r}")


def _eval_scalar(expr: ast.ScalarFunc, ctx, params, group, aliases):
    args = [eval_expr(a, ctx, params, group, aliases) for a in expr.args]
    name = expr.name
    if name == "COALESCE":
        for arg in args:
            if arg is not None:
                return arg
        return None
    if not args or args[0] is None:
        return None
    if name == "UPPER":
        return str(args[0]).upper()
    if name == "LOWER":
        return str(args[0]).lower()
    if name == "LENGTH":
        return len(str(args[0]))
    if name == "ABS":
        return abs(args[0])
    if name == "ROUND":
        return round(args[0], int(args[1]) if len(args) > 1 and args[1] is not None else 0)
    raise ExecutionError(f"unknown function {name!r}")


# --------------------------------------------------------------------------
# Executor
# --------------------------------------------------------------------------
class Executor:
    def __init__(self, db: Optional[InMemoryDatabase] = None):
        self.db = db if db is not None else InMemoryDatabase()

    # -- public API ---------------------------------------------------------
    def execute(self, sql_or_stmt, params: tuple = ()) -> Result:
        stmt = parse(sql_or_stmt) if isinstance(sql_or_stmt, str) else sql_or_stmt
        handler = {
            ast.CreateTable: self._create_table,
            ast.DropTable: self._drop_table,
            ast.CreateIndex: self._create_index,
            ast.Insert: self._insert,
            ast.Select: self._select,
            ast.Update: self._update,
            ast.Delete: self._delete,
        }.get(type(stmt))
        if handler is None:
            raise ExecutionError(f"unsupported statement {type(stmt).__name__}")
        return handler(stmt, tuple(params))

    def executescript(self, sql: str) -> list:
        return [self.execute(stmt) for stmt in parse_many(sql)]

    def explain(self, sql: str) -> str:
        stmt = parse(sql)
        stats = self.db.stats() if isinstance(self.db, InMemoryDatabase) else {}
        return Planner(stats).plan(stmt).explain()

    # -- DDL ------------------------------------------------------------------
    def _require_db(self) -> InMemoryDatabase:
        if not isinstance(self.db, InMemoryDatabase):
            raise ExecutionError("catalog is read-only; writes need InMemoryDatabase")
        return self.db

    def _create_table(self, stmt: ast.CreateTable, params) -> Result:
        db = self._require_db()
        if db.get_table(stmt.name) is not None:
            if stmt.if_not_exists:
                return Result(message=f"table {stmt.name} already exists")
            raise ExecutionError(f"table {stmt.name} already exists")
        for col_name in stmt.primary_key:
            if not any(c.name.lower() == col_name.lower() for c in stmt.columns):
                raise ExecutionError(f"primary key column {col_name!r} not in table")
        table = InMemoryTable(stmt.name, stmt.columns, stmt.primary_key)
        db.tables[stmt.name.lower()] = table
        return Result(message=f"created table {stmt.name}")

    def _drop_table(self, stmt: ast.DropTable, params) -> Result:
        db = self._require_db()
        if db.get_table(stmt.name) is None:
            if stmt.if_exists:
                return Result(message=f"table {stmt.name} did not exist")
            raise ExecutionError(f"no such table: {stmt.name}")
        del db.tables[stmt.name.lower()]
        return Result(message=f"dropped table {stmt.name}")

    def _create_index(self, stmt: ast.CreateIndex, params) -> Result:
        db = self._require_db()
        table = db.require_table(stmt.table)
        if stmt.name.lower() in table.indexes:
            if stmt.if_not_exists:
                return Result(message=f"index {stmt.name} already exists")
            raise ExecutionError(f"index {stmt.name} already exists")
        for col_name in stmt.columns:
            if table.column(col_name) is None:
                raise ExecutionError(f"no such column: {col_name}")
        index = Index(stmt.name, stmt.table,
                      [table.column(c).name for c in stmt.columns], stmt.unique)
        index.rebuild(table.rows)
        if stmt.unique:
            for key, positions in index.map.items():
                if len(positions) > 1 and any(v is not None for v in key):
                    raise ExecutionError(
                        f"cannot create unique index {stmt.name}: duplicate {key}")
        table.indexes[stmt.name.lower()] = index
        return Result(message=f"created index {stmt.name} on {stmt.table}")

    # -- INSERT -----------------------------------------------------------------
    def _insert(self, stmt: ast.Insert, params) -> Result:
        db = self._require_db()
        table = db.require_table(stmt.table)
        target_cols = stmt.columns or [c.name for c in table.columns]
        resolved = []
        for name in target_cols:
            col = table.column(name)
            if col is None:
                raise ExecutionError(f"no such column: {name}")
            resolved.append(col.name)
        if len({c.lower() for c in resolved}) != len(resolved):
            raise ExecutionError("duplicate column in INSERT list")
        new_rows = []
        for expr_row in stmt.rows:
            if len(expr_row) != len(resolved):
                raise ExecutionError(
                    f"INSERT has {len(expr_row)} values for {len(resolved)} columns")
            row = {}
            for col in table.columns:
                row[col.name] = (eval_expr(col.default, _Context(), params)
                                 if col.default is not None else None)
            for col_name, expr in zip(resolved, expr_row):
                row[col_name] = eval_expr(expr, _Context(), params)
            new_rows.append(row)
        # validate everything before mutating (atomic multi-row insert)
        candidate = table.rows + new_rows
        for row in new_rows:
            self._check_row(table, row, candidate)
        table.rows.extend(new_rows)
        table.rebuild_indexes()
        return Result(rowcount=len(new_rows),
                      message=f"inserted {len(new_rows)} row(s)")

    def _check_row(self, table: InMemoryTable, row: dict, all_rows: list) -> None:
        for col in table.columns:
            if col.not_null and row.get(col.name) is None:
                raise ExecutionError(f"NOT NULL constraint failed: {col.name}")
        if table.primary_key:
            key = tuple(row.get(c) for c in table.primary_key)
            if any(v is None for v in key):
                raise ExecutionError("primary key cannot contain NULL")
            dupes = sum(1 for r in all_rows
                        if tuple(r.get(c) for c in table.primary_key) == key)
            if dupes > 1:
                raise ExecutionError(f"primary key constraint failed: {key}")
        for col in table.columns:
            if col.unique and row.get(col.name) is not None:
                dupes = sum(1 for r in all_rows if r.get(col.name) == row.get(col.name))
                if dupes > 1:
                    raise ExecutionError(f"UNIQUE constraint failed: {col.name}")
        for index in table.indexes.values():
            if index.unique:
                key = index.key_for(row)
                if any(v is not None for v in key):
                    dupes = sum(1 for r in all_rows if index.key_for(r) == key)
                    if dupes > 1:
                        raise ExecutionError(
                            f"UNIQUE index {index.name} constraint failed: {key}")

    # -- UPDATE / DELETE ----------------------------------------------------------
    def _row_context(self, table, qualifier: str, row: dict) -> _Context:
        return _Context({f"{qualifier}.{c.name}": row.get(c.name)
                         for c in table.columns})

    def _update(self, stmt: ast.Update, params) -> Result:
        db = self._require_db()
        table = db.require_table(stmt.table)
        assignments = []
        for name, expr in stmt.assignments:
            col = table.column(name)
            if col is None:
                raise ExecutionError(f"no such column: {name}")
            assignments.append((col.name, expr))
        updated = []
        count = 0
        for row in table.rows:
            ctx = self._row_context(table, table.name, row)
            if stmt.where is None or _truthy(
                    eval_expr(stmt.where, ctx, params)) is True:
                new_row = dict(row)
                for col_name, expr in assignments:
                    new_row[col_name] = eval_expr(expr, ctx, params)
                updated.append(new_row)
                count += 1
            else:
                updated.append(row)
        for row in updated:
            self._check_row(table, row, updated)
        table.rows = updated
        table.rebuild_indexes()
        return Result(rowcount=count, message=f"updated {count} row(s)")

    def _delete(self, stmt: ast.Delete, params) -> Result:
        db = self._require_db()
        table = db.require_table(stmt.table)
        kept, count = [], 0
        for row in table.rows:
            ctx = self._row_context(table, table.name, row)
            if stmt.where is None or _truthy(
                    eval_expr(stmt.where, ctx, params)) is True:
                count += 1
            else:
                kept.append(row)
        table.rows = kept
        table.rebuild_indexes()
        return Result(rowcount=count, message=f"deleted {count} row(s)")

    # -- SELECT ---------------------------------------------------------------------
    def _get_table_any(self, name: str):
        table = self.db.get_table(name)
        if table is None:
            raise ExecutionError(f"no such table: {name}")
        return table

    def _scan_contexts(self, ref: ast.TableRef, plan: Optional[object],
                       params) -> list:
        table = self._get_table_any(ref.name)
        rows = None
        if plan is not None and getattr(plan, "kind", None) == "IndexScan":
            rows = table.index_lookup(plan.index_column, plan.index_op,
                                      plan.index_value)
        if rows is None:
            rows = list(table.scan())
        return [self._row_context(table, ref.qualifier, row) for row in rows]

    def _null_context(self, ref: ast.TableRef) -> _Context:
        table = self._get_table_any(ref.name)
        return _Context({f"{ref.qualifier}.{c.name}": None
                         for c in table.columns})

    def _join(self, left: list, join: ast.JoinClause, algo: str, params) -> list:
        right = self._scan_contexts(join.table, None, params)
        if join.kind == "CROSS":
            return [l.merged(r) for l in left for r in right]
        out, matched_right = [], set()
        # hash join fast path for inner equi-joins
        keys = equi_join_keys(join.on)
        if algo == "hash" and join.kind == "INNER" and keys:
            # figure out which side of each key belongs to the new table
            right_qual = join.table.qualifier.lower()
            pairs = []
            usable = True
            for a, b in keys:
                if (a.table or "").lower() == right_qual:
                    pairs.append((b, a))
                elif (b.table or "").lower() == right_qual:
                    pairs.append((a, b))
                else:
                    usable = False
                    break
            if usable:
                buckets: dict = {}
                for r in right:
                    key = tuple(eval_expr(rk, r, params) for _, rk in pairs)
                    if any(v is None for v in key):
                        continue
                    buckets.setdefault(key, []).append(r)
                for l in left:
                    key = tuple(eval_expr(lk, l, params) for lk, _ in pairs)
                    if any(v is None for v in key):
                        continue
                    for r in buckets.get(key, []):
                        merged = l.merged(r)
                        if _truthy(eval_expr(join.on, merged, params)) is True:
                            out.append(merged)
                return out
        for l in left:
            matched = False
            for idx, r in enumerate(right):
                merged = l.merged(r)
                if _truthy(eval_expr(join.on, merged, params)) is True:
                    out.append(merged)
                    matched = True
                    matched_right.add(idx)
            if not matched and join.kind in ("LEFT", "FULL"):
                out.append(l.merged(self._null_context(join.table)))
        if join.kind in ("RIGHT", "FULL"):
            # null-extend unmatched right rows; need a left null context,
            # rebuilt from the keys of any left row (or skipped if empty)
            if left:
                null_left = _Context({k: None for k in left[0].values})
                for idx, r in enumerate(right):
                    if idx not in matched_right:
                        out.append(null_left.merged(r))
            # empty-left RIGHT/FULL is handled in _select, which knows
            # the base table schema for null-extension
        return out

    def _select(self, stmt: ast.Select, params) -> Result:
        stats = self.db.stats() if isinstance(self.db, InMemoryDatabase) else {
            name.lower(): stats_from_table(self.db.get_table(name))
            for name in self.db.table_names()}
        plan = Planner(stats).plan_select(stmt)

        if stmt.from_table is None:
            contexts = [_Context()]
            scan_plan = None
        else:
            scan_plan = plan.find("IndexScan") or plan.find("SeqScan")
            # only the base scan may be an IndexScan; find() returns the
            # leftmost scan first because joins nest left-deep
            contexts = self._scan_contexts(stmt.from_table, scan_plan, params)
            # remember base schema for RIGHT JOIN over an empty left side
            base_null = self._null_context(stmt.from_table)
            join_plans = []
            node = plan
            while node is not None:
                if node.kind == "Join":
                    join_plans.append(node)
                node = node.children[0] if node.children else None
            join_plans.reverse()
            ordered_joins = Planner(stats).order_joins(stmt)
            for join, join_plan in zip(ordered_joins, join_plans):
                if not contexts and join.kind in ("RIGHT", "FULL"):
                    # empty left side: every right row survives, null-extended
                    right = self._scan_contexts(join.table, None, params)
                    contexts = [base_null.merged(r) for r in right]
                    if contexts:
                        base_null = _Context({k: None for k in contexts[0].values})
                    continue
                contexts = self._join(contexts, join, join_plan.join_algo, params)
                if contexts:
                    base_null = _Context({k: None for k in contexts[0].values})

        if stmt.where is not None:
            contexts = [c for c in contexts
                        if _truthy(eval_expr(stmt.where, c, params)) is True]

        is_aggregate = bool(stmt.group_by) or any(
            ast.contains_aggregate(item.expr) for item in stmt.items) \
            or ast.contains_aggregate(stmt.having)

        # produce (output_row, sort_context, group_or_None, aliases)
        produced = []
        if is_aggregate:
            groups: dict = {}
            order: list = []
            if stmt.group_by:
                for ctx in contexts:
                    key = tuple(eval_expr(g, ctx, params) for g in stmt.group_by)
                    if key not in groups:
                        groups[key] = []
                        order.append(key)
                    groups[key].append(ctx)
            else:
                groups[()] = contexts
                order = [()]
            for key in order:
                group = groups[key]
                rep = group[0] if group else _Context(
                    {k: None for k in contexts[0].values} if contexts else {})
                if stmt.having is not None:
                    aliases = self._aliases(stmt, rep, params, group)
                    if _truthy(eval_expr(stmt.having, rep, params, group,
                                         aliases)) is not True:
                        continue
                row, columns = self._project(stmt, rep, params, group)
                aliases = self._aliases(stmt, rep, params, group)
                produced.append((row, rep, group, aliases))
        else:
            columns = self._output_columns(stmt, contexts)
            for ctx in contexts:
                row, _ = self._project(stmt, ctx, params, None)
                aliases = {item.alias.lower(): value
                           for item, value in zip(
                               [i for i in stmt.items
                                if not isinstance(i.expr, ast.Star)], row)
                           if item.alias} if not any(
                               isinstance(i.expr, ast.Star) for i in stmt.items) else {}
                produced.append((row, ctx, None, aliases))
            if not contexts:
                columns = self._output_columns(stmt, contexts)

        if is_aggregate:
            columns = self._output_columns(stmt, contexts)

        if stmt.order_by:
            produced.sort(key=cmp_to_key(
                lambda a, b: self._compare_rows(stmt, a, b, params)))
        rows = [row for row, _, _, _ in produced]
        if stmt.distinct:
            seen, uniq = set(), []
            for row in rows:
                if row not in seen:
                    seen.add(row)
                    uniq.append(row)
            rows = uniq
        if stmt.offset:
            rows = rows[stmt.offset:]
        if stmt.limit is not None:
            rows = rows[:stmt.limit]
        return Result(columns=columns, rows=rows, rowcount=len(rows))

    def _aliases(self, stmt, ctx, params, group) -> dict:
        aliases = {}
        for item in stmt.items:
            if item.alias and not isinstance(item.expr, ast.Star):
                aliases[item.alias.lower()] = eval_expr(
                    item.expr, ctx, params, group)
        return aliases

    def _compare_rows(self, stmt, a, b, params) -> int:
        row_a, ctx_a, group_a, alias_a = a
        row_b, ctx_b, group_b, alias_b = b
        for item in stmt.order_by:
            va = self._order_value(item.expr, row_a, ctx_a, group_a, alias_a, params)
            vb = self._order_value(item.expr, row_b, ctx_b, group_b, alias_b, params)
            cmp = _sort_cmp(va, vb)
            if cmp:
                return -cmp if item.descending else cmp
        return 0

    def _order_value(self, expr, row, ctx, group, aliases, params):
        if isinstance(expr, ast.Literal) and isinstance(expr.value, int) \
                and 1 <= expr.value <= len(row):
            return row[expr.value - 1]
        return eval_expr(expr, ctx, params, group, aliases)

    def _project(self, stmt, ctx, params, group):
        row, columns = [], []
        for item in stmt.items:
            if isinstance(item.expr, ast.Star):
                for key, value in ctx.values.items():
                    if item.expr.table and not key.lower().startswith(
                            item.expr.table.lower() + "."):
                        continue
                    row.append(value)
                    columns.append(key.rsplit(".", 1)[-1])
            else:
                row.append(eval_expr(item.expr, ctx, params, group))
                columns.append(item.alias or _expr_name(item.expr))
        return tuple(row), columns

    def _output_columns(self, stmt, contexts) -> list:
        columns = []
        for item in stmt.items:
            if isinstance(item.expr, ast.Star):
                # derive from schema even when there are no rows
                refs = []
                if stmt.from_table is not None:
                    refs.append(stmt.from_table)
                    refs.extend(j.table for j in stmt.joins)
                for ref in refs:
                    if item.expr.table and \
                            ref.qualifier.lower() != item.expr.table.lower():
                        continue
                    table = self._get_table_any(ref.name)
                    columns.extend(c.name for c in table.columns)
            else:
                columns.append(item.alias or _expr_name(item.expr))
        return columns


def _sort_cmp(a, b) -> int:
    if a is None and b is None:
        return 0
    if a is None:
        return -1  # NULLs first (ASC); DESC flips via caller
    if b is None:
        return 1
    try:
        return (a > b) - (a < b)
    except TypeError:
        sa, sb = str(a), str(b)
        return (sa > sb) - (sa < sb)


def _expr_name(expr: ast.Expr) -> str:
    if isinstance(expr, ast.ColumnRef):
        return expr.name
    if isinstance(expr, ast.Aggregate):
        inner = "*" if expr.arg is None else _expr_name(expr.arg)
        return f"{expr.func}({inner})"
    if isinstance(expr, ast.ScalarFunc):
        return f"{expr.name}(...)"
    if isinstance(expr, ast.Literal):
        return repr(expr.value)
    return "expr"


# Convenience one-shot helpers -------------------------------------------------
def execute_sql(db: InMemoryDatabase, sql: str, params: tuple = ()) -> Result:
    return Executor(db).execute(sql, params)
