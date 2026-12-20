"""Expression and physical-plan node types shared by optimizer + EXPLAIN."""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Optional


# --------------------------------------------------------------------------
# Expressions
# --------------------------------------------------------------------------
class Expr:
    def columns(self) -> set:
        raise NotImplementedError

    def evaluate(self, row: dict):
        raise NotImplementedError

    def tables(self) -> set:
        return {c.table for c in self._column_nodes() if c.table}

    def _column_nodes(self) -> list:
        out = []
        for v in vars(self).values():
            if isinstance(v, Column):
                out.append(v)
            elif isinstance(v, Expr):
                out.extend(v._column_nodes())
            elif isinstance(v, (list, tuple)):
                for item in v:
                    if isinstance(item, Expr):
                        out.extend(item._column_nodes())
        return out


@dataclass
class Column(Expr):
    name: str
    table: Optional[str] = None

    def columns(self) -> set:
        return {self.name}

    def evaluate(self, row: dict):
        if f"{self.table}.{self.name}" in row:
            return row[f"{self.table}.{self.name}"]
        return row.get(self.name)

    def __str__(self) -> str:
        return f"{self.table}.{self.name}" if self.table else self.name


@dataclass
class Literal(Expr):
    value: Any = None

    def columns(self) -> set:
        return set()

    def evaluate(self, row: dict):
        return self.value

    def __str__(self) -> str:
        if isinstance(self.value, str):
            return "'" + self.value.replace("'", "''") + "'"
        if self.value is None:
            return "NULL"
        if isinstance(self.value, bool):
            return "true" if self.value else "false"
        return str(self.value)


_OPS = {
    "=": lambda a, b: a == b, "!=": lambda a, b: a != b,
    "<": lambda a, b: a < b, "<=": lambda a, b: a <= b,
    ">": lambda a, b: a > b, ">=": lambda a, b: a >= b,
}


@dataclass
class Compare(Expr):
    left: Expr = None
    op: str = "="
    right: Expr = None

    def __post_init__(self):
        if self.op not in _OPS:
            raise ValueError(f"unsupported operator {self.op!r}")
        # Convenience: auto-wrap raw values / strings-as-columns is ambiguous,
        # so only wrap non-Expr non-str scalars as literals.
        if not isinstance(self.left, Expr):
            self.left = Literal(self.left)
        if not isinstance(self.right, Expr):
            self.right = Literal(self.right)

    def columns(self) -> set:
        return self.left.columns() | self.right.columns()

    def evaluate(self, row: dict):
        a, b = self.left.evaluate(row), self.right.evaluate(row)
        if a is None or b is None:
            return None                      # SQL three-valued logic
        return _OPS[self.op](a, b)

    def __str__(self) -> str:
        return f"({self.left} {self.op} {self.right})"


@dataclass
class And(Expr):
    parts: list = field(default_factory=list)

    def columns(self) -> set:
        out: set = set()
        for p in self.parts:
            out |= p.columns()
        return out

    def evaluate(self, row: dict):
        seen_null = False
        for p in self.parts:
            v = p.evaluate(row)
            if v is False:
                return False
            if v is None:
                seen_null = True
        return None if seen_null else True

    def __str__(self) -> str:
        return "(" + " AND ".join(str(p) for p in self.parts) + ")"


@dataclass
class Or(Expr):
    parts: list = field(default_factory=list)

    def columns(self) -> set:
        out: set = set()
        for p in self.parts:
            out |= p.columns()
        return out

    def evaluate(self, row: dict):
        seen_null = False
        for p in self.parts:
            v = p.evaluate(row)
            if v is True:
                return True
            if v is None:
                seen_null = True
        return None if seen_null else False

    def __str__(self) -> str:
        return "(" + " OR ".join(str(p) for p in self.parts) + ")"


@dataclass
class Not(Expr):
    inner: Expr = None

    def columns(self) -> set:
        return self.inner.columns()

    def evaluate(self, row: dict):
        v = self.inner.evaluate(row)
        return None if v is None else not v

    def __str__(self) -> str:
        return f"(NOT {self.inner})"


@dataclass
class InList(Expr):
    column: Column = None
    values: list = field(default_factory=list)
    negated: bool = False

    def columns(self) -> set:
        return {self.column.name}

    def evaluate(self, row: dict):
        v = self.column.evaluate(row)
        if v is None:
            return None
        hit = v in self.values
        return not hit if self.negated else hit

    def __str__(self) -> str:
        vals = ", ".join(str(Literal(v)) for v in self.values)
        return f"({self.column} {'NOT ' if self.negated else ''}IN ({vals}))"


@dataclass
class IsNull(Expr):
    column: Column = None
    negated: bool = False

    def columns(self) -> set:
        return {self.column.name}

    def evaluate(self, row: dict):
        hit = self.column.evaluate(row) is None
        return not hit if self.negated else hit

    def __str__(self) -> str:
        return f"({self.column} IS {'NOT ' if self.negated else ''}NULL)"


def conjuncts(expr) -> list:
    """Flatten top-level ANDs into a list of conjuncts."""
    if expr is None:
        return []
    if isinstance(expr, And):
        out = []
        for p in expr.parts:
            out.extend(conjuncts(p))
        return out
    return [expr]


def combine_and(parts: list):
    parts = [p for p in parts if p is not None]
    if not parts:
        return None
    if len(parts) == 1:
        return parts[0]
    return And(parts)


# --------------------------------------------------------------------------
# Plan nodes
# --------------------------------------------------------------------------
@dataclass
class PlanNode:
    # kw_only so subclasses can take their own fields positionally,
    # e.g. SeqScan("users") instead of SeqScan(children=[], table="users").
    children: list = field(default_factory=list, kw_only=True)
    est_rows: float = field(default=0.0, kw_only=True)
    est_cost: float = field(default=0.0, kw_only=True)   # incl. children
    startup_cost: float = field(default=0.0, kw_only=True)
    width: int = field(default=64, kw_only=True)
    actual_rows: Optional[float] = field(default=None, kw_only=True)
    actual_time_ms: Optional[float] = field(default=None, kw_only=True)
    loops: int = field(default=1, kw_only=True)

    @property
    def node_type(self) -> str:
        return type(self).__name__

    def clone(self):
        return copy.deepcopy(self)

    def walk(self):
        yield self
        for child in self.children:
            yield from child.walk()

    def output_columns(self) -> Optional[set]:
        """Columns this node produces; None = unknown / all."""
        return None


@dataclass
class SeqScan(PlanNode):
    table: str = ""
    predicate: Optional[Expr] = None
    columns: Optional[list] = None       # projection pushed into the scan

    def output_columns(self):
        return set(self.columns) if self.columns else None


@dataclass
class IndexScan(PlanNode):
    table: str = ""
    index_name: str = ""
    index_type: str = "btree"
    index_cond: Optional[Expr] = None    # condition applied inside the index
    predicate: Optional[Expr] = None     # residual filter
    columns: Optional[list] = None
    index_only: bool = False

    def output_columns(self):
        return set(self.columns) if self.columns else None


@dataclass
class BitmapScan(PlanNode):
    """Bitmap index scan + heap recheck (PostgreSQL-style two-node shape
    collapsed into one node with the index condition recorded)."""

    table: str = ""
    index_name: str = ""
    index_cond: Optional[Expr] = None
    predicate: Optional[Expr] = None     # recheck / residual filter
    columns: Optional[list] = None

    def output_columns(self):
        return set(self.columns) if self.columns else None


@dataclass
class Filter(PlanNode):
    predicate: Optional[Expr] = None

    def output_columns(self):
        return self.children[0].output_columns() if self.children else None


@dataclass
class Project(PlanNode):
    columns: list = field(default_factory=list)

    def output_columns(self):
        return set(self.columns)


@dataclass
class Join(PlanNode):
    join_type: str = "inner"             # inner | left | right | full | cross
    condition: Optional[Expr] = None
    algorithm: str = "hash"              # hash | nested_loop | merge

    @property
    def left(self):
        return self.children[0]

    @property
    def right(self):
        return self.children[1]


@dataclass
class Sort(PlanNode):
    keys: list = field(default_factory=list)       # column names
    descending: bool = False

    def output_columns(self):
        return self.children[0].output_columns() if self.children else None


@dataclass
class Aggregate(PlanNode):
    group_by: list = field(default_factory=list)
    aggregates: list = field(default_factory=list)  # e.g. ["count(*)", "sum(x)"]
    having: Optional[Expr] = None

    def output_columns(self):
        return set(self.group_by) | set(self.aggregates)


@dataclass
class Limit(PlanNode):
    count: int = 0
    offset: int = 0

    def output_columns(self):
        return self.children[0].output_columns() if self.children else None


def tables_in(node: PlanNode) -> set:
    out = set()
    for n in node.walk():
        table = getattr(n, "table", None)
        if table:
            out.add(table)
    return out
