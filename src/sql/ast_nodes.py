"""AST node definitions for the SQL dialect.

All nodes are plain dataclasses.  Expression nodes share the
:class:`Expr` base so the parser / planner / executor can dispatch on
type.  ``__repr__`` of the dataclasses doubles as a readable dump for
debugging and for ``EXPLAIN``-style output.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


# --------------------------------------------------------------------------
# Expressions
# --------------------------------------------------------------------------
class Expr:
    """Base class for every expression node."""


@dataclass
class Literal(Expr):
    value: object  # int | float | str | bool | None


@dataclass
class Param(Expr):
    index: int  # 0-based position of the ? placeholder


@dataclass
class ColumnRef(Expr):
    name: str
    table: Optional[str] = None  # qualifier (table name or alias)

    def __str__(self) -> str:
        return f"{self.table}.{self.name}" if self.table else self.name


@dataclass
class Star(Expr):
    table: Optional[str] = None  # t.* when qualified


@dataclass
class BinaryOp(Expr):
    op: str  # AND OR = <> < <= > >= + - * / %
    left: Expr
    right: Expr


@dataclass
class UnaryOp(Expr):
    op: str  # NOT, - (negate), + 
    operand: Expr


@dataclass
class IsNull(Expr):
    operand: Expr
    negated: bool = False  # IS NOT NULL


@dataclass
class InList(Expr):
    operand: Expr
    items: list  # list[Expr]
    negated: bool = False


@dataclass
class Between(Expr):
    operand: Expr
    low: Expr
    high: Expr
    negated: bool = False


@dataclass
class Like(Expr):
    operand: Expr
    pattern: Expr
    negated: bool = False


@dataclass
class Aggregate(Expr):
    func: str               # COUNT SUM AVG MIN MAX (upper-case)
    arg: Optional[Expr]     # None only for COUNT(*)
    distinct: bool = False


@dataclass
class ScalarFunc(Expr):
    name: str               # UPPER LOWER LENGTH ABS COALESCE ...
    args: list = field(default_factory=list)


AGGREGATE_FUNCS = frozenset({"COUNT", "SUM", "AVG", "MIN", "MAX"})


def contains_aggregate(expr: Optional[Expr]) -> bool:
    """True if *expr* contains any aggregate call (not descending into
    a nested aggregate's argument, which SQL forbids anyway)."""
    if expr is None:
        return False
    if isinstance(expr, Aggregate):
        return True
    for attr in ("left", "right", "operand", "low", "high", "pattern"):
        child = getattr(expr, attr, None)
        if isinstance(child, Expr) and contains_aggregate(child):
            return True
    for attr in ("items", "args"):
        for child in getattr(expr, attr, []) or []:
            if isinstance(child, Expr) and contains_aggregate(child):
                return True
    return False


def iter_column_refs(expr: Optional[Expr]):
    """Yield every ColumnRef in *expr* (depth-first)."""
    if expr is None:
        return
    if isinstance(expr, ColumnRef):
        yield expr
        return
    for attr in ("left", "right", "operand", "low", "high", "pattern", "arg"):
        child = getattr(expr, attr, None)
        if isinstance(child, Expr):
            yield from iter_column_refs(child)
    for attr in ("items", "args"):
        for child in getattr(expr, attr, []) or []:
            if isinstance(child, Expr):
                yield from iter_column_refs(child)


def conjuncts(expr: Optional[Expr]) -> list:
    """Split a WHERE expression into top-level AND conjuncts."""
    if expr is None:
        return []
    if isinstance(expr, BinaryOp) and expr.op == "AND":
        return conjuncts(expr.left) + conjuncts(expr.right)
    return [expr]


# --------------------------------------------------------------------------
# Statements
# --------------------------------------------------------------------------
class Statement:
    """Base class for every statement node."""


@dataclass
class ColumnDef:
    name: str
    type_name: str = "TEXT"          # INT / REAL / TEXT / BOOLEAN / ...
    primary_key: bool = False
    not_null: bool = False
    unique: bool = False
    default: Optional[Expr] = None


@dataclass
class CreateTable(Statement):
    name: str
    columns: list                    # list[ColumnDef]
    if_not_exists: bool = False
    primary_key: list = field(default_factory=list)  # composite PK cols


@dataclass
class DropTable(Statement):
    name: str
    if_exists: bool = False


@dataclass
class CreateIndex(Statement):
    name: str
    table: str
    columns: list                    # list[str]
    unique: bool = False
    if_not_exists: bool = False


@dataclass
class Insert(Statement):
    table: str
    columns: Optional[list]          # None = all columns, in order
    rows: list                       # list[list[Expr]]


@dataclass
class TableRef:
    name: str
    alias: Optional[str] = None

    @property
    def qualifier(self) -> str:
        return self.alias or self.name


@dataclass
class JoinClause:
    kind: str                        # INNER LEFT RIGHT FULL CROSS
    table: TableRef
    on: Optional[Expr] = None        # None for CROSS


@dataclass
class SelectItem:
    expr: Expr
    alias: Optional[str] = None


@dataclass
class OrderByItem:
    expr: Expr
    descending: bool = False


@dataclass
class Select(Statement):
    items: list                      # list[SelectItem]
    from_table: Optional[TableRef] = None
    joins: list = field(default_factory=list)       # list[JoinClause]
    where: Optional[Expr] = None
    group_by: list = field(default_factory=list)    # list[Expr]
    having: Optional[Expr] = None
    order_by: list = field(default_factory=list)    # list[OrderByItem]
    limit: Optional[int] = None
    offset: int = 0
    distinct: bool = False


@dataclass
class Update(Statement):
    table: str
    assignments: list                # list[tuple[str, Expr]]
    where: Optional[Expr] = None


@dataclass
class Delete(Statement):
    table: str
    where: Optional[Expr] = None
