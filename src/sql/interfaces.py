"""Table / catalog interfaces the executor runs against, plus adapters.

The executor never touches a concrete storage engine directly; it
talks to these protocols.  :class:`InMemoryDatabase` (in
``executor.py``) is the reference implementation.  Other parts of the
project (a B-tree / page-file storage layer, say) can plug in by
implementing :class:`Table` + :class:`Catalog`, or by wrapping an
existing object with one of the adapter stubs at the bottom.

Row representation: a plain ``dict`` mapping column name -> Python
value (``int`` / ``float`` / ``str`` / ``bool`` / ``None`` for NULL).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Iterator, Optional, Protocol, runtime_checkable

from .ast_nodes import ColumnDef


@runtime_checkable
class Table(Protocol):
    """Minimal table contract used by planner + executor."""

    name: str
    columns: list  # list[ColumnDef], in declaration order

    def scan(self) -> Iterator[dict]:
        """Yield every row as a dict (order = insertion order)."""
        ...

    def row_count(self) -> int:
        ...

    def indexed_columns(self) -> dict:
        """Map lower-cased column name -> index name for usable indexes.
        Only single-column indexes need be reported here; the planner
        uses the leading column of a composite index too."""
        ...

    def index_lookup(self, column: str, op: str, value: object) -> Optional[list]:
        """Rows matching ``column <op> value`` via an index, or None
        when no index can serve the predicate (caller falls back to a
        sequential scan).  Returned rows are candidates: the executor
        still re-checks the full WHERE clause."""
        ...


@runtime_checkable
class Catalog(Protocol):
    """Collection of tables the executor can look up by name."""

    def get_table(self, name: str) -> Optional[Table]:
        ...

    def table_names(self) -> list:
        ...


@dataclass
class TableStats:
    """Statistics the planner uses for scan / join-order choices."""
    name: str
    row_count: int = 0
    indexed_columns: dict = field(default_factory=dict)  # col -> index name
    distinct_counts: dict = field(default_factory=dict)  # col -> approx NDV

    def selectivity_eq(self, column: str) -> float:
        ndv = self.distinct_counts.get(column.lower())
        if ndv:
            return max(1.0 / ndv, 1.0 / max(self.row_count, 1))
        return 0.1  # default guess for an equality predicate


def stats_from_table(table: Table) -> TableStats:
    """Build planner statistics from any Table implementation."""
    distinct: dict = {}
    rows = list(table.scan())
    for col in table.columns:
        seen = {row.get(col.name) for row in rows}
        seen.discard(None)
        distinct[col.name.lower()] = max(len(seen), 1)
    return TableStats(
        name=table.name,
        row_count=len(rows),
        indexed_columns=dict(table.indexed_columns()),
        distinct_counts=distinct,
    )


# --------------------------------------------------------------------------
# Adapter stubs
# --------------------------------------------------------------------------
class StorageAdapter:
    """Base stub for adapting an external storage engine.

    Subclasses implement :meth:`load_table` / :meth:`store_table`;
    the executor-facing :class:`Catalog` surface is provided here on
    top of an in-memory cache.  The default methods raise
    ``NotImplementedError`` -- this is intentionally a stub for the
    storage part of the project to fill in.
    """

    def __init__(self) -> None:
        self._cache: dict = {}

    # -- to be implemented by a real storage engine ---------------------
    def load_table(self, name: str) -> Optional[Table]:
        raise NotImplementedError("StorageAdapter.load_table is a stub")

    def store_table(self, table: Table) -> None:
        raise NotImplementedError("StorageAdapter.store_table is a stub")

    def list_tables(self) -> list:
        raise NotImplementedError("StorageAdapter.list_tables is a stub")

    # -- Catalog surface --------------------------------------------------
    def get_table(self, name: str) -> Optional[Table]:
        key = name.lower()
        if key not in self._cache:
            table = self.load_table(name)
            if table is None:
                return None
            self._cache[key] = table
        return self._cache[key]

    def table_names(self) -> list:
        return list(self.list_tables())

    def flush(self) -> None:
        for table in self._cache.values():
            self.store_table(table)


class DictTableAdapter:
    """Adapt a plain ``{table: [row, ...]}`` mapping (or an object with
    ``.rows`` / ``.columns`` attributes) to the Table protocol.

    Read-only: mutations raise.  Useful for tests and for feeding
    query results from another subsystem into the executor.
    """

    def __init__(self, name: str, rows: Iterable[dict],
                 columns: Optional[list] = None):
        self.name = name
        self._rows = [dict(r) for r in rows]
        if columns is None:
            names: list = []
            for row in self._rows:
                for key in row:
                    if key not in names:
                        names.append(key)
            columns = [ColumnDef(n) for n in names]
        self.columns = columns

    @classmethod
    def from_object(cls, obj, name: Optional[str] = None) -> "DictTableAdapter":
        rows = getattr(obj, "rows", None)
        if rows is None:
            raise TypeError("object has no .rows attribute to adapt")
        cols = getattr(obj, "columns", None)
        if cols and not isinstance(cols[0], ColumnDef):
            cols = [ColumnDef(str(c)) for c in cols]
        return cls(name or getattr(obj, "name", "adapted"), rows, cols)

    def scan(self) -> Iterator[dict]:
        return iter([dict(r) for r in self._rows])

    def row_count(self) -> int:
        return len(self._rows)

    def indexed_columns(self) -> dict:
        return {}

    def index_lookup(self, column: str, op: str, value: object):
        return None


class DictCatalogAdapter:
    """Catalog over a ``{name: [row, ...]}`` dict, via DictTableAdapter."""

    def __init__(self, data: dict):
        self._tables = {
            name.lower(): DictTableAdapter(name, rows)
            for name, rows in data.items()
        }

    def get_table(self, name: str) -> Optional[Table]:
        return self._tables.get(name.lower())

    def table_names(self) -> list:
        return [t.name for t in self._tables.values()]
