"""SQL layer: tokenizer -> parser -> planner -> executor.

Systems-engineering lab implementation (pure stdlib), built to study
how a query engine is structured -- not a production database.

Quick start::

    from src.sql import Executor
    ex = Executor()
    ex.execute("CREATE TABLE t (id INT PRIMARY KEY, name TEXT)")
    ex.execute("INSERT INTO t VALUES (1, 'ada'), (2, 'alan')")
    print(ex.execute("SELECT name FROM t WHERE id > 1").rows)
    print(ex.explain("SELECT * FROM t WHERE id = 1"))
"""
from .ast_nodes import (  # noqa: F401
    Aggregate, BinaryOp, ColumnDef, ColumnRef, CreateIndex, CreateTable,
    Delete, DropTable, Insert, JoinClause, Literal, OrderByItem, Select,
    SelectItem, Star, TableRef, UnaryOp, Update,
)
from .executor import (  # noqa: F401
    ExecutionError, Executor, InMemoryDatabase, InMemoryTable, Index,
    Result, execute_sql,
)
from .interfaces import (  # noqa: F401
    Catalog, DictCatalogAdapter, DictTableAdapter, StorageAdapter, Table,
    TableStats, stats_from_table,
)
from .parser import ParseError, Parser, parse, parse_many  # noqa: F401
from .planner import Plan, Planner  # noqa: F401
from .tokenizer import Token, TokenType, TokenizeError, tokenize  # noqa: F401

__all__ = [
    "Aggregate", "BinaryOp", "Catalog", "ColumnDef", "ColumnRef",
    "CreateIndex", "CreateTable", "Delete", "DictCatalogAdapter",
    "DictTableAdapter", "DropTable", "ExecutionError", "Executor",
    "InMemoryDatabase", "InMemoryTable", "Index", "Insert", "JoinClause",
    "Literal", "OrderByItem", "ParseError", "Parser", "Plan", "Planner",
    "Result", "Select", "SelectItem", "Star", "StorageAdapter", "Table",
    "TableRef", "TableStats", "Token", "TokenType", "TokenizeError",
    "UnaryOp", "Update", "execute_sql", "parse", "parse_many",
    "stats_from_table", "tokenize",
]
