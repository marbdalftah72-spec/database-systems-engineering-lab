#!/usr/bin/env python3
"""Mega 5/5 -- Database + OS: command-line interface.

Pure-stdlib REPL skeleton plus ``bench`` / ``query`` / ``tables`` /
``serve`` subcommands.

Engine integration
------------------
If a sibling part of this project provides an importable engine module
(``engine``, ``database`` or ``db`` exposing ``Database``/``Engine`` with an
``execute(sql)`` method), the CLI uses it.  Otherwise it falls back to
:class:`FallbackDB`, a tiny in-memory engine supporting a documented SQL
subset, so the CLI always runs standalone:

    CREATE TABLE t (id INT, name TEXT);
    INSERT INTO t VALUES (1, 'amr');
    INSERT INTO t (id, name) VALUES (2, 'sara');
    SELECT * FROM t;
    SELECT id, name FROM t WHERE id = 1;
    DELETE FROM t WHERE id = 2;
    DROP TABLE t;
    SHOW TABLES;

REPL meta-commands: ``.help`` ``.tables`` ``.schema <t>`` ``.bench``
``.clear`` ``.exit`` (aliases: ``help``/``exit``/``quit``).
"""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import re
import sys
from pathlib import Path
from typing import Any, Iterable, Optional, TextIO

__version__ = "0.1.0"
PROJECT_DIR = Path(__file__).resolve().parent
WEB_DIR = PROJECT_DIR / "web"

BANNER = (
    f"MegaDB + OS Lab CLI v{__version__}  |  واجهة قاعدة البيانات ونظام التشغيل\n"
    "Type .help for commands, .exit to quit.  اكتب .help للمساعدة"
)

HELP_TEXT = """\
Commands / الأوامر:
  .help                 show this help            عرض المساعدة
  .tables               list tables               عرض الجداول
  .schema <table>       show table schema         عرض بنية جدول
  .bench [rows]         run insert/query bench    تشغيل قياس الأداء
  .clear                clear the screen          مسح الشاشة
  .exit / quit          leave the REPL            الخروج
SQL subset / لغة SQL المدعومة (fallback engine):
  CREATE TABLE t (id INT, name TEXT);
  INSERT INTO t VALUES (1, 'amr');
  SELECT * FROM t [WHERE col = value];
  DELETE FROM t [WHERE col = value];
  DROP TABLE t;   SHOW TABLES;
"""


# --------------------------------------------------------------------------
# Fallback in-memory engine
# --------------------------------------------------------------------------
class SQLError(Exception):
    """Raised for unsupported / malformed SQL in the fallback engine."""


def _split_top_level(text: str) -> list[str]:
    """Split on commas that are not inside quotes or parentheses."""
    parts, buf, depth, quote = [], [], 0, None
    for ch in text:
        if quote:
            buf.append(ch)
            if ch == quote:
                quote = None
        elif ch in ("'", '"'):
            quote = ch
            buf.append(ch)
        elif ch == "(":
            depth += 1
            buf.append(ch)
        elif ch == ")":
            depth -= 1
            buf.append(ch)
        elif ch == "," and depth == 0:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _parse_value(token: str) -> Any:
    token = token.strip()
    if len(token) >= 2 and token[0] == token[-1] and token[0] in ("'", '"'):
        return token[1:-1].replace("''", "'")
    if token.upper() == "NULL":
        return None
    if token.upper() in ("TRUE", "FALSE"):
        return token.upper() == "TRUE"
    try:
        return int(token)
    except ValueError:
        pass
    try:
        return float(token)
    except ValueError:
        return token


class FallbackDB:
    """Tiny in-memory table store used when no integrated engine exists."""

    name = "standalone-fallback"

    def __init__(self, seed_demo: bool = True) -> None:
        self.tables: dict[str, dict[str, Any]] = {}
        if seed_demo:
            self.execute("CREATE TABLE users (id INT, name TEXT, city TEXT)")
            for row in [(1, "amr", "Cairo"), (2, "sara", "Giza"),
                        (3, "omar", "Alexandria")]:
                self.execute(f"INSERT INTO users VALUES {row!r}".replace('"', "'"))

    # -- introspection -----------------------------------------------------
    def list_tables(self) -> list[str]:
        return sorted(self.tables)

    def schema(self, table: str) -> Optional[list[str]]:
        entry = self.tables.get(table.lower())
        return list(entry["columns"]) if entry else None

    # -- execution ---------------------------------------------------------
    def execute(self, sql: str) -> dict[str, Any]:
        stmt = sql.strip().rstrip(";").strip()
        if not stmt:
            return self._result([], [], "empty statement / جملة فارغة")
        upper = stmt.upper()
        if upper in ("SHOW TABLES", "SHOW TABLES;"):
            rows = [(t,) for t in self.list_tables()]
            return self._result(["table"], rows, f"{len(rows)} table(s)")
        if upper.startswith("CREATE TABLE"):
            return self._create(stmt)
        if upper.startswith("INSERT INTO"):
            return self._insert(stmt)
        if upper.startswith("SELECT"):
            return self._select(stmt)
        if upper.startswith("DELETE FROM"):
            return self._delete(stmt)
        if upper.startswith("DROP TABLE"):
            return self._drop(stmt)
        raise SQLError(f"unsupported SQL / جملة غير مدعومة: {stmt[:60]}")

    @staticmethod
    def _result(columns, rows, message) -> dict[str, Any]:
        return {"ok": True, "columns": list(columns),
                "rows": [tuple(r) for r in rows],
                "rowcount": len(rows), "message": message}

    def _entry(self, table: str) -> dict[str, Any]:
        entry = self.tables.get(table.lower())
        if entry is None:
            raise SQLError(f"no such table / جدول غير موجود: {table}")
        return entry

    def _create(self, stmt: str) -> dict[str, Any]:
        m = re.match(r"CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?(\w+)\s*\((.+)\)$",
                     stmt, re.I | re.S)
        if not m:
            raise SQLError("expected: CREATE TABLE name (col TYPE, ...)")
        name, cols_raw = m.group(1).lower(), m.group(2)
        if name in self.tables:
            raise SQLError(f"table already exists / الجدول موجود: {name}")
        columns = [c.split()[0].lower() for c in _split_top_level(cols_raw)]
        if not columns:
            raise SQLError("table needs at least one column")
        self.tables[name] = {"columns": columns, "rows": []}
        return self._result([], [], f"created table {name} ({', '.join(columns)})")

    def _insert(self, stmt: str) -> dict[str, Any]:
        m = re.match(r"INSERT\s+INTO\s+(\w+)\s*(?:\(([^)]*)\))?\s*VALUES\s*\((.+)\)$",
                     stmt, re.I | re.S)
        if not m:
            raise SQLError("expected: INSERT INTO t [(cols)] VALUES (...)")
        entry = self._entry(m.group(1))
        values = [_parse_value(v) for v in _split_top_level(m.group(3))]
        if m.group(2):
            cols = [c.strip().lower() for c in m.group(2).split(",")]
            if len(cols) != len(values):
                raise SQLError("column/value count mismatch")
            row = [None] * len(entry["columns"])
            for col, val in zip(cols, values):
                if col not in entry["columns"]:
                    raise SQLError(f"no such column / عمود غير موجود: {col}")
                row[entry["columns"].index(col)] = val
        else:
            if len(values) != len(entry["columns"]):
                raise SQLError(
                    f"expected {len(entry['columns'])} values, got {len(values)}")
            row = values
        entry["rows"].append(tuple(row))
        return self._result([], [], "1 row inserted / تم إدخال صف")

    def _where(self, entry, where: Optional[str]):
        if not where:
            return list(entry["rows"])
        m = re.match(r"(\w+)\s*(=|!=|<>|>=|<=|>|<)\s*(.+)$", where.strip())
        if not m:
            raise SQLError("WHERE supports: col <op> value")
        col, op, raw = m.group(1).lower(), m.group(2), _parse_value(m.group(3))
        if col not in entry["columns"]:
            raise SQLError(f"no such column / عمود غير موجود: {col}")
        idx = entry["columns"].index(col)
        ops = {"=": lambda a: a == raw, "!=": lambda a: a != raw,
               "<>": lambda a: a != raw, ">": lambda a: a is not None and a > raw,
               "<": lambda a: a is not None and a < raw,
               ">=": lambda a: a is not None and a >= raw,
               "<=": lambda a: a is not None and a <= raw}
        return [r for r in entry["rows"] if ops[op](r[idx])]

    def _select(self, stmt: str) -> dict[str, Any]:
        m = re.match(r"SELECT\s+(.+?)\s+FROM\s+(\w+)(?:\s+WHERE\s+(.+))?$",
                     stmt, re.I | re.S)
        if not m:
            raise SQLError("expected: SELECT cols FROM t [WHERE col = value]")
        entry = self._entry(m.group(2))
        rows = self._where(entry, m.group(3))
        cols_raw = m.group(1).strip()
        if cols_raw == "*":
            columns = entry["columns"]
            picked = rows
        else:
            columns = [c.strip().lower() for c in cols_raw.split(",")]
            for col in columns:
                if col not in entry["columns"]:
                    raise SQLError(f"no such column / عمود غير موجود: {col}")
            idxs = [entry["columns"].index(c) for c in columns]
            picked = [tuple(r[i] for i in idxs) for r in rows]
        return self._result(columns, picked, f"{len(picked)} row(s)")

    def _delete(self, stmt: str) -> dict[str, Any]:
        m = re.match(r"DELETE\s+FROM\s+(\w+)(?:\s+WHERE\s+(.+))?$", stmt, re.I | re.S)
        if not m:
            raise SQLError("expected: DELETE FROM t [WHERE col = value]")
        entry = self._entry(m.group(1))
        doomed = self._where(entry, m.group(2))
        entry["rows"] = [r for r in entry["rows"] if r not in doomed]
        return self._result([], [], f"{len(doomed)} row(s) deleted / تم الحذف")

    def _drop(self, stmt: str) -> dict[str, Any]:
        m = re.match(r"DROP\s+TABLE\s+(?:IF\s+EXISTS\s+)?(\w+)$", stmt, re.I)
        if not m:
            raise SQLError("expected: DROP TABLE name")
        name = m.group(1).lower()
        self._entry(name)
        del self.tables[name]
        return self._result([], [], f"dropped table {name}")


def load_engine() -> Any:
    """Return an integrated engine if a sibling part provides one, else fallback."""
    if str(PROJECT_DIR) not in sys.path:
        sys.path.insert(0, str(PROJECT_DIR))
    for mod_name in ("engine", "database", "db"):
        try:
            module = importlib.import_module(mod_name)
        except Exception:
            continue
        for cls_name in ("Database", "Engine", "DB"):
            cls = getattr(module, cls_name, None)
            if cls is None:
                continue
            try:
                instance = cls()
            except Exception:
                continue
            if hasattr(instance, "execute"):
                return instance
    return FallbackDB()


# --------------------------------------------------------------------------
# Rendering helpers
# --------------------------------------------------------------------------
def format_result(result: dict[str, Any]) -> str:
    columns, rows = result.get("columns") or [], result.get("rows") or []
    if not columns:
        return str(result.get("message", "ok"))
    widths = [len(str(c)) for c in columns]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len("" if cell is None else str(cell)))

    def line(cells: Iterable[Any]) -> str:
        return " | ".join(
            ("" if c is None else str(c)).ljust(widths[i])
            for i, c in enumerate(cells))

    out = [line(columns), "-+-".join("-" * w for w in widths)]
    out += [line(r) for r in rows]
    out.append(f"({result.get('rowcount', len(rows))} row(s))")
    return "\n".join(out)


def _load_bench_module():
    """Load bench/bench.py by path (works with or without a package)."""
    path = PROJECT_DIR / "bench" / "bench.py"
    if not path.exists():
        return None
    spec = importlib.util.spec_from_file_location("mega5_bench", path)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_bench(rows: int = 1000, queries: int = 500, seed: int = 42,
              as_json: bool = False) -> str:
    module = _load_bench_module()
    if module is None:  # bench part not integrated yet: minimal inline timing
        import time
        start = time.perf_counter()
        store = {i: f"value-{i}" for i in range(rows)}
        for i in range(queries):
            _ = store.get(i % max(rows, 1))
        elapsed = time.perf_counter() - start
        payload = {"engine": "inline-fallback", "rows": rows, "queries": queries,
                   "total_s": round(elapsed, 6)}
        return json.dumps(payload, indent=2) if as_json else str(payload)
    result = module.run_benchmark(rows=rows, queries=queries, seed=seed)
    return json.dumps(result, indent=2, ensure_ascii=False) if as_json \
        else module.format_report(result)


# --------------------------------------------------------------------------
# REPL
# --------------------------------------------------------------------------
class ReplSession:
    """One REPL session; ``handle`` returns text to print, or None to exit."""

    def __init__(self, db: Any = None) -> None:
        self.db = db if db is not None else load_engine()

    def handle(self, line: str) -> Optional[str]:
        text = line.strip()
        if not text:
            return ""
        low = text.lower()
        if low in (".exit", "exit", "quit", ".quit"):
            return None
        if low in (".help", "help", "?"):
            return HELP_TEXT
        if low == ".clear":
            return "\033[2J\033[H"
        if low == ".tables":
            tables = self.db.list_tables() if hasattr(self.db, "list_tables") \
                else [r[0] for r in self.db.execute("SHOW TABLES")["rows"]]
            return "\n".join(tables) if tables else "(no tables / لا توجد جداول)"
        if low.startswith(".schema"):
            parts = text.split()
            if len(parts) != 2:
                return "usage: .schema <table>"
            cols = self.db.schema(parts[1]) if hasattr(self.db, "schema") else None
            return (f"{parts[1]}({', '.join(cols)})" if cols
                    else f"no such table / جدول غير موجود: {parts[1]}")
        if low.startswith(".bench"):
            parts = text.split()
            rows = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 1000
            return run_bench(rows=rows, queries=max(50, rows // 2))
        try:
            return format_result(self.db.execute(text))
        except Exception as exc:  # SQLError or integrated-engine error
            return f"Error / خطأ: {exc}"


def run_repl(stdin: TextIO = sys.stdin, stdout: TextIO = sys.stdout,
             db: Any = None) -> int:
    session = ReplSession(db)
    print(BANNER, file=stdout)
    interactive = bool(getattr(stdin, "isatty", lambda: False)())
    while True:
        if interactive:
            print("megadb> ", end="", file=stdout, flush=True)
        line = stdin.readline()
        if line == "":  # EOF
            print("", file=stdout)
            return 0
        output = session.handle(line)
        if output is None:
            print("bye / إلى اللقاء", file=stdout)
            return 0
        if output:
            print(output, file=stdout)


# --------------------------------------------------------------------------
# argparse entry point
# --------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cli.py",
        description="MegaDB + OS Lab CLI / واجهة قاعدة البيانات ونظام التشغيل")
    parser.add_argument("--version", action="version",
                        version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("repl", help="interactive REPL (default) / الوضع التفاعلي")

    p_bench = sub.add_parser("bench", help="insert/query benchmark / قياس الأداء")
    p_bench.add_argument("--rows", type=int, default=5000)
    p_bench.add_argument("--queries", type=int, default=2000)
    p_bench.add_argument("--seed", type=int, default=42)
    p_bench.add_argument("--json", action="store_true", help="JSON output")

    p_query = sub.add_parser("query", help="run one SQL statement / تنفيذ جملة SQL")
    p_query.add_argument("sql", help="e.g. \"SELECT * FROM users\"")
    p_query.add_argument("--json", action="store_true", help="JSON output")

    sub.add_parser("tables", help="list tables / عرض الجداول")

    p_serve = sub.add_parser("serve", help="serve web/ dashboard / تشغيل اللوحة")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    return parser


def serve_dashboard(host: str = "127.0.0.1", port: int = 8000) -> int:
    """Serve the static dashboard in web/ (stdlib http.server)."""
    import functools
    import http.server

    if not (WEB_DIR / "index.html").exists():
        print(f"dashboard not found: {WEB_DIR / 'index.html'}", file=sys.stderr)
        return 1
    handler = functools.partial(http.server.SimpleHTTPRequestHandler,
                                directory=str(WEB_DIR))
    with http.server.ThreadingHTTPServer((host, port), handler) as server:
        print(f"dashboard: http://{host}:{port}/  (Ctrl+C to stop)")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nstopped / تم الإيقاف")
    return 0


def main(argv: Optional[list[str]] = None, stdin: TextIO = sys.stdin,
         stdout: TextIO = sys.stdout) -> int:
    args = build_parser().parse_args(argv)
    command = args.command or "repl"
    if command == "repl":
        return run_repl(stdin=stdin, stdout=stdout)
    if command == "bench":
        print(run_bench(rows=args.rows, queries=args.queries,
                        seed=args.seed, as_json=args.json), file=stdout)
        return 0
    if command == "query":
        db = load_engine()
        try:
            result = db.execute(args.sql)
        except Exception as exc:
            print(f"Error / خطأ: {exc}", file=stdout)
            return 1
        if args.json:
            print(json.dumps(result, ensure_ascii=False, default=str), file=stdout)
        else:
            print(format_result(result), file=stdout)
        return 0
    if command == "tables":
        db = load_engine()
        names = db.list_tables() if hasattr(db, "list_tables") else \
            [r[0] for r in db.execute("SHOW TABLES")["rows"]]
        for name in names:
            print(name, file=stdout)
        return 0
    if command == "serve":
        return serve_dashboard(host=args.host, port=args.port)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
