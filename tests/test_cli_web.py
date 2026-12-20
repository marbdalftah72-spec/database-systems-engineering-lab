"""Tests for part 8/8: dashboard (web/), CLI (cli.py), bench (bench/bench.py).

Pure stdlib (unittest); also runnable under pytest:
    python3 -m unittest tests.test_cli_web -v     # from project root
    python3 -m pytest tests/test_cli_web.py -q
"""
import importlib.util
import io
import json
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cli = _load("mega5_cli", ROOT / "cli.py")
bench = _load("mega5_bench", ROOT / "bench" / "bench.py")

HTML = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
CSS = (ROOT / "web" / "style.css").read_text(encoding="utf-8")
JS = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
README = (ROOT / "README.md").read_text(encoding="utf-8")


class TestFallbackDB(unittest.TestCase):
    def setUp(self):
        self.db = cli.FallbackDB(seed_demo=False)

    def test_create_insert_select_roundtrip(self):
        self.db.execute("CREATE TABLE t (id INT, name TEXT)")
        self.db.execute("INSERT INTO t VALUES (1, 'amr')")
        self.db.execute("INSERT INTO t (name, id) VALUES ('sara', 2)")
        result = self.db.execute("SELECT * FROM t")
        self.assertEqual(result["columns"], ["id", "name"])
        self.assertEqual(result["rows"], [(1, "amr"), (2, "sara")])

    def test_select_where_and_projection(self):
        db = cli.FallbackDB()  # seeded demo users
        result = db.execute("SELECT name FROM users WHERE city = 'Cairo'")
        self.assertEqual(result["rows"], [("amr",)])
        result = db.execute("SELECT id FROM users WHERE id >= 2")
        self.assertEqual([r[0] for r in result["rows"]], [2, 3])

    def test_show_tables_delete_drop(self):
        self.db.execute("CREATE TABLE a (id INT)")
        self.db.execute("INSERT INTO a VALUES (1)")
        self.db.execute("INSERT INTO a VALUES (2)")
        self.assertEqual(self.db.execute("SHOW TABLES")["rows"], [("a",)])
        self.assertIn("1 row", self.db.execute("DELETE FROM a WHERE id = 1")["message"])
        self.db.execute("DROP TABLE a")
        self.assertEqual(self.db.list_tables(), [])

    def test_errors_raise_sqlerror(self):
        with self.assertRaises(cli.SQLError):
            self.db.execute("SELECT * FROM missing")
        with self.assertRaises(cli.SQLError):
            self.db.execute("GRANT ALL ON t TO x")
        self.db.execute("CREATE TABLE t (id INT)")
        with self.assertRaises(cli.SQLError):
            self.db.execute("INSERT INTO t VALUES (1, 2)")

    def test_schema_and_format_result(self):
        db = cli.FallbackDB()
        self.assertEqual(db.schema("users"), ["id", "name", "city"])
        self.assertIsNone(db.schema("nope"))
        text = cli.format_result(db.execute("SELECT * FROM users"))
        self.assertIn("amr", text)
        self.assertIn("(3 row(s))", text)


class TestReplAndCli(unittest.TestCase):
    def test_repl_meta_commands(self):
        session = cli.ReplSession(cli.FallbackDB())
        self.assertIn(".bench", session.handle(".help"))
        self.assertIn("users", session.handle(".tables"))
        self.assertIn("id, name, city", session.handle(".schema users"))
        self.assertIn("no such table", session.handle(".schema nope"))
        self.assertIsNone(session.handle(".exit"))
        self.assertIsNone(session.handle("quit"))
        self.assertEqual(session.handle("   "), "")

    def test_repl_sql_and_error_recovery(self):
        session = cli.ReplSession(cli.FallbackDB())
        self.assertIn("sara", session.handle("SELECT * FROM users WHERE id = 2"))
        self.assertIn("Error", session.handle("SELECT * FROM missing"))
        # session still usable after an error
        self.assertIn("users", session.handle(".tables"))

    def test_run_repl_scripted_stdin(self):
        stdin = io.StringIO(".tables\nSELECT * FROM users;\n.exit\n")
        stdout = io.StringIO()
        rc = cli.run_repl(stdin=stdin, stdout=stdout, db=cli.FallbackDB())
        self.assertEqual(rc, 0)
        out = stdout.getvalue()
        self.assertIn("MegaDB", out)
        self.assertIn("users", out)
        self.assertIn("omar", out)

    def test_main_query_and_tables(self):
        stdout = io.StringIO()
        self.assertEqual(cli.main(["tables"], stdout=stdout), 0)
        self.assertIn("users", stdout.getvalue())
        stdout = io.StringIO()
        self.assertEqual(
            cli.main(["query", "SELECT name FROM users WHERE id = 1"],
                     stdout=stdout), 0)
        self.assertIn("amr", stdout.getvalue())
        stdout = io.StringIO()
        self.assertEqual(
            cli.main(["query", "--json", "SELECT * FROM users"],
                     stdout=stdout), 0)
        payload = json.loads(stdout.getvalue())
        self.assertEqual(payload["columns"], ["id", "name", "city"])

    def test_main_bad_query_returns_1(self):
        stdout = io.StringIO()
        self.assertEqual(
            cli.main(["query", "SELECT * FROM missing"], stdout=stdout), 1)
        self.assertIn("Error", stdout.getvalue())

    def test_parser_subcommands(self):
        parser = cli.build_parser()
        self.assertEqual(parser.parse_args([]).command, None)
        args = parser.parse_args(["bench", "--rows", "10", "--json"])
        self.assertEqual((args.command, args.rows, args.json), ("bench", 10, True))
        args = parser.parse_args(["serve", "--port", "9000"])
        self.assertEqual(args.port, 9000)

    def test_cli_bench_command_json(self):
        stdout = io.StringIO()
        rc = cli.main(["bench", "--rows", "60", "--queries", "30", "--json"],
                      stdout=stdout)
        self.assertEqual(rc, 0)
        payload = json.loads(stdout.getvalue())
        self.assertEqual(payload["inserts"]["count"], 60)
        self.assertEqual(payload["point_queries"]["hits"], 30)


class TestBench(unittest.TestCase):
    def test_standalone_engine_ops(self):
        eng = bench.StandaloneEngine()
        for k in (5, 1, 3):
            eng.insert(k, f"v{k}")
        self.assertEqual(eng.get(3), "v3")
        self.assertIsNone(eng.get(99))
        self.assertEqual([k for k, _ in eng.range_query(2, 5)], [3, 5])
        self.assertTrue(eng.delete(3))
        self.assertFalse(eng.delete(3))
        self.assertEqual(len(eng), 2)

    def test_percentile_and_summarize(self):
        values = list(range(1, 101))
        self.assertEqual(bench.percentile(values, 50), 50)
        self.assertEqual(bench.percentile(values, 99), 99)
        self.assertEqual(bench.percentile([], 95), 0.0)
        summary = bench.summarize([1.0, 2.0, 3.0])
        self.assertEqual(summary["count"], 3)
        self.assertGreater(summary["ops_per_sec"], 0)

    def test_run_benchmark_standalone(self):
        result = bench.run_benchmark(rows=200, queries=100, seed=7,
                                     engine=bench.StandaloneEngine())
        self.assertEqual(result["engine"], "standalone-fallback")
        self.assertEqual(result["inserts"]["count"], 200)
        self.assertEqual(result["point_queries"]["hits"], 100)
        self.assertGreater(result["range_queries"]["rows_scanned"], 0)
        json.dumps(result)  # must stay JSON-serialisable
        report = bench.format_report(result)
        self.assertIn("inserts", report)
        self.assertIn("ops/s", report)

    def test_run_benchmark_rejects_bad_sizes(self):
        with self.assertRaises(ValueError):
            bench.run_benchmark(rows=0, queries=10,
                                engine=bench.StandaloneEngine())

    def test_make_engine_standalone_and_parser(self):
        self.assertIsInstance(bench.make_engine("standalone"),
                              bench.StandaloneEngine)
        args = bench.build_parser().parse_args(
            ["--rows", "5", "--engine", "standalone", "--json"])
        self.assertEqual((args.rows, args.engine, args.json),
                         (5, "standalone", True))

    def test_bench_main_json_stdout(self):
        import contextlib
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            rc = bench.main(["--rows", "50", "--queries", "20",
                             "--engine", "standalone", "--json"])
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(stdout.getvalue())["rows"], 50)


class TestWebDashboard(unittest.TestCase):
    def test_files_exist_and_no_external_assets(self):
        for rel in ("web/index.html", "web/style.css", "web/app.js",
                    "cli.py", "bench/bench.py", "README.md"):
            self.assertTrue((ROOT / rel).is_file(), rel)
        for blob in (HTML, CSS, JS):
            self.assertNotRegex(blob, r"https?://(cdn|unpkg|fonts\.)")
            self.assertNotIn("<script src=\"http", blob)

    def test_arabic_rtl_default_and_english_toggle(self):
        self.assertIn('<html lang="ar" dir="rtl">', HTML)
        self.assertIn('id="lang-toggle"', HTML)
        self.assertIn("document.documentElement.dir", JS)
        self.assertIn('"rtl"', JS)
        self.assertIn('"ltr"', JS)

    def test_all_panels_present(self):
        for panel in ("tables", "query", "btree", "scheduler", "paging"):
            self.assertIn(f'id="panel-{panel}"', HTML)
            self.assertIn(f'data-tab="{panel}"', HTML)

    def test_query_console_api_wiring_with_mock_fallback(self):
        self.assertIn('id="sql-input"', HTML)
        self.assertIn('id="run-query"', HTML)
        self.assertIn("/api/query", JS)
        self.assertIn("/api/tables", JS)
        self.assertIn("mockExecute", JS)
        self.assertIn("MOCK_DB", JS)

    def test_btree_scheduler_paging_widgets(self):
        self.assertIn('id="btree-viz"', HTML)
        self.assertIn("class BPlusTree", JS)
        self.assertIn('id="gantt"', HTML)
        for algo in ("fcfs", "sjf", "rr"):
            self.assertIn(algo, JS)
        self.assertIn('id="paging-chart"', HTML)
        for algo in ("fifo", "lru", "opt"):
            self.assertIn(algo, JS)

    def test_i18n_keys_cover_html(self):
        keys = set(re.findall(r'data-i18n="(\w+)"', HTML))
        self.assertGreater(len(keys), 15)
        for key in keys:
            # each key must exist in both language dictionaries
            self.assertGreaterEqual(JS.count(key + ":"), 2, key)

    def test_honest_lab_framing(self):
        # Credible framing: a learning/research lab, not a production DB.
        for blob in (HTML, JS, README):
            self.assertRegex(blob.lower(), r"lab|مختبر")
        self.assertRegex(README.lower(), r"not a production|ليست.*إنتاج|not.*production replacement")
        self.assertNotRegex((HTML + README).lower(),
                            r"production-ready|enterprise-grade|drop-in replacement for (postgres|mysql)")


class TestReadme(unittest.TestCase):
    def test_readme_skeleton_sections(self):
        for heading in ("Quick start", "Dashboard", "CLI", "Benchmark",
                        "Engine integration", "TODO"):
            self.assertIn(heading, README)
        self.assertIn("python3 cli.py serve", README)
        self.assertIn("/api/query", README)


if __name__ == "__main__":
    unittest.main()
