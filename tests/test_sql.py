"""Tests for src/sql: tokenizer, parser, planner, executor.

Run from the project root:  python3 -m pytest tests/test_sql.py
(or plain unittest discovery).  Pure stdlib.
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.sql import (  # noqa: E402
    DictCatalogAdapter, ExecutionError, Executor, ParseError, Planner,
    TableStats, TokenType, TokenizeError, parse, parse_many, tokenize,
)
from src.sql import ast_nodes as ast  # noqa: E402


def make_db():
    ex = Executor()
    ex.executescript("""
        CREATE TABLE dept (id INT PRIMARY KEY, name TEXT UNIQUE);
        CREATE TABLE emp (
            id INT PRIMARY KEY, name TEXT NOT NULL, dept_id INT,
            salary REAL DEFAULT 0, manager_id INT
        );
        INSERT INTO dept VALUES (1, 'eng'), (2, 'ops'), (3, 'empty');
        INSERT INTO emp VALUES
            (1, 'ada', 1, 100, NULL),
            (2, 'alan', 1, 90, 1),
            (3, 'grace', 2, 80, 1),
            (4, 'edsger', 2, NULL, 3),
            (5, 'barbara', NULL, 70, NULL);
    """)
    return ex


class TestTokenizer(unittest.TestCase):
    def test_keywords_case_insensitive(self):
        toks = tokenize("SeLeCt FrOm")
        self.assertEqual([t.value for t in toks[:2]], ["SELECT", "FROM"])

    def test_numbers_int_and_float(self):
        toks = tokenize("42 3.14 1e3")
        self.assertEqual([t.value for t in toks[:3]], [42, 3.14, 1000.0])

    def test_string_escape(self):
        toks = tokenize("'it''s'")
        self.assertEqual(toks[0].value, "it's")

    def test_operators(self):
        toks = tokenize("a<=1 AND b<>2 AND c!=3")
        ops = [t.value for t in toks if t.type is TokenType.OP]
        self.assertEqual(ops, ["<=", "<>", "!="])

    def test_comments_skipped(self):
        toks = tokenize("SELECT -- note\n x /* block */ FROM t")
        self.assertEqual([t.text for t in toks[:-1]],
                         ["SELECT", "x", "FROM", "t"])

    def test_quoted_identifier(self):
        toks = tokenize('"my col"')
        self.assertEqual(toks[0].type, TokenType.QIDENT)
        self.assertEqual(toks[0].value, "my col")

    def test_unterminated_string_raises(self):
        with self.assertRaises(TokenizeError):
            tokenize("'oops")

    def test_illegal_character_raises(self):
        with self.assertRaises(TokenizeError):
            tokenize("SELECT @")

    def test_eof_terminated(self):
        self.assertEqual(tokenize("SELECT 1")[-1].type, TokenType.EOF)


class TestParser(unittest.TestCase):
    def test_create_table_ast(self):
        stmt = parse("CREATE TABLE t (id INT PRIMARY KEY, name VARCHAR(50) "
                     "NOT NULL DEFAULT 'x', score REAL UNIQUE)")
        self.assertIsInstance(stmt, ast.CreateTable)
        self.assertTrue(stmt.columns[0].primary_key)
        self.assertTrue(stmt.columns[1].not_null)
        self.assertEqual(stmt.columns[1].type_name, "VARCHAR")
        self.assertTrue(stmt.columns[2].unique)

    def test_create_table_composite_pk(self):
        stmt = parse("CREATE TABLE t (a INT, b INT, PRIMARY KEY (a, b))")
        self.assertEqual(stmt.primary_key, ["a", "b"])

    def test_create_index_ast(self):
        stmt = parse("CREATE UNIQUE INDEX idx ON t (a, b)")
        self.assertIsInstance(stmt, ast.CreateIndex)
        self.assertTrue(stmt.unique)
        self.assertEqual(stmt.columns, ["a", "b"])

    def test_insert_multi_row(self):
        stmt = parse("INSERT INTO t (a, b) VALUES (1, 'x'), (2, 'y')")
        self.assertEqual(stmt.columns, ["a", "b"])
        self.assertEqual(len(stmt.rows), 2)

    def test_select_full_shape(self):
        stmt = parse("SELECT DISTINCT a AS x, COUNT(*) FROM t "
                     "JOIN u ON t.id = u.id WHERE a > 1 "
                     "GROUP BY a HAVING COUNT(*) > 2 "
                     "ORDER BY x DESC LIMIT 10 OFFSET 5")
        self.assertTrue(stmt.distinct)
        self.assertEqual(stmt.joins[0].kind, "INNER")
        self.assertEqual(len(stmt.group_by), 1)
        self.assertIsNotNone(stmt.having)
        self.assertTrue(stmt.order_by[0].descending)
        self.assertEqual((stmt.limit, stmt.offset), (10, 5))

    def test_limit_comma_form(self):
        stmt = parse("SELECT * FROM t LIMIT 5, 10")
        self.assertEqual((stmt.offset, stmt.limit), (5, 10))

    def test_left_join_and_aliases(self):
        stmt = parse("SELECT * FROM emp e LEFT OUTER JOIN dept d "
                     "ON e.dept_id = d.id")
        self.assertEqual(stmt.joins[0].kind, "LEFT")
        self.assertEqual(stmt.from_table.alias, "e")

    def test_precedence_or_and_not(self):
        stmt = parse("SELECT * FROM t WHERE NOT a = 1 AND b = 2 OR c = 3")
        self.assertEqual(stmt.where.op, "OR")
        self.assertEqual(stmt.where.left.op, "AND")
        self.assertIsInstance(stmt.where.left.left, ast.UnaryOp)

    def test_arithmetic_precedence(self):
        stmt = parse("SELECT 1 + 2 * 3")
        expr = stmt.items[0].expr
        self.assertEqual(expr.op, "+")
        self.assertEqual(expr.right.op, "*")

    def test_between_in_like_isnull(self):
        stmt = parse("SELECT * FROM t WHERE a BETWEEN 1 AND 5 "
                     "AND b IN (1, 2) AND c LIKE 'x%' AND d IS NOT NULL")
        kinds = [type(c).__name__ for c in ast.conjuncts(stmt.where)]
        self.assertEqual(kinds, ["Between", "InList", "Like", "IsNull"])

    def test_update_delete_ast(self):
        upd = parse("UPDATE t SET a = a + 1, b = 'x' WHERE id = 2")
        self.assertEqual([c for c, _ in upd.assignments], ["a", "b"])
        dele = parse("DELETE FROM t WHERE id = 2")
        self.assertIsInstance(dele, ast.Delete)

    def test_parse_many(self):
        stmts = parse_many("SELECT 1; SELECT 2;; CREATE TABLE t (a INT);")
        self.assertEqual(len(stmts), 3)

    def test_parse_error_on_garbage(self):
        with self.assertRaises(ParseError):
            parse("SELEC 1")

    def test_parse_error_trailing_input(self):
        with self.assertRaises(ParseError):
            parse("SELECT 1 FROM")

    def test_aggregate_distinct(self):
        stmt = parse("SELECT COUNT(DISTINCT dept_id) FROM emp")
        agg = stmt.items[0].expr
        self.assertIsInstance(agg, ast.Aggregate)
        self.assertTrue(agg.distinct)


class TestExecutorBasics(unittest.TestCase):
    def setUp(self):
        self.ex = make_db()

    def q(self, sql, params=()):
        return self.ex.execute(sql, params)

    def test_select_star(self):
        res = self.q("SELECT * FROM dept ORDER BY id")
        self.assertEqual(res.columns, ["id", "name"])
        self.assertEqual(res.rows[0], (1, "eng"))
        self.assertEqual(res.rowcount, 3)

    def test_select_where_and_order_desc(self):
        res = self.q("SELECT name FROM emp WHERE salary >= 90 ORDER BY salary DESC")
        self.assertEqual([r[0] for r in res.rows], ["ada", "alan"])

    def test_where_null_semantics(self):
        # salary NULL row excluded by comparison, included by IS NULL
        self.assertEqual(self.q("SELECT COUNT(*) FROM emp WHERE salary > 0").scalar(), 4)
        res = self.q("SELECT name FROM emp WHERE salary IS NULL")
        self.assertEqual(res.rows, [("edsger",)])

    def test_limit_offset(self):
        res = self.q("SELECT name FROM emp ORDER BY id LIMIT 2 OFFSET 1")
        self.assertEqual([r[0] for r in res.rows], ["alan", "grace"])

    def test_expression_and_alias(self):
        res = self.q("SELECT name, salary * 2 AS double FROM emp WHERE id = 1")
        self.assertEqual(res.columns, ["name", "double"])
        self.assertEqual(res.rows, [("ada", 200)])

    def test_params(self):
        res = self.q("SELECT name FROM emp WHERE id = ?", (3,))
        self.assertEqual(res.rows, [("grace",)])

    def test_insert_default_and_partial_columns(self):
        self.q("INSERT INTO emp (id, name) VALUES (9, 'new')")
        res = self.q("SELECT salary, dept_id FROM emp WHERE id = 9")
        self.assertEqual(res.rows, [(0, None)])

    def test_insert_rowcount(self):
        res = self.q("INSERT INTO dept VALUES (4, 'hr'), (5, 'legal')")
        self.assertEqual(res.rowcount, 2)

    def test_pk_violation(self):
        with self.assertRaises(ExecutionError):
            self.q("INSERT INTO dept VALUES (1, 'dup')")

    def test_unique_violation(self):
        with self.assertRaises(ExecutionError):
            self.q("INSERT INTO dept VALUES (9, 'eng')")

    def test_not_null_violation(self):
        with self.assertRaises(ExecutionError):
            self.q("INSERT INTO emp (id, name) VALUES (9, NULL)")

    def test_multi_row_insert_atomic(self):
        with self.assertRaises(ExecutionError):
            self.q("INSERT INTO dept VALUES (4, 'hr'), (1, 'dup')")
        self.assertEqual(self.q("SELECT COUNT(*) FROM dept").scalar(), 3)

    def test_update_with_where(self):
        res = self.q("UPDATE emp SET salary = salary + 10 WHERE dept_id = 1")
        self.assertEqual(res.rowcount, 2)
        self.assertEqual(self.q("SELECT salary FROM emp WHERE id = 1").scalar(), 110)

    def test_delete_with_where(self):
        res = self.q("DELETE FROM emp WHERE dept_id IS NULL")
        self.assertEqual(res.rowcount, 1)
        self.assertEqual(self.q("SELECT COUNT(*) FROM emp").scalar(), 4)

    def test_unknown_table_and_column(self):
        with self.assertRaises(ExecutionError):
            self.q("SELECT * FROM nope")
        with self.assertRaises(ExecutionError):
            self.q("SELECT nope FROM emp")

    def test_create_table_if_not_exists_and_drop(self):
        self.q("CREATE TABLE IF NOT EXISTS dept (id INT)")  # no error
        self.q("DROP TABLE dept")
        with self.assertRaises(ExecutionError):
            self.q("SELECT * FROM dept")
        self.q("DROP TABLE IF EXISTS dept")  # no error

    def test_like_in_between(self):
        self.assertEqual(
            [r[0] for r in self.q(
                "SELECT name FROM emp WHERE name LIKE 'A%' ORDER BY id").rows],
            ["ada", "alan"])
        self.assertEqual(self.q(
            "SELECT COUNT(*) FROM emp WHERE dept_id IN (1, 2)").scalar(), 4)
        self.assertEqual(self.q(
            "SELECT COUNT(*) FROM emp WHERE salary BETWEEN 80 AND 95").scalar(), 2)

    def test_distinct(self):
        res = self.q("SELECT DISTINCT dept_id FROM emp ORDER BY dept_id")
        self.assertEqual([r[0] for r in res.rows], [None, 1, 2])

    def test_scalar_functions(self):
        res = self.q("SELECT UPPER(name), LENGTH(name), COALESCE(salary, -1) "
                     "FROM emp WHERE id = 4")
        self.assertEqual(res.rows, [("EDSGER", 6, -1)])

    def test_select_without_from(self):
        self.assertEqual(self.q("SELECT 1 + 2").scalar(), 3)

    def test_order_by_ordinal_and_nulls_first(self):
        res = self.q("SELECT name, salary FROM emp ORDER BY 2")
        self.assertEqual(res.rows[0][0], "edsger")  # NULL salary first ASC
        res = self.q("SELECT name, salary FROM emp ORDER BY 2 DESC")
        self.assertEqual(res.rows[-1][0], "edsger")  # NULL last DESC


class TestJoinsAndAggregates(unittest.TestCase):
    def setUp(self):
        self.ex = make_db()

    def q(self, sql):
        return self.ex.execute(sql)

    def test_inner_join(self):
        res = self.q("SELECT emp.name, dept.name FROM emp "
                     "JOIN dept ON emp.dept_id = dept.id ORDER BY emp.id")
        self.assertEqual(len(res.rows), 4)
        self.assertEqual(res.rows[0], ("ada", "eng"))

    def test_left_join_null_extends(self):
        res = self.q("SELECT emp.name, dept.name FROM emp "
                     "LEFT JOIN dept ON emp.dept_id = dept.id "
                     "WHERE emp.id = 5")
        self.assertEqual(res.rows, [("barbara", None)])

    def test_right_join(self):
        res = self.q("SELECT dept.name, emp.name FROM emp "
                     "RIGHT JOIN dept ON emp.dept_id = dept.id "
                     "ORDER BY dept.id, emp.id")
        self.assertIn(("empty", None), res.rows)
        self.assertEqual(len(res.rows), 5)

    def test_self_join(self):
        res = self.q("SELECT e.name, m.name FROM emp e "
                     "JOIN emp m ON e.manager_id = m.id ORDER BY e.id")
        self.assertEqual(res.rows, [("alan", "ada"), ("grace", "ada"),
                                    ("edsger", "grace")])

    def test_cross_join(self):
        self.assertEqual(self.q(
            "SELECT COUNT(*) FROM dept CROSS JOIN dept d2").scalar(), 9)

    def test_ambiguous_column_raises(self):
        with self.assertRaises(ExecutionError):
            self.q("SELECT name FROM emp JOIN dept ON emp.dept_id = dept.id")

    def test_aggregates_global(self):
        res = self.q("SELECT COUNT(*), COUNT(salary), SUM(salary), "
                     "AVG(salary), MIN(salary), MAX(salary) FROM emp")
        self.assertEqual(res.rows[0][:3], (5, 4, 340))
        self.assertAlmostEqual(res.rows[0][3], 85.0)
        self.assertEqual(res.rows[0][4:], (70, 100))

    def test_aggregate_empty_table(self):
        self.q("CREATE TABLE empty_t (x INT)")
        res = self.q("SELECT COUNT(*), SUM(x) FROM empty_t")
        self.assertEqual(res.rows, [(0, None)])

    def test_count_distinct(self):
        self.assertEqual(self.q(
            "SELECT COUNT(DISTINCT dept_id) FROM emp").scalar(), 2)

    def test_group_by_having(self):
        res = self.q("SELECT dept_id, COUNT(*) AS n, AVG(salary) AS avg_sal "
                     "FROM emp GROUP BY dept_id HAVING COUNT(*) > 1 "
                     "ORDER BY dept_id")
        self.assertEqual([r[0] for r in res.rows], [1, 2])
        self.assertEqual(res.rows[0][1], 2)
        self.assertAlmostEqual(res.rows[0][2], 95.0)

    def test_having_on_alias(self):
        res = self.q("SELECT dept_id, COUNT(*) AS n FROM emp "
                     "GROUP BY dept_id HAVING n > 1 ORDER BY dept_id")
        self.assertEqual(len(res.rows), 2)

    def test_group_by_join(self):
        res = self.q("SELECT dept.name, COUNT(emp.id) AS n FROM dept "
                     "LEFT JOIN emp ON emp.dept_id = dept.id "
                     "GROUP BY dept.name ORDER BY dept.name")
        self.assertEqual(res.rows, [("empty", 0), ("eng", 2), ("ops", 2)])


class TestPlannerAndIndexes(unittest.TestCase):
    def setUp(self):
        self.ex = make_db()

    def test_seq_scan_without_index(self):
        plan = self.ex.explain("SELECT * FROM emp WHERE name = 'ada'")
        self.assertIn("SeqScan", plan)

    def test_index_scan_on_pk(self):
        plan = self.ex.explain("SELECT * FROM emp WHERE id = 1")
        self.assertIn("IndexScan", plan)

    def test_create_index_then_index_scan(self):
        self.ex.execute("CREATE INDEX idx_emp_name ON emp (name)")
        plan = self.ex.explain("SELECT * FROM emp WHERE name = 'ada'")
        self.assertIn("IndexScan", plan)
        self.assertIn("idx_emp_name", plan)
        # and the query still returns the right row through the index
        res = self.ex.execute("SELECT id FROM emp WHERE name = 'ada'")
        self.assertEqual(res.rows, [(1,)])

    def test_index_maintained_on_write(self):
        self.ex.execute("CREATE INDEX idx_sal ON emp (salary)")
        self.ex.execute("INSERT INTO emp VALUES (9, 'zed', 1, 500, NULL)")
        self.ex.execute("UPDATE emp SET salary = 501 WHERE id = 9")
        self.assertEqual(self.ex.execute(
            "SELECT name FROM emp WHERE salary = 501").rows, [("zed",)])
        self.ex.execute("DELETE FROM emp WHERE id = 9")
        self.assertEqual(self.ex.execute(
            "SELECT name FROM emp WHERE salary = 501").rows, [])

    def test_unique_index_creation_duplicate_raises(self):
        with self.assertRaises(ExecutionError):
            self.ex.execute("CREATE UNIQUE INDEX idx_mgr2 ON emp (manager_id)")

    def test_range_index_scan(self):
        self.ex.execute("CREATE INDEX idx_sal2 ON emp (salary)")
        plan = self.ex.explain("SELECT * FROM emp WHERE salary > 85")
        self.assertIn("IndexScan", plan)
        res = self.ex.execute(
            "SELECT name FROM emp WHERE salary > 85 ORDER BY salary")
        self.assertEqual([r[0] for r in res.rows], ["alan", "ada"])

    def test_planner_join_order_small_first(self):
        stats = {
            "big": TableStats("big", row_count=10000),
            "small": TableStats("small", row_count=5),
            "mid": TableStats("mid", row_count=100),
        }
        stmt = parse("SELECT * FROM big JOIN mid ON big.id = mid.id "
                     "JOIN small ON big.id = small.id")
        ordered = Planner(stats).order_joins(stmt)
        self.assertEqual([j.table.name for j in ordered], ["small", "mid"])

    def test_planner_hash_vs_nested_loop(self):
        stats = {"a": TableStats("a", row_count=1000),
                 "b": TableStats("b", row_count=1000)}
        plan = Planner(stats).plan(parse(
            "SELECT * FROM a JOIN b ON a.id = b.id"))
        self.assertEqual(plan.find("Join").join_algo, "hash")
        plan = Planner(stats).plan(parse(
            "SELECT * FROM a JOIN b ON a.x > b.x"))
        self.assertEqual(plan.find("Join").join_algo, "nested_loop")

    def test_explain_tree_shape(self):
        text = self.ex.explain(
            "SELECT dept_id, COUNT(*) FROM emp WHERE id > 0 "
            "GROUP BY dept_id ORDER BY dept_id LIMIT 3")
        for kind in ("Limit", "Project", "Sort", "Aggregate", "Filter"):
            self.assertIn(kind, text)

    def test_dict_adapter_read_only_catalog(self):
        catalog = DictCatalogAdapter({"t": [{"a": 1}, {"a": 2}]})
        ex = Executor(catalog)
        self.assertEqual(ex.execute("SELECT SUM(a) FROM t").scalar(), 3)
        with self.assertRaises(ExecutionError):
            ex.execute("INSERT INTO t VALUES (3)")


if __name__ == "__main__":
    unittest.main()
