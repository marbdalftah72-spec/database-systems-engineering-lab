"""Tests for src/optimizer: indexes, statistics, cost, rules, EXPLAIN."""
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from optimizer import (  # noqa: E402
    Aggregate, And, Bitmap, BitmapIndex, BitmapScan, BTreeIndex, Column,
    ColumnStats, Compare, CompositeIndex, CostModel, DuplicateKeyError,
    Filter, HashIndex, Histogram, HyperLogLog, InList, IndexInfo, IndexScan,
    IsNull, Join, Limit, Literal, Not, Optimizer, Or, Project, SeqScan,
    Sort, TableStats, UnsupportedOperation, execute, explain,
    explain_analyze, explain_dict, explain_json, simplify_expr,
)
from optimizer.statistics import CardinalityEstimator  # noqa: E402


def col(name, table=None):
    return Column(name, table)


def eq(name, value, table=None):
    return Compare(col(name, table), "=", Literal(value))


_CATALOG = None


def make_catalog():
    global _CATALOG
    if _CATALOG is not None:
        return _CATALOG
    users = TableStats(
        name="users", row_count=10_000, page_count=200, row_width=64,
        columns={
            "id": ColumnStats.from_values("id", list(range(1, 10_001))),
            "city": ColumnStats.from_values(
                "city", [f"city{i % 10}" for i in range(10_000)]),
            "age": ColumnStats.from_values(
                "age", [i % 100 for i in range(10_000)]),
            "name": ColumnStats("name", row_count=10_000, ndistinct=9_000),
        },
        indexes=[
            IndexInfo("users_pkey", ["id"], "btree", unique=True),
            IndexInfo("users_city_idx", ["city"], "btree"),
            IndexInfo("users_age_idx", ["age"], "btree"),
            IndexInfo("users_city_age_idx", ["city", "age"], "composite"),
        ])
    orders = TableStats(
        name="orders", row_count=50_000, page_count=1_000, row_width=64,
        columns={
            "oid": ColumnStats.from_values("oid", list(range(1, 50_001))),
            "user_id": ColumnStats("user_id", row_count=50_000,
                                   ndistinct=5_000),
            "amount": ColumnStats.from_values(
                "amount", [i % 1000 for i in range(50_000)]),
        },
        indexes=[IndexInfo("orders_user_idx", ["user_id"], "hash")])
    items = TableStats(
        name="items", row_count=80_000, page_count=1_600, row_width=64,
        columns={
            "item_id": ColumnStats("item_id", row_count=80_000,
                                   ndistinct=80_000),
            "order_id": ColumnStats("order_id", row_count=80_000,
                                    ndistinct=40_000),
            "sku": ColumnStats("sku", row_count=80_000, ndistinct=500),
        },
        indexes=[IndexInfo("items_order_idx", ["order_id"], "btree")])
    products = TableStats(
        name="products", row_count=500, page_count=10, row_width=64,
        columns={
            "sku": ColumnStats("sku", row_count=500, ndistinct=500),
            "price": ColumnStats.from_values("price", list(range(500))),
        },
        indexes=[IndexInfo("products_pkey", ["sku"], "btree", unique=True)])
    _CATALOG = {t.name: t for t in (users, orders, items, products)}
    return _CATALOG


class TestBTreeIndex(unittest.TestCase):
    def test_insert_search_duplicates(self):
        idx = BTreeIndex(order=4)
        for k, v in [(5, 1), (3, 2), (5, 3), (9, 4)]:
            idx.insert(k, v)
        self.assertEqual(idx.search(5), [1, 3])
        self.assertEqual(idx.search(7), [])
        self.assertEqual(len(idx), 4)
        self.assertEqual(idx.distinct_keys, 3)
        self.assertIn(3, idx)

    def test_splits_keep_sorted_order(self):
        idx = BTreeIndex(order=4)
        keys = list(range(500))
        random.Random(42).shuffle(keys)
        for k in keys:
            idx.insert(k, k * 10)
        self.assertEqual(idx.keys(), list(range(500)))
        self.assertGreater(idx.height, 2)
        for k in (0, 1, 250, 499):
            self.assertEqual(idx.search(k), [k * 10])

    def test_range_search_bounds(self):
        idx = BTreeIndex(order=4)
        idx.bulk_load((k, k) for k in range(100))
        self.assertEqual([k for k, _ in idx.range_search(10, 13)],
                         [10, 11, 12, 13])
        self.assertEqual([k for k, _ in idx.range_search(
            10, 13, lo_inclusive=False, hi_inclusive=False)], [11, 12])
        self.assertEqual(len(idx.range_search(hi=2)), 3)
        self.assertEqual(len(idx.range_search(lo=97)), 3)
        self.assertEqual(idx.range_search(200, 300), [])

    def test_delete_key_and_row(self):
        idx = BTreeIndex(order=4)
        idx.bulk_load([(k, k) for k in range(100)] + [(50, 999)])
        self.assertTrue(idx.delete(50, 999))
        self.assertEqual(idx.search(50), [50])
        self.assertTrue(idx.delete(50))
        self.assertEqual(idx.search(50), [])
        self.assertFalse(idx.delete(50))
        self.assertEqual(idx.search(51), [51])     # neighbours intact
        self.assertEqual(len(idx), 99)

    def test_unique_and_null_rejected(self):
        idx = BTreeIndex(unique=True)
        idx.insert(1, 1)
        with self.assertRaises(DuplicateKeyError):
            idx.insert(1, 2)
        with self.assertRaises(ValueError):
            idx.insert(None, 3)

    def test_min_max_stats_rebuild(self):
        idx = BTreeIndex(order=4)
        idx.bulk_load((k, k) for k in range(50))
        self.assertEqual((idx.min_key(), idx.max_key()), (0, 49))
        for k in range(0, 50, 2):
            idx.delete(k)
        idx.rebuild()
        self.assertEqual(idx.keys(), list(range(1, 50, 2)))
        stats = idx.stats()
        self.assertEqual(stats["entries"], 25)
        self.assertEqual(stats["type"], "btree")


class TestHashIndex(unittest.TestCase):
    def test_insert_search_delete(self):
        idx = HashIndex(initial_buckets=4)
        for i in range(200):
            idx.insert(f"k{i}", i)
        self.assertEqual(idx.search("k42"), [42])
        self.assertEqual(idx.search("nope"), [])
        self.assertTrue(idx.delete("k42"))
        self.assertEqual(idx.search("k42"), [])
        self.assertFalse(idx.delete("k42"))

    def test_grows_and_keeps_load_bounded(self):
        idx = HashIndex(initial_buckets=4)
        idx.bulk_load((i, i) for i in range(1000))
        self.assertGreater(idx.bucket_count, 4)
        self.assertLessEqual(idx.load_factor, 0.75 + 1e-9)
        self.assertTrue(all(idx.search(i) == [i] for i in range(0, 1000, 97)))

    def test_duplicates_unique_range(self):
        idx = HashIndex()
        idx.insert("a", 1)
        idx.insert("a", 2)
        self.assertEqual(sorted(idx.search("a")), [1, 2])
        with self.assertRaises(UnsupportedOperation):
            idx.range_search("a", "z")
        unique = HashIndex(unique=True)
        unique.insert("a", 1)
        with self.assertRaises(DuplicateKeyError):
            unique.insert("a", 2)


class TestBitmapIndex(unittest.TestCase):
    def setUp(self):
        self.idx = BitmapIndex("status_idx")
        for row, status in enumerate(
                ["new", "paid", "new", "shipped", "paid", "new"]):
            self.idx.insert(status, row)

    def test_search_and_in(self):
        self.assertEqual(self.idx.search("new"), [0, 2, 5])
        self.assertEqual(self.idx.search_in(["paid", "shipped"]), [1, 3, 4])
        self.assertEqual(self.idx.search("missing"), [])
        self.assertEqual(self.idx.distinct_keys, 3)

    def test_not_and_range(self):
        self.assertEqual(self.idx.search_not("new"), [1, 3, 4])
        self.assertEqual(self.idx.range_search(lo="paid"), [1, 3, 4])

    def test_combine_across_indexes(self):
        other = BitmapIndex()
        for row in (0, 2, 3):
            other.insert("eg", row)
        both = BitmapIndex.combine(
            [self.idx.bitmap_for("new"), other.bitmap_for("eg")], "and")
        self.assertEqual(both, [0, 2])
        either = BitmapIndex.combine(
            [self.idx.bitmap_for("paid"), other.bitmap_for("eg")], "or")
        self.assertEqual(either, [0, 1, 2, 3, 4])

    def test_bitmap_ops_and_delete(self):
        a, b = Bitmap(0b1010), Bitmap(0b1100)
        self.assertEqual((a & b).row_ids(), [3])
        self.assertEqual((a | b).row_ids(), [1, 2, 3])
        self.assertEqual(len(a), 2)
        self.assertIn(1, a)
        self.assertTrue(self.idx.delete("new", 0))
        self.assertEqual(self.idx.search("new"), [2, 5])
        self.assertTrue(self.idx.delete("new"))
        self.assertEqual(self.idx.search("new"), [])


class TestCompositeIndex(unittest.TestCase):
    def setUp(self):
        self.idx = CompositeIndex(["city", "age"], order=4)
        rows = [("cairo", 30), ("cairo", 25), ("giza", 30),
                ("cairo", 30), ("alex", 40)]
        for rid, values in enumerate(rows):
            self.idx.insert(values, rid)

    def test_exact_and_prefix(self):
        self.assertEqual(sorted(self.idx.search(("cairo", 30))), [0, 3])
        self.assertEqual(sorted(self.idx.prefix_search(("cairo",))), [0, 1, 3])
        self.assertEqual(self.idx.prefix_search({"city": "giza"}), [2])

    def test_prefix_with_range_on_next_column(self):
        self.assertEqual(sorted(self.idx.prefix_search(
            ("cairo",), range_lo=28, range_hi=35)), [0, 3])

    def test_leftmost_prefix_rule(self):
        self.assertEqual(self.idx.usable_prefix(["city", "age"]), 2)
        self.assertEqual(self.idx.usable_prefix(["city"]), 1)
        self.assertEqual(self.idx.usable_prefix(["age"]), 0)   # not leading
        self.assertEqual(self.idx.usable_prefix([]), 0)

    def test_dict_insert_and_validation(self):
        self.idx.insert({"city": "luxor", "age": 22}, 99)
        self.assertEqual(self.idx.search(("luxor", 22)), [99])
        with self.assertRaises(ValueError):
            self.idx.insert(("only-one",), 100)
        self.assertEqual(self.idx.stats()["columns"], ["city", "age"])


class TestStatistics(unittest.TestCase):
    def test_equi_depth_histogram(self):
        hist = Histogram.equi_depth(list(range(1000)), buckets=10)
        self.assertEqual(hist.total, 1000)
        self.assertTrue(all(90 <= c <= 110 for c in hist.counts))
        self.assertAlmostEqual(hist.fraction_below(500), 0.5, delta=0.05)
        self.assertAlmostEqual(hist.fraction_between(250, 750), 0.5, delta=0.05)

    def test_equi_width_histogram_skew(self):
        values = [0] * 900 + list(range(1, 101))
        hist = Histogram.equi_width(values, buckets=10)
        self.assertEqual(hist.counts[0], 900 + 9)   # values 0..9 in bucket 0
        # Within-bucket linear interpolation cannot see the skew at 0:
        # fraction_below(5) ~ half of bucket 0, but the bucket total is exact.
        self.assertGreater(hist.fraction_below(10), 0.85)

    def test_histogram_edges(self):
        hist = Histogram.equi_depth(list(range(100)), buckets=10)
        self.assertEqual(hist.fraction_below(-1), 0.0)
        self.assertEqual(hist.fraction_below(10_000), 1.0)
        self.assertEqual(Histogram.equi_depth([], 10).total, 0)

    def test_column_stats_mcv_and_nulls(self):
        values = ["hot"] * 500 + [f"v{i}" for i in range(400)] + [None] * 100
        stats = ColumnStats.from_values("c", values)
        self.assertEqual(stats.null_frac, 0.1)
        self.assertEqual(stats.ndistinct, 401)
        self.assertAlmostEqual(stats.selectivity_eq("hot"), 0.5)
        self.assertLess(stats.selectivity_eq("v1"), 0.01)
        self.assertEqual(stats.selectivity_eq(None), 0.1)

    def test_range_selectivity_from_histogram(self):
        stats = ColumnStats.from_values("age", list(range(100)) * 100)
        self.assertAlmostEqual(stats.selectivity_range(hi=50), 0.5, delta=0.03)
        self.assertAlmostEqual(
            stats.selectivity_range(lo=90), 0.1, delta=0.03)

    def test_table_stats_from_rows(self):
        rows = [{"id": i, "city": f"c{i % 3}"} for i in range(300)]
        table = TableStats.from_rows("t", rows)
        self.assertEqual(table.row_count, 300)
        self.assertEqual(table.columns["city"].ndistinct, 3)
        self.assertGreaterEqual(table.page_count, 1)

    def test_hyperloglog_distinct(self):
        hll = HyperLogLog()
        for i in range(10_000):
            hll.add(i)
            hll.add(i)                      # duplicates must not inflate
        self.assertAlmostEqual(hll.estimate(), 10_000, delta=600)

    def test_cardinality_and_or_not_in(self):
        catalog = make_catalog()
        est = CardinalityEstimator(catalog)
        sel_and = est.selectivity(And([eq("city", "city1"),
                                       Compare(col("age"), "<", Literal(50))]),
                                  "users")
        self.assertAlmostEqual(sel_and, 0.05, delta=0.01)
        sel_or = est.selectivity(Or([eq("city", "city1"), eq("city", "city2")]),
                                 "users")
        self.assertAlmostEqual(sel_or, 0.19, delta=0.02)
        sel_not = est.selectivity(Not(eq("city", "city1")), "users")
        self.assertAlmostEqual(sel_not, 0.9, delta=0.02)
        sel_in = est.selectivity(
            InList(col("city"), ["city1", "city2", "city3"]), "users")
        self.assertAlmostEqual(sel_in, 0.3, delta=0.02)

    def test_join_cardinality(self):
        est = CardinalityEstimator(make_catalog())
        rows = est.join_rows(10_000, 50_000, col("id", "users"),
                             col("user_id", "orders"))
        self.assertAlmostEqual(rows, 50_000, delta=1)   # FK join keeps orders


class TestCostModel(unittest.TestCase):
    def setUp(self):
        self.cost = CostModel()

    def test_seq_scan_scales_with_pages(self):
        small = self.cost.seq_scan(10, 1000)
        big = self.cost.seq_scan(1000, 100_000)
        self.assertGreater(big.total, small.total)

    def test_index_beats_seq_for_point_lookup(self):
        seq = self.cost.seq_scan(200, 10_000)
        index = self.cost.index_scan(10_000, 200, matched_rows=1)
        self.assertLess(index.total, seq.total)

    def test_index_loses_for_half_table(self):
        seq = self.cost.seq_scan(200, 10_000)
        index = self.cost.index_scan(10_000, 200, matched_rows=5_000)
        self.assertGreater(index.total, seq.total)

    def test_bitmap_between_index_and_seq_at_medium_selectivity(self):
        bitmap = self.cost.bitmap_scan(10_000, 200, matched_rows=1_000)
        index = self.cost.index_scan(10_000, 200, matched_rows=1_000)
        self.assertLess(bitmap.total, index.total)

    def test_index_only_cheaper_than_heap_fetch(self):
        heap = self.cost.index_scan(10_000, 200, 100, index_only=False)
        only = self.cost.index_scan(10_000, 200, 100, index_only=True)
        self.assertLess(only.total, heap.total)

    def test_best_join_picks_hash_for_large_equi(self):
        from optimizer import Cost
        left = Cost(total=100, rows=10_000)
        right = Cost(total=100, rows=10_000)
        algo, _, _ = self.cost.best_join(left, right, 10_000)
        self.assertEqual(algo, "hash")

    def test_best_join_nested_loop_for_tiny_outer(self):
        from optimizer import Cost
        left = Cost(total=1, rows=1)
        right = Cost(total=10, rows=100)
        algo, _, _ = self.cost.best_join(left, right, 10,
                                         has_equi_condition=False)
        self.assertEqual(algo, "nested_loop")

    def test_sort_and_limit_costs(self):
        self.assertGreater(self.cost.sort(100_000).total,
                           self.cost.sort(100).total)
        full = self.cost.limit(1000, 10_000, 10_000).total
        partial = self.cost.limit(1000, 10_000, 10).total
        self.assertLess(partial, full)


class TestSimplify(unittest.TestCase):
    def test_constant_folding(self):
        expr = simplify_expr(Compare(Literal(2), "<", Literal(3)))
        self.assertEqual(expr, Literal(True))
        expr = simplify_expr(And([Literal(True), eq("x", 1)]))
        self.assertEqual(str(expr), "(x = 1)")
        expr = simplify_expr(Or([Literal(False), Literal(False)]))
        self.assertEqual(expr, Literal(False))

    def test_not_flips_comparison_and_dedupes(self):
        expr = simplify_expr(Not(Compare(col("x"), "<", Literal(5))))
        self.assertEqual(str(expr), "(x >= 5)")
        expr = simplify_expr(And([eq("x", 1), eq("x", 1)]))
        self.assertEqual(str(expr), "(x = 1)")


class TestOptimizerRules(unittest.TestCase):
    def setUp(self):
        self.catalog = make_catalog()
        self.opt = Optimizer(self.catalog)

    def test_predicate_pushdown_to_scan(self):
        plan = Filter(children=[SeqScan("users")], predicate=eq("id", 7))
        out = self.opt.optimize(plan)
        self.assertIsInstance(out, IndexScan)          # pushed + index chosen
        self.assertEqual(str(out.index_cond), "(id = 7)")

    def test_predicate_pushdown_into_join_sides(self):
        join = Join(children=[SeqScan("users"), SeqScan("orders")],
                    condition=Compare(col("id", "users"), "=",
                                      col("user_id", "orders")))
        plan = Filter(children=[join],
                      predicate=And([eq("city", "city1", "users"),
                                     Compare(col("amount", "orders"), ">",
                                             Literal(900))]))
        out = self.opt.optimize(plan)
        self.assertIsInstance(out, Join)
        scans = {n.table: n for n in out.walk()
                 if isinstance(n, (SeqScan, IndexScan, BitmapScan))}
        self.assertIn("city", str(scans["users"].index_cond
                                    or scans["users"].predicate))
        self.assertIn("amount", str(scans["orders"].predicate))

    def test_no_pushdown_to_nullable_side_of_left_join(self):
        join = Join(children=[SeqScan("users"), SeqScan("orders")],
                    join_type="left",
                    condition=Compare(col("id", "users"), "=",
                                      col("user_id", "orders")))
        plan = Filter(children=[join],
                      predicate=Compare(col("amount", "orders"), ">",
                                        Literal(10)))
        out = self.opt.predicate_pushdown(plan.clone())
        self.assertIsInstance(out, Filter)             # stays above the join

    def test_predicate_not_pushed_below_limit(self):
        plan = Filter(children=[Limit(children=[SeqScan("users")], count=5)],
                      predicate=eq("city", "city1"))
        out = self.opt.predicate_pushdown(plan.clone())
        self.assertIsInstance(out, Filter)
        self.assertIsInstance(out.children[0], Limit)

    def test_projection_pushdown_to_scan(self):
        plan = Project(children=[SeqScan("users")], columns=["id", "name"])
        out = self.opt.optimize(plan)
        self.assertIsInstance(out, SeqScan)
        self.assertEqual(out.columns, ["id", "name"])

    def test_projection_pushdown_into_join(self):
        join = Join(children=[SeqScan("users"), SeqScan("orders")],
                    condition=Compare(col("id", "users"), "=",
                                      col("user_id", "orders")))
        plan = Project(children=[join], columns=["name", "amount"])
        out = self.opt.optimize(plan)
        self.assertIsInstance(out, Project)
        scans = {n.table: n for n in out.walk() if isinstance(n, SeqScan)}
        self.assertEqual(set(scans["users"].columns), {"id", "name"})
        self.assertEqual(set(scans["orders"].columns), {"amount", "user_id"})

    def test_access_path_seq_for_unselective_range(self):
        plan = Filter(children=[SeqScan("users")],
                      predicate=Compare(col("age"), "<", Literal(95)))
        out = self.opt.optimize(plan)
        self.assertIsInstance(out, SeqScan)

    def test_access_path_bitmap_for_medium_selectivity(self):
        plan = Filter(children=[SeqScan("users")],
                      predicate=eq("city", "city3"))
        out = self.opt.optimize(plan)
        self.assertIsInstance(out, BitmapScan)
        self.assertEqual(out.index_name, "users_city_idx")

    def test_access_path_composite_prefix(self):
        plan = Filter(children=[SeqScan("users")],
                      predicate=And([eq("city", "city1"),
                                     eq("age", 42)]))
        out = self.opt.optimize(plan)
        self.assertIsInstance(out, (IndexScan, BitmapScan))
        self.assertIn("city", str(out.index_cond))
        self.assertIn("age", str(out.index_cond))

    def test_hash_index_not_used_for_range(self):
        plan = Filter(children=[SeqScan("orders")],
                      predicate=Compare(col("user_id"), ">", Literal(10)))
        out = self.opt.optimize(plan)
        self.assertIsInstance(out, SeqScan)

    def test_hash_index_used_for_equality(self):
        plan = Filter(children=[SeqScan("orders")],
                      predicate=eq("user_id", 123))
        out = self.opt.optimize(plan)
        self.assertIsInstance(out, IndexScan)
        self.assertEqual(out.index_type, "hash")

    def test_sort_elimination_via_index(self):
        plan = Sort(children=[SeqScan("users")], keys=["id"])
        out = self.opt.optimize(plan)
        self.assertIsInstance(out, IndexScan)
        self.assertEqual(out.index_name, "users_pkey")

    def test_estimates_annotated(self):
        plan = Filter(children=[SeqScan("users")], predicate=eq("id", 1))
        out = self.opt.optimize(plan)
        self.assertAlmostEqual(out.est_rows, 1, delta=0.01)
        self.assertGreater(out.est_cost, 0)


class TestJoinReordering(unittest.TestCase):
    def setUp(self):
        self.catalog = make_catalog()
        self.opt = Optimizer(self.catalog)

    def _chain(self):
        # Deliberately bad order: big tables first.
        j1 = Join(children=[SeqScan("items"), SeqScan("orders")],
                  condition=Compare(col("order_id", "items"), "=",
                                    col("oid", "orders")))
        j2 = Join(children=[j1, SeqScan("users")],
                  condition=Compare(col("user_id", "orders"), "=",
                                    col("id", "users")))
        j3 = Join(children=[j2, SeqScan("products")],
                  condition=Compare(col("sku", "items"), "=",
                                    col("sku", "products")))
        return j3

    def test_dp_reorders_and_keeps_all_tables(self):
        out = self.opt.optimize(self._chain())
        tables = {n.table for n in out.walk() if isinstance(n, SeqScan)}
        self.assertEqual(tables, {"users", "orders", "items", "products"})
        joins = [n for n in out.walk() if isinstance(n, Join)]
        self.assertEqual(len(joins), 3)
        # Every join condition survived somewhere in the tree.
        conds = " ".join(str(j.condition) for j in joins)
        for fragment in ("order_id", "user_id", "sku"):
            self.assertIn(fragment, conds)

    def test_dp_cost_not_worse_than_naive_order(self):
        naive = self._chain()
        self.opt.estimate(naive)
        optimized = self.opt.optimize(self._chain())
        self.assertLessEqual(optimized.est_cost, naive.est_cost)

    def test_dp_execution_matches_naive(self):
        tables = {
            "users": [{"id": 1, "name": "a"}, {"id": 2, "name": "b"}],
            "orders": [{"oid": 10, "user_id": 1, "amount": 5},
                       {"oid": 11, "user_id": 2, "amount": 7}],
            "items": [{"item_id": 100, "order_id": 10, "sku": 1},
                      {"item_id": 101, "order_id": 11, "sku": 2},
                      {"item_id": 102, "order_id": 99, "sku": 1}],
            "products": [{"sku": 1, "price": 3}, {"sku": 2, "price": 4}],
        }
        naive_rows = execute(self._chain(), tables)
        opt_rows = execute(self.opt.optimize(self._chain()), tables)
        key = lambda r: (r["item_id"], r["oid"], r["id"])  # noqa: E731
        self.assertEqual(sorted(map(key, opt_rows)),
                         sorted(map(key, naive_rows)))
        self.assertEqual(len(opt_rows), 2)


class TestExplain(unittest.TestCase):
    def setUp(self):
        self.opt = Optimizer(make_catalog())
        join = Join(children=[SeqScan("users"), SeqScan("orders")],
                    condition=Compare(col("id", "users"), "=",
                                      col("user_id", "orders")))
        self.plan = self.opt.optimize(
            Project(children=[Filter(
                children=[join], predicate=eq("city", "city1", "users"))],
                columns=["name", "amount"]))

    def test_explain_text_shape(self):
        text = explain(self.plan, planning_time_ms=0.123)
        self.assertIn("cost=", text)
        self.assertIn("rows=", text)
        self.assertIn("width=", text)
        self.assertIn("Planning Time: 0.123 ms", text)
        self.assertTrue(any("Join" in line for line in text.splitlines()))
        self.assertTrue(any(line.strip().startswith("->")
                            for line in text.splitlines()))

    def test_explain_shows_index_cond_and_filter(self):
        plan = self.opt.optimize(Filter(
            children=[SeqScan("users")],
            predicate=And([eq("id", 5),
                           Compare(col("age"), ">", Literal(20))])))
        text = explain(plan)
        self.assertIn("Index Scan using users_pkey on users", text)
        self.assertIn("Index Cond: (id = 5)", text)
        self.assertIn("Filter: (age > 20)", text)

    def test_explain_dict_and_json(self):
        as_dict = explain_dict(self.plan)
        self.assertIn("Node Type", as_dict)
        self.assertIn("Plans", as_dict)
        parsed = __import__("json").loads(explain_json(self.plan))
        self.assertIn("Plan", parsed[0])

    def test_explain_analyze_actual_rows(self):
        tables = {
            "users": [{"id": i, "city": "city1" if i % 2 else "city2",
                       "name": f"u{i}", "age": 30} for i in range(10)],
            "orders": [{"oid": i, "user_id": i, "amount": i * 10}
                       for i in range(10)],
        }
        text, rows = explain_analyze(self.plan, tables)
        self.assertEqual(len(rows), 5)                # half the users
        self.assertIn("actual time=", text)
        self.assertIn("Execution Time:", text)
        self.assertEqual(self.plan.actual_rows, 5)

    def test_executor_filter_project_limit_sort(self):
        tables = {"users": [{"id": i, "age": 100 - i} for i in range(20)]}
        plan = Limit(children=[Project(children=[Sort(
            children=[Filter(children=[SeqScan("users")],
                             predicate=Compare(col("age"), ">", Literal(90)))],
            keys=["age"])], columns=["id", "age"])], count=3)
        rows = execute(plan, tables)
        self.assertEqual([r["age"] for r in rows], [91, 92, 93])

    def test_executor_aggregate_and_having(self):
        tables = {"users": [{"city": "a"}, {"city": "a"}, {"city": "b"}]}
        plan = Aggregate(children=[SeqScan("users")], group_by=["city"],
                         aggregates=["count(*)"])
        rows = {r["city"]: r["count(*)"] for r in execute(plan, tables)}
        self.assertEqual(rows, {"a": 2, "b": 1})

    def test_executor_left_join_keeps_unmatched(self):
        tables = {"users": [{"id": 1}, {"id": 2}],
                  "orders": [{"oid": 9, "user_id": 1}]}
        plan = Join(children=[SeqScan("users"), SeqScan("orders")],
                    join_type="left",
                    condition=Compare(col("id", "users"), "=",
                                      col("user_id", "orders")),
                    algorithm="nested_loop")
        rows = execute(plan, tables)
        self.assertEqual(len(rows), 2)


if __name__ == "__main__":
    unittest.main()
