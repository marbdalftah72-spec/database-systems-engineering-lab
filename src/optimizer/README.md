# optimizer — indexes, statistics, cost model, rewrites, EXPLAIN

Systems-engineering lab module (pure Python stdlib). It models the real
algorithms, but it is **not** a production DBMS: no persistence, no
concurrency control, no buffer pool, statistics are collected from
in-memory rows, and `EXPLAIN ANALYZE` runs a simple materialising
executor over row dicts. Costs are in arbitrary PostgreSQL-flavoured
units (`seq_page_cost=1`, `random_page_cost=4`, `cpu_tuple_cost=0.01`).

## Layout

| File | Contents |
|---|---|
| `indexes.py` | Standalone `BTreeIndex` (B+-tree: splits, linked leaves, range scans), `HashIndex` (chaining, growth, equality only), `BitmapIndex` + `Bitmap` (big-int bitsets, AND/OR/NOT across indexes), `CompositeIndex` (leftmost-prefix rule, prefix + range on next column). Unique constraints + duplicate keys supported. |
| `statistics.py` | `ColumnStats`/`TableStats` (ndistinct, null fraction, MCVs, min/max), equi-width + equi-depth `Histogram`, `HyperLogLog` distinct counter, `CardinalityEstimator` (eq/range/IN/AND/OR/NOT selectivity, equijoin cardinality). |
| `cost.py` | `CostModel`: seq / index / bitmap scan costing (pages-fetched + correlation + bitmap setup), nested-loop / hash / merge join, sort (incl. spill), aggregate, limit. |
| `plan.py` | Expression trees (`Compare`, `And`/`Or`/`Not`, `InList`, `IsNull`, SQL three-valued logic) and plan nodes (`SeqScan`, `IndexScan`, `BitmapScan`, `Filter`, `Project`, `Join`, `Sort`, `Aggregate`, `Limit`). |
| `optimizer.py` | `Optimizer.optimize`: constant folding → predicate pushdown (never below `Limit`, never into the nullable side of an outer join) → projection pushdown → join reordering (Selinger DP over subsets ≤10 relations, greedy above) → access-path selection (seq vs index vs bitmap by cost, hash = equality only, composite prefix) → sort elimination via ordered index → bottom-up row/cost estimation. |
| `explain.py` | `explain` (PostgreSQL-style text), `explain_dict`/`explain_json`, `explain_analyze` + `execute` (actual rows/timings from really running the plan; qualified `table.column` keys internally so same-named columns survive joins). |

## Example (verified output)

Filter `users.city='city1'` pushed into a bitmap scan, projection pushed
into both scans, hash built on the filtered side:

```
Project  (cost=249.64..2474.64 rows=5000 width=32)
  Output: name, amount
  ->  Hash Join  (cost=249.64..2424.64 rows=5000 width=21)
        Hash Cond: (users.id = orders.user_id)
    ->  Seq Scan on orders  (cost=0.00..1500.00 rows=50000 width=10)
          Output: amount, user_id
    ->  Bitmap Heap Scan on users  (cost=112.32..239.64 rows=1000 width=11)
          Recheck Cond: (users.city = 'city1')
            ->  Bitmap Index Scan on users_city_idx
                  Index Cond: (users.city = 'city1')
          Output: id, name
Planning Time: 0.420 ms
```

## Tests

`tests/test_optimizer.py` — 59 tests, stdlib `unittest`:

```
python3 -m unittest tests.test_optimizer
```
