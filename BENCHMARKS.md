# Benchmarks / قياسات الأداء

Reproduce / إعادة الإنتاج:

```bash
python3 bench/bench.py --rows 20000 --queries 5000            # text table
python3 bench/bench.py --rows 100000 --queries 20000 --json --output bench.json
python3 cli.py bench --rows 5000 --queries 2000
```

The harness inserts shuffled keys (seed 42), then runs seeded point
queries and range queries, reporting count, ops/sec and mean/p50/p95/p99
latency. Numbers compare algorithms **inside this lab** on one machine;
they are not production performance claims.

## Measured results (seed 42)

B+tree, 20,000 rows / 5,000 point queries:

| Phase | Count | ops/s | mean ms | p50 ms | p95 ms | p99 ms |
|---|---:|---:|---:|---:|---:|---:|
| inserts | 20,000 | 7,266 | 0.1376 | 0.0099 | 0.0201 | 0.0716 |
| point queries | 5,000 | 734,604 | 0.0014 | 0.0013 | 0.0017 | 0.0022 |
| range queries | 500 | 77,864 | 0.0128 | 0.0116 | 0.0154 | 0.0368 |

Point hits 5,000/5,000; range rows scanned 25,000.

B+tree, 100,000 rows (integration run): inserts 8,251 ops/s;
point queries 107,197 ops/s (20,000/20,000 hits);
range queries 54,376 ops/s.

Replication simulator (ticks, seed 42): async/quorum/sync commit
latency mean 0/4/8 ticks; quorum failover 29 ticks, 0 committed
transactions lost.
