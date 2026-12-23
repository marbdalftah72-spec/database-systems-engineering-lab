# Architecture — Database Systems Engineering Lab

![Database Systems Engineering Lab logo](../assets/logo.svg)

How the pieces in this repository fit together, and how to verify each
claim yourself. Everything below describes code already in the repo; the
[README](../README.md) remains the entry point and
[`BENCHMARKS.md`](../BENCHMARKS.md) holds the measured numbers.

> **Scope, stated plainly:** an educational / research lab for understanding
> database and operating-system internals. It is not a production replacement
> for PostgreSQL, MySQL, or SQLite, and it should not store real data.

## Data flow

```mermaid
flowchart TD
    CLI["cli.py — REPL / query / tables / bench / serve"]
    WEB["web/ — Arabic RTL + English dashboard"]
    SQL["src/sql — tokenizer, parser, planner, executor"]
    OPT["src/optimizer — statistics, cost model, EXPLAIN"]
    TXN["src/txn — locking, isolation levels, MVCC, recovery"]
    STO["src/storage — slotted pages, B+tree, buffer pool, WAL"]
    REP["src/replication — async / quorum / sync, failover, chaos"]
    OS["src/oslab + src/oslab2 — scheduling, paging, file system, deadlock"]
    CLI --> SQL
    WEB --> CLI
    SQL --> OPT
    OPT --> TXN
    TXN --> STO
    STO --> REP
    CLI --> OS
```

A query enters through the CLI or the dashboard, is tokenized and parsed
into an AST, planned with help from the cost-based optimizer, executed
inside a transaction (locking + MVCC), and served from B+tree storage
fronted by a buffer pool and a write-ahead log. The replication simulator
and the OS simulations are independent labs driven from the same CLI and
dashboard, so each concept can be exercised in isolation.

## Module map

| Layer | Path | What to read first |
|---|---|---|
| Storage | `src/storage/` | B+tree insert / delete / range scan / validate, buffer-pool eviction, WAL |
| SQL | `src/sql/` | Recursive-descent parser and the documented SQL subset |
| Transactions | `src/txn/` | Lock manager, isolation levels, MVCC, WAL-based recovery |
| Optimizer | `src/optimizer/` | Table statistics, cost model, index selection, `EXPLAIN` |
| Replication | `src/replication/` | Commit modes, failover, partitions, chaos scenarios |
| OS lab | `src/oslab/`, `src/oslab2/` | CPU scheduling, page replacement, virtual memory, file system, deadlock |
| Interfaces | `cli.py`, `web/`, `bench/` | REPL and subcommands, RTL dashboard, benchmark harness |

Several engine modules carry their own README (`src/storage/README.md`,
`src/txn/README.md`, `src/optimizer/README.md`,
`src/replication/README.md`) for the layer-specific detail.

## Verify it yourself

No install step — Python 3 standard library only.

```bash
python3 examples/demo.py        # B+tree + scheduling tour
python3 run_all_tests.py        # full suite: 460 tests
python3 cli.py query "SELECT * FROM users;"
python3 cli.py serve            # dashboard at http://127.0.0.1:8000/
python3 bench/bench.py --rows 20000 --queries 5000
```

Test suites: OS scheduling/memory (77), SQL (67), OS file system (65),
storage (62), optimizer (59), transactions (56), replication (48),
CLI/web (26) — 460 in total, as listed in the README.

## Design choices worth noting

- **Zero dependencies.** Pure Python stdlib plus vanilla HTML/CSS/JS, so
  every mechanism is visible in the source instead of hidden in a library.
- **Honest benchmarks.** Numbers in `BENCHMARKS.md` compare algorithms
  inside the lab (seed, row counts, and reproduction commands included);
  they are not production performance claims.
- **Standalone interfaces.** `cli.py` and `bench/bench.py` auto-discover an
  integrated engine module and fall back to a built-in demo engine, so the
  CLI, dashboard, and benchmark always run on their own.
- **Arabic RTL first.** The dashboard defaults to Arabic RTL with an
  English toggle that flips direction and re-labels every panel.
