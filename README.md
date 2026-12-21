# Database Systems Engineering Lab

![Python](https://img.shields.io/badge/Python-3.x-blue) ![License: MIT](https://img.shields.io/badge/License-MIT-green) ![Tests](https://img.shields.io/badge/tests-460%20passing-brightgreen) ![Dependencies](https://img.shields.io/badge/dependencies-zero-brightgreen)

A from-scratch database engine and operating-systems lab in **pure Python
stdlib + vanilla HTML/CSS/JS — zero dependencies**: B+tree storage with a
buffer pool and WAL, a SQL tokenizer/parser/planner/executor, transactions
with locking and MVCC, a cost-based query optimizer, a replication
simulator with chaos testing, and OS simulations (CPU scheduling, paging,
virtual memory, file system, deadlock, synchronization) — plus an Arabic
RTL / English admin dashboard, a CLI REPL, and a benchmark harness.

Built by **Ammar Studio** — AI engineering student, Egypt.
[LinkedIn](https://www.linkedin.com/in/ammar-abdelfttah-4279b0325/) ·
[GitHub](https://github.com/marbdalftah72-spec)

> **Honest scope:** this is an educational / research lab for understanding
> how databases and operating systems work internally. It is **not a production replacement** for PostgreSQL/MySQL/SQLite, makes no durability,
> concurrency, or performance guarantees, and should not store real data.
> Benchmark numbers compare algorithms inside the lab, not production
> performance.

مختبر تعليمي/بحثي لفهم داخليات قواعد البيانات وهندسة الأنظمة: محرك قاعدة
بيانات مصغّر من الصفر (تخزين B+tree، جزء من SQL، معاملات وقفل وMVCC،
مُحسِّن استعلامات، محاكاة نسخ متماثل) مع محاكاة لنظام تشغيل (جدولة معالج،
ترحيل صفحات، نظام ملفات، جمود)، ولوحة تحكم عربية (RTL) / إنجليزية، وواجهة
سطر أوامر، وأداة قياس أداء. بدون أي مكتبات خارجية.
**هذا مختبر للتعلم وليس بديلًا إنتاجيًا** عن أنظمة قواعد البيانات الحقيقية.

## Quick start / البدء السريع

```bash
python3 examples/demo.py                  # B+tree + scheduling tour
python3 run_all_tests.py                  # full suite: 460 tests
python3 cli.py                            # interactive REPL (.help inside)
python3 cli.py query "SELECT * FROM users;"
python3 cli.py tables
python3 cli.py serve                      # dashboard: http://127.0.0.1:8000/
python3 bench/bench.py --rows 20000 --queries 5000
```

No install step: Python 3 only, nothing to `pip install`.

## What's inside / المحتويات

| Module | Contents |
|---|---|
| `src/storage/` | Slotted pages, heap file, **B+tree** (insert/delete/range scan/validate/save-load), buffer pool with eviction, write-ahead log |
| `src/sql/` | Tokenizer, recursive-descent parser + AST, planner, executor for a documented SQL subset |
| `src/txn/` | Transaction manager, lock manager, isolation levels, **MVCC**, WAL-based recovery |
| `src/optimizer/` | Table statistics, cost model, index selection, plan generation, `EXPLAIN` output |
| `src/replication/` | Cluster model, async/quorum/sync commit, failover, network partitions, chaos scenarios, metrics |
| `src/oslab/` | CPU scheduling (FCFS/SJF/Round-Robin/…), page replacement (FIFO/LRU/OPT), virtual memory |
| `src/oslab2/` | File system simulation, deadlock detection, synchronization primitives |
| `cli.py` | REPL + `query` / `tables` / `bench` / `serve` subcommands; auto-discovers an integrated engine, falls back to a built-in demo engine |
| `web/` | Static dashboard, Arabic RTL by default with English toggle: tables, query console, B+tree visualizer (SVG), scheduler Gantt, paging chart |
| `bench/` | Insert / point-query / range-query benchmark with p50/p95/p99 latency, text or JSON output |
| `examples/` | Runnable tour (`demo.py`) with verified output |

Each engine module ships its own README (`src/storage/README.md`,
`src/txn/README.md`, `src/optimizer/README.md`, `src/replication/README.md`).

## Example / مثال

```python
import sys; sys.path.insert(0, "src")
from storage import BPlusTree

tree = BPlusTree(order=4)
for key in (10, 20, 5, 6, 12, 30, 7, 17):
    tree.insert(key, f"row-{key}")
tree.search(12)                 # 'row-12'
list(tree.range_scan(6, 17))    # [(6,'row-6'), (7,'row-7'), (10,'row-10'), ...]
tree.validate()                 # True — structural invariants hold
```

Full verified output: [`examples/README.md`](examples/README.md).

## CLI / واجهة سطر الأوامر

```
python3 cli.py [--version] {repl,bench,query,tables,serve}
```

REPL meta-commands: `.help` · `.tables` · `.schema <table>` ·
`.bench [rows]` · `.clear` · `.exit`.
SQL subset: `CREATE TABLE`, `INSERT INTO … VALUES`,
`SELECT … FROM … [WHERE col <op> value]`, `DELETE FROM … [WHERE …]`,
`DROP TABLE`, `SHOW TABLES`.

## Dashboard / لوحة التحكم

Open `web/index.html` directly or run `python3 cli.py serve`. Arabic RTL by
default; the **English** button flips to LTR and re-labels every panel.
Panels: tables/row browser, query console (uses `POST /api/query` +
`GET /api/tables` when a backend answers, otherwise a local mock engine over
demo tables), B+tree split visualizer, scheduler Gantt chart with
waiting/turnaround metrics, and a FIFO/LRU/OPT page-fault comparison.
No backend is required — every panel works standalone.

## Tests / الاختبارات

```bash
python3 run_all_tests.py        # 460 tests, all passing
python3 -m unittest discover -s tests -v
```

| Suite | Tests |
|---|---:|
| `test_os_sched_mem.py` | 77 |
| `test_sql.py` | 67 |
| `test_os_fs.py` | 65 |
| `test_storage.py` | 62 |
| `test_optimizer.py` | 59 |
| `test_txn.py` | 56 |
| `test_replication.py` | 48 |
| `test_cli_web.py` | 26 |
| **Total** | **460** |

## Benchmarks / قياسات الأداء

Measured (seed 42, B+tree, 20,000 rows / 5,000 point queries):
inserts **7,266 ops/s**, point queries **734,604 ops/s** (5,000/5,000 hits),
range queries **77,864 ops/s**. At 100,000 rows: inserts 8,251 ops/s,
point queries 107,197 ops/s, range queries 54,376 ops/s.
Replication simulator: async/quorum/sync commit latency mean 0/4/8 ticks;
quorum failover 29 ticks with 0 committed transactions lost.
Method, full tables and reproduction commands: [`BENCHMARKS.md`](BENCHMARKS.md).

## Layout / بنية المشروع

```
├── cli.py              # REPL + query/tables/bench/serve
├── run_all_tests.py    # one-command full test suite
├── BENCHMARKS.md       # measured numbers + how to reproduce
├── bench/bench.py      # benchmark harness (text/JSON)
├── examples/           # runnable demo + verified output
├── web/                # dashboard (index.html, style.css, app.js)
├── src/
│   ├── storage/  sql/  txn/  optimizer/  replication/
│   └── oslab/    oslab2/
└── tests/              # 8 suites, 460 tests
```

## Engine integration / دمج المحرك

`cli.py` and `bench/bench.py` auto-discover an integrated engine module
(`engine` / `database` / `db` exposing `Database`/`Engine` with
`execute(sql) -> {columns, rows, message}`, or `BPlusTree` with
`insert`/`search`) and fall back to the built-in demo engine when none is
present, so the CLI, dashboard and benchmark always run standalone.

## TODO / roadmap

- [ ] Serve `/api/tables` + `/api/query` from the integrated engine process
- [ ] Screenshots of the dashboard in this README
- [ ] Larger benchmark sweep (buffer-pool hit rate vs. working-set size)

## License

MIT — see [`LICENSE`](LICENSE).


---

## 🖼️ Project Snapshot

<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0f0c29,50:302b63,100:24243e&height=160&section=header&text=Database%20Systems%20Lab&fontSize=36&fontColor=ffffff&animation=fadeIn" alt="Database Systems Engineering Lab cover" width="100%" />

<a href="https://github.com/marbdalftah72-spec/database-systems-engineering-lab"><img src="https://github-readme-stats.vercel.app/api/pin/?username=marbdalftah72-spec&repo=database-systems-engineering-lab&theme=tokyonight&hide_border=true" alt="Database Systems Engineering Lab card" /></a>

**[🌐 Portfolio](https://marbdalftah72-spec.github.io/portfolio/)**

</div>
