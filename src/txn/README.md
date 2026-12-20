# txn — transactions lab

Pure-stdlib, in-memory model of the classic transaction algorithms.
Honest scope: a teaching/research implementation, not a production DBMS
(no disk persistence of its own, no SQL, single process).

| module | contents |
|---|---|
| `locking.py` | S/X lock manager, strict/non-strict 2PL, FIFO fairness, upgrade, wait-for-graph deadlock detection, youngest/oldest victim |
| `mvcc.py` | version chains, snapshot visibility, tombstones, changed-key tracking, GC |
| `manager.py` | ACID `TransactionManager`: private write buffers, savepoints, constraints, 4 isolation levels, serializable read-set/phantom validation |
| `isolation.py` | deterministic anomaly demos + `anomaly_matrix()` (dirty/non-repeatable/phantom/lost-update/write-skew/read-skew) |
| `wal.py` | write-ahead log, `RecoveryHooks` integration point, redo/undo `recover()`, checkpoints |
| `errors.py` | `DeadlockError`, `WriteConflictError`, `SerializationError`, ... |

Semantics in one paragraph: reads come from MVCC snapshots and never
block; writes take exclusive strict-2PL locks held to commit/abort
(deadlock victim auto-aborts); REPEATABLE READ is snapshot isolation with
first-committer-wins; SERIALIZABLE adds commit-time read-set and
scanned-prefix validation; commit appends WRITE/COMMIT records through
the WAL hooks *before* installing the write set (write-ahead), so
`wal.recover` rebuilds committed state and rolls back in-flight txns.

Run tests: `python3 -m unittest tests.test_txn` from `05_database_os/`
(56 tests, threaded cases synchronised with events/barriers).
