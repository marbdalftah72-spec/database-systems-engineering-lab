"""Write-ahead log records, recovery hooks, and crash recovery.

Durability contract (write-ahead logging): every record describing a
change is appended to the log -- and handed to the registered
:class:`RecoveryHooks` -- *before* the change is installed in the version
store and before commit is acknowledged.  A crash can therefore always be
recovered by replaying the log:

* **Redo** every transaction that has a COMMIT record (its writes are
  re-applied, in LSN order), and
* **Undo** / ignore every transaction with BEGIN/WRITE records but no
  COMMIT (its writes never became visible, so there is nothing to undo
  in the store -- they are simply reported as rolled back).

Hooks are the integration point for a real storage engine: a hook can
fsync each record to disk, ship it to a replica, feed a change-data-
capture stream, etc.  The default :class:`InMemoryWAL` just keeps the
records in a list, which is enough to demonstrate and test recovery.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable, Protocol, runtime_checkable

from .mvcc import DELETED, VersionStore


class RecordType(Enum):
    BEGIN = "BEGIN"
    WRITE = "WRITE"  # before/after image of one key
    COMMIT = "COMMIT"
    ABORT = "ABORT"
    CHECKPOINT = "CHECKPOINT"


@dataclass(frozen=True)
class LogRecord:
    lsn: int  # log sequence number, monotonically increasing from 1
    txn_id: int  # 0 for CHECKPOINT
    type: RecordType
    key: str | None = None
    before: Any = None  # value before the write (None = absent)
    after: Any = None  # value after the write (DELETED = delete)

    def __repr__(self) -> str:
        if self.type is RecordType.WRITE:
            return (
                f"<{self.lsn} T{self.txn_id} WRITE {self.key!r} "
                f"{self.before!r} -> {self.after!r}>"
            )
        return f"<{self.lsn} T{self.txn_id} {self.type.value}>"


@runtime_checkable
class RecoveryHooks(Protocol):
    """Callback surface a storage/replication layer plugs into.

    ``on_record`` is called for *every* log record, synchronously, before
    the corresponding state change becomes visible.  Raising from a hook
    aborts the operation in progress (e.g. an fsync failure must prevent
    the commit from being acknowledged).
    """

    def on_record(self, record: LogRecord) -> None: ...


class InMemoryWAL:
    """Append-only in-memory write-ahead log (also a RecoveryHooks sink)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._records: list[LogRecord] = []
        self._next_lsn = 1

    def append(
        self,
        txn_id: int,
        type: RecordType,
        key: str | None = None,
        before: Any = None,
        after: Any = None,
    ) -> LogRecord:
        with self._lock:
            record = LogRecord(self._next_lsn, txn_id, type, key, before, after)
            self._next_lsn += 1
            self._records.append(record)
            return record

    def on_record(self, record: LogRecord) -> None:
        """Accept an externally-built record (hook compatibility)."""
        with self._lock:
            self._records.append(record)
            self._next_lsn = max(self._next_lsn, record.lsn + 1)

    def records(self) -> list[LogRecord]:
        with self._lock:
            return list(self._records)

    def records_for(self, txn_id: int) -> list[LogRecord]:
        return [r for r in self.records() if r.txn_id == txn_id]

    def __len__(self) -> int:
        with self._lock:
            return len(self._records)

    def truncate_before_checkpoint(self) -> int:
        """Drop records up to and including the last CHECKPOINT.

        Safe once a checkpoint guarantees all earlier committed state is
        durable elsewhere.  Returns the number of records dropped.
        """
        with self._lock:
            cut = -1
            for i, record in enumerate(self._records):
                if record.type is RecordType.CHECKPOINT:
                    cut = i
            if cut < 0:
                return 0
            dropped = cut + 1
            del self._records[:dropped]
            return dropped


@dataclass
class RecoveryReport:
    redone: list[int] = field(default_factory=list)  # committed txn ids
    rolled_back: list[int] = field(default_factory=list)  # uncommitted ids
    writes_replayed: int = 0
    last_lsn: int = 0


def recover(
    records: Iterable[LogRecord], store: VersionStore | None = None
) -> tuple[VersionStore, RecoveryReport]:
    """Replay a WAL into a (fresh) version store after a crash.

    Committed transactions are redone in commit-record order; writes of
    transactions without a COMMIT record are discarded (undo by omission,
    valid because uncommitted writes were never installed).  ABORTed
    transactions are likewise discarded but not reported as rolled back
    (they already rolled back cleanly before the crash).
    """
    store = store if store is not None else VersionStore()
    report = RecoveryReport()
    pending: dict[int, dict[str, Any]] = {}
    begun: set[int] = set()
    finished: set[int] = set()
    for record in records:
        report.last_lsn = max(report.last_lsn, record.lsn)
        if record.type is RecordType.BEGIN:
            begun.add(record.txn_id)
            pending.setdefault(record.txn_id, {})
        elif record.type is RecordType.WRITE and record.key is not None:
            pending.setdefault(record.txn_id, {})[record.key] = record.after
        elif record.type is RecordType.COMMIT:
            writes = pending.pop(record.txn_id, {})
            if writes:
                store.commit_write_set(record.txn_id, writes)
                report.writes_replayed += len(writes)
            report.redone.append(record.txn_id)
            finished.add(record.txn_id)
        elif record.type is RecordType.ABORT:
            pending.pop(record.txn_id, None)
            finished.add(record.txn_id)
        # CHECKPOINT: informational for replay.
    report.rolled_back = sorted(
        txn for txn in begun if txn not in finished
    )
    return store, report


def simulate_crash_and_recover(wal: InMemoryWAL) -> tuple[VersionStore, RecoveryReport]:
    """Convenience: discard all volatile state, recover from the WAL only."""
    return recover(wal.records())
