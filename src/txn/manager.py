"""ACID transaction manager: MVCC snapshots + strict 2PL write locks.

How the pieces fit
------------------
* **Atomicity** -- writes accumulate in a private per-transaction buffer
  and are installed into the version store in one indivisible step at
  commit; abort simply discards the buffer.  Savepoints snapshot the
  buffer for partial rollback.
* **Consistency** -- registered constraints are checked against the
  prospective post-commit state; a violation aborts the transaction.
* **Isolation** -- four levels (see :class:`IsolationLevel`).  Reads are
  served from MVCC snapshots (never blocked); writes take exclusive
  strict-2PL locks held to commit/abort, so concurrent writers to the
  same key serialise and deadlock between them is detected by the lock
  manager's wait-for graph (victim aborted automatically).
* **Durability** -- write-ahead logging: WRITE and COMMIT records are
  appended to the WAL and pushed through the recovery hooks *before* the
  write set is installed or commit returns.  ``wal.recover`` can rebuild
  the store from those records after a crash.

Isolation semantics implemented here
-----------------------------------
READ_UNCOMMITTED  reads see other transactions' uncommitted buffers
                  (dirty reads); last committer wins.
READ_COMMITTED    every statement reads a fresh snapshot of committed
                  data; last committer wins (lost updates possible).
REPEATABLE_READ   one snapshot for the whole transaction (snapshot
                  isolation); first-committer-wins write conflicts.
SERIALIZABLE      snapshot isolation plus commit-time validation of the
                  read set and scanned prefixes (phantom detection):
                  if anything read changed since the snapshot, commit
                  fails with SerializationError and the txn must retry.

``use_locking=False`` turns off write locks, leaving pure optimistic
MVCC -- useful for deterministic single-threaded interleavings (the
isolation demos) where blocking would just hang the script.
"""
from __future__ import annotations

import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Iterator

from .errors import (
    ConstraintViolationError,
    DeadlockError,
    SerializationError,
    TransactionStateError,
    WriteConflictError,
)
from .locking import LockManager, LockMode
from .mvcc import DELETED, VersionStore
from .wal import InMemoryWAL, LogRecord, RecordType, RecoveryHooks


class IsolationLevel(Enum):
    READ_UNCOMMITTED = "READ UNCOMMITTED"
    READ_COMMITTED = "READ COMMITTED"
    REPEATABLE_READ = "REPEATABLE READ"
    SERIALIZABLE = "SERIALIZABLE"

    @property
    def snapshot_isolated(self) -> bool:
        return self in (IsolationLevel.REPEATABLE_READ,
                        IsolationLevel.SERIALIZABLE)


class TxnState(Enum):
    ACTIVE = "ACTIVE"
    COMMITTED = "COMMITTED"
    ABORTED = "ABORTED"


_MISSING = object()  # savepoint bookkeeping sentinel


@dataclass(eq=False)
class Transaction:
    id: int
    level: IsolationLevel
    snapshot_ts: int
    state: TxnState = TxnState.ACTIVE
    lock_reads: bool = False
    write_set: dict[str, Any] = field(default_factory=dict)
    read_set: set[str] = field(default_factory=set)
    scan_prefixes: set[str] = field(default_factory=set)
    savepoints: dict[str, dict[str, Any]] = field(default_factory=dict)
    commit_ts: int | None = None

    def __repr__(self) -> str:
        return (f"<Txn {self.id} {self.level.value} snap={self.snapshot_ts} "
                f"{self.state.value} writes={len(self.write_set)}>")


Constraint = Callable[[dict[str, Any]], bool]


class TransactionManager:
    """Thread-safe ACID transaction manager over a VersionStore."""

    def __init__(
        self,
        initial: dict[str, Any] | None = None,
        *,
        use_locking: bool = True,
        lock_timeout: float | None = None,
        wal: InMemoryWAL | None = None,
        hooks: list[RecoveryHooks] | None = None,
    ):
        self.store = VersionStore(initial)
        self.locks = LockManager(strict=True)
        self.wal = wal if wal is not None else InMemoryWAL()
        self.hooks: list[RecoveryHooks] = list(hooks or [])
        self.use_locking = use_locking
        self.lock_timeout = lock_timeout
        self._lock = threading.RLock()
        self._next_txn_id = 1
        self._active: dict[int, Transaction] = {}
        self._constraints: dict[str, Constraint] = {}
        self.stats = {"begun": 0, "committed": 0, "aborted": 0,
                       "deadlocks": 0, "write_conflicts": 0,
                       "serialization_failures": 0}

    # ------------------------------------------------------------------ #
    # lifecycle
    # ------------------------------------------------------------------ #
    def begin(
        self,
        level: IsolationLevel = IsolationLevel.REPEATABLE_READ,
        *,
        lock_reads: bool = False,
    ) -> Transaction:
        """Start a transaction; its snapshot is the current commit ts.

        ``lock_reads=True`` additionally takes shared strict-2PL locks on
        every key read (held to end of transaction), trading MVCC's
        non-blocking reads for pessimistic read protection.
        """
        with self._lock:
            txn = Transaction(
                id=self._next_txn_id,
                level=level,
                snapshot_ts=self.store.current_ts(),
                lock_reads=lock_reads,
            )
            self._next_txn_id += 1
            self._active[txn.id] = txn
            self.stats["begun"] += 1
            self._log(txn.id, RecordType.BEGIN)
            return txn

    @contextmanager
    def transaction(
        self, level: IsolationLevel = IsolationLevel.REPEATABLE_READ
    ) -> Iterator[Transaction]:
        """``with manager.transaction() as txn: ...`` commit/abort wrapper."""
        txn = self.begin(level)
        try:
            yield txn
        except BaseException:
            if txn.state is TxnState.ACTIVE:
                self.abort(txn)
            raise
        else:
            if txn.state is TxnState.ACTIVE:
                self.commit(txn)

    def commit(self, txn: Transaction) -> int:
        """Validate, log (write-ahead), install atomically; return commit ts."""
        with self._lock:
            self._require_active(txn, "commit")
            try:
                self._validate_locked(txn)
                self._check_constraints_locked(txn)
            except (WriteConflictError, SerializationError,
                    ConstraintViolationError):
                self._abort_locked(txn)
                raise
            # Write-ahead: records + hooks fire BEFORE installing writes.
            try:
                for key in sorted(txn.write_set):
                    self._log(txn.id, RecordType.WRITE, key=key,
                              before=self.store.latest(key),
                              after=txn.write_set[key])
                self._log(txn.id, RecordType.COMMIT)
            except BaseException:
                # Durability could not be guaranteed: do not acknowledge.
                self._abort_locked(txn, log=False)
                raise
            commit_ts = self.store.commit_write_set(txn.id, txn.write_set)
            txn.commit_ts = commit_ts
            txn.state = TxnState.COMMITTED
            self._active.pop(txn.id, None)
            self.stats["committed"] += 1
            self.locks.release_all(txn.id)
            return commit_ts

    def abort(self, txn: Transaction) -> None:
        """Discard the write buffer and release locks. Idempotent if aborted."""
        with self._lock:
            if txn.state is TxnState.ABORTED:
                return
            if txn.state is TxnState.COMMITTED:
                raise TransactionStateError(
                    f"txn {txn.id} already committed; cannot abort")
            self._abort_locked(txn)

    def _abort_locked(self, txn: Transaction, log: bool = True) -> None:
        if log:
            self._log(txn.id, RecordType.ABORT)
        txn.write_set.clear()
        txn.state = TxnState.ABORTED
        self._active.pop(txn.id, None)
        self.stats["aborted"] += 1
        self.locks.release_all(txn.id)

    # ------------------------------------------------------------------ #
    # reads
    # ------------------------------------------------------------------ #
    def read(self, txn: Transaction, key: str) -> Any:
        """Read ``key`` under the transaction's isolation level.

        Own uncommitted writes are always visible to self.  Returns None
        for absent/deleted keys.
        """
        self._require_active(txn, "read")
        if txn.lock_reads and self.use_locking:
            self._acquire(txn, key, LockMode.SHARED)
        with self._lock:
            self._require_active(txn, "read")
            txn.read_set.add(key)
            if key in txn.write_set:
                value = txn.write_set[key]
                return None if value is DELETED else value
            if txn.level is IsolationLevel.READ_UNCOMMITTED:
                dirty = self._dirty_value_locked(txn, key)
                if dirty is not _MISSING:
                    return None if dirty is DELETED else dirty
                return self.store.latest(key)
            ts = (self.store.current_ts()
                  if txn.level is IsolationLevel.READ_COMMITTED
                  else txn.snapshot_ts)
            return self.store.read(key, ts)

    def scan(self, txn: Transaction, prefix: str) -> dict[str, Any]:
        """All live pairs under ``prefix`` visible to ``txn`` (sorted keys)."""
        with self._lock:
            self._require_active(txn, "scan")
            txn.scan_prefixes.add(prefix)
            if txn.level is IsolationLevel.READ_UNCOMMITTED:
                result = self.store.scan(prefix, self.store.current_ts())
                for other in sorted(self._active.values(),
                                    key=lambda t: t.id):
                    if other.id == txn.id:
                        continue
                    self._overlay(result, other.write_set, prefix)
            else:
                ts = (self.store.current_ts()
                      if txn.level is IsolationLevel.READ_COMMITTED
                      else txn.snapshot_ts)
                result = self.store.scan(prefix, ts)
            self._overlay(result, txn.write_set, prefix)
            txn.read_set.update(result)
            return dict(sorted(result.items()))

    @staticmethod
    def _overlay(result: dict[str, Any], writes: dict[str, Any],
                 prefix: str) -> None:
        for key, value in writes.items():
            if not key.startswith(prefix):
                continue
            if value is DELETED:
                result.pop(key, None)
            else:
                result[key] = value

    def _dirty_value_locked(self, txn: Transaction, key: str) -> Any:
        """Newest other transaction's uncommitted value for key, if any."""
        found: Any = _MISSING
        for other in sorted(self._active.values(), key=lambda t: t.id):
            if other.id != txn.id and key in other.write_set:
                found = other.write_set[key]
        return found

    # ------------------------------------------------------------------ #
    # writes
    # ------------------------------------------------------------------ #
    def write(self, txn: Transaction, key: str, value: Any) -> None:
        self._buffer_write(txn, key, value)

    def delete(self, txn: Transaction, key: str) -> None:
        self._buffer_write(txn, key, DELETED)

    def update(self, txn: Transaction, key: str,
               fn: Callable[[Any], Any]) -> Any:
        """Read-modify-write convenience; returns the new value."""
        new_value = fn(self.read(txn, key))
        self.write(txn, key, new_value)
        return new_value

    def _buffer_write(self, txn: Transaction, key: str, value: Any) -> None:
        self._require_active(txn, "write")
        if self.use_locking:
            self._acquire(txn, key, LockMode.EXCLUSIVE)
        with self._lock:
            self._require_active(txn, "write")
            if txn.level.snapshot_isolated and self.store.modified_after(
                    key, txn.snapshot_ts):
                # First-committer-wins: someone committed this key after
                # our snapshot.  Abort (as PostgreSQL does) and report.
                self.stats["write_conflicts"] += 1
                self._abort_locked(txn)
                raise WriteConflictError(txn.id, key)
            txn.write_set[key] = value

    def _acquire(self, txn: Transaction, key: str, mode: LockMode) -> None:
        """Blocking lock acquisition; deadlock victim aborts automatically.

        Called *without* the manager lock held, so other transactions can
        proceed (and release locks) while this one waits.
        """
        try:
            self.locks.acquire(txn.id, key, mode, timeout=self.lock_timeout)
        except DeadlockError:
            with self._lock:
                self.stats["deadlocks"] += 1
                if txn.state is TxnState.ACTIVE:
                    self._abort_locked(txn)
            raise

    # ------------------------------------------------------------------ #
    # savepoints
    # ------------------------------------------------------------------ #
    def savepoint(self, txn: Transaction, name: str) -> None:
        with self._lock:
            self._require_active(txn, "savepoint")
            txn.savepoints[name] = dict(txn.write_set)

    def rollback_to_savepoint(self, txn: Transaction, name: str) -> None:
        """Restore the write buffer to the savepoint; txn stays ACTIVE.

        Locks acquired since the savepoint are kept (strict 2PL), and the
        read set is kept too (conservative for serializable validation).
        """
        with self._lock:
            self._require_active(txn, "rollback to savepoint")
            if name not in txn.savepoints:
                raise TransactionStateError(
                    f"txn {txn.id} has no savepoint {name!r}")
            txn.write_set = dict(txn.savepoints[name])

    def release_savepoint(self, txn: Transaction, name: str) -> None:
        with self._lock:
            self._require_active(txn, "release savepoint")
            txn.savepoints.pop(name, None)

    # ------------------------------------------------------------------ #
    # constraints, checkpoint, introspection
    # ------------------------------------------------------------------ #
    def add_constraint(self, name: str, fn: Constraint) -> None:
        """Register a consistency constraint checked at every commit.

        ``fn`` receives the prospective full state dict and must return
        True for the commit to proceed.
        """
        with self._lock:
            self._constraints[name] = fn

    def remove_constraint(self, name: str) -> bool:
        with self._lock:
            return self._constraints.pop(name, None) is not None

    def checkpoint(self) -> dict[str, Any]:
        """Log a CHECKPOINT and GC versions no active snapshot can see."""
        with self._lock:
            record = self._log(0, RecordType.CHECKPOINT)
            horizon = self.oldest_snapshot()
            dropped = self.store.gc(
                self.store.current_ts() if horizon is None else horizon)
            return {"lsn": record.lsn, "versions_dropped": dropped,
                    "horizon": horizon}

    def add_hook(self, hook: RecoveryHooks) -> None:
        with self._lock:
            self.hooks.append(hook)

    def active_transactions(self) -> list[Transaction]:
        with self._lock:
            return [self._active[k] for k in sorted(self._active)]

    def oldest_snapshot(self) -> int | None:
        with self._lock:
            if not self._active:
                return None
            return min(t.snapshot_ts for t in self._active.values())

    def dump(self) -> dict[str, Any]:
        """Latest committed state."""
        return self.store.dump()

    # ------------------------------------------------------------------ #
    # internals
    # ------------------------------------------------------------------ #
    def _require_active(self, txn: Transaction, op: str) -> None:
        if txn.state is not TxnState.ACTIVE:
            raise TransactionStateError(
                f"cannot {op}: txn {txn.id} is {txn.state.value}")

    def _validate_locked(self, txn: Transaction) -> None:
        if txn.level.snapshot_isolated:
            conflict = self.store.first_conflict(txn.write_set,
                                                 txn.snapshot_ts)
            if conflict is not None:
                self.stats["write_conflicts"] += 1
                raise WriteConflictError(txn.id, conflict)
        if txn.level is IsolationLevel.SERIALIZABLE and txn.write_set:
            # Read-only txns serialise at their snapshot; nothing to check.
            changed = self.store.changed_keys_after(txn.snapshot_ts)
            invalidated = sorted(txn.read_set & changed)
            if invalidated:
                self.stats["serialization_failures"] += 1
                raise SerializationError(txn.id, invalidated[0])
            for prefix in sorted(txn.scan_prefixes):
                phantoms = sorted(k for k in changed
                                  if k.startswith(prefix))
                if phantoms:
                    self.stats["serialization_failures"] += 1
                    raise SerializationError(txn.id, phantoms[0])

    def _check_constraints_locked(self, txn: Transaction) -> None:
        if not self._constraints or not txn.write_set:
            return
        prospective = self.store.dump()
        self._overlay(prospective, txn.write_set, "")
        for name, fn in self._constraints.items():
            if not fn(dict(prospective)):
                raise ConstraintViolationError(txn.id, name)

    def _log(self, txn_id: int, type: RecordType, key: str | None = None,
             before: Any = None, after: Any = None) -> LogRecord:
        """Append to WAL then notify hooks (write-ahead ordering).

        Hooks run synchronously under the manager lock: they must be
        quick and must not call back into the manager.
        """
        record = self.wal.append(txn_id, type, key=key,
                                 before=before, after=after)
        for hook in self.hooks:
            hook.on_record(record)
        return record
