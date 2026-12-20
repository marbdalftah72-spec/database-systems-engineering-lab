"""Transaction subsystem: ACID manager, 2PL locking, MVCC, WAL recovery.

Pure-stdlib systems-engineering lab implementation.  Honest scope: an
in-memory teaching/research model of the classic algorithms (strict 2PL
with wait-for-graph deadlock detection, snapshot-isolation MVCC,
serializable validation, write-ahead logging) -- not a production DBMS.
"""
from .errors import (
    ConstraintViolationError,
    DeadlockError,
    LockPhaseError,
    LockTimeoutError,
    SerializationError,
    TransactionError,
    TransactionStateError,
    WriteConflictError,
)
from .isolation import DEMOS, anomaly_matrix
from .locking import LockManager, LockMode
from .manager import IsolationLevel, Transaction, TransactionManager, TxnState
from .mvcc import DELETED, Version, VersionStore
from .wal import (
    InMemoryWAL,
    LogRecord,
    RecordType,
    RecoveryHooks,
    RecoveryReport,
    recover,
    simulate_crash_and_recover,
)

__all__ = [
    "DELETED", "DEMOS", "ConstraintViolationError", "DeadlockError",
    "InMemoryWAL", "IsolationLevel", "LockManager", "LockMode",
    "LockPhaseError", "LockTimeoutError", "LogRecord", "RecordType",
    "RecoveryHooks", "RecoveryReport", "SerializationError",
    "Transaction", "TransactionError", "TransactionManager",
    "TransactionStateError", "TxnState", "Version", "VersionStore",
    "WriteConflictError", "anomaly_matrix", "recover",
    "simulate_crash_and_recover",
]
