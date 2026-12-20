"""Exception hierarchy for the transaction subsystem.

Every failure mode a caller may legitimately want to distinguish gets its
own type, all deriving from :class:`TransactionError` so a single
``except TransactionError`` catches the lot.
"""
from __future__ import annotations


class TransactionError(Exception):
    """Base class for all transaction-subsystem errors."""


class TransactionStateError(TransactionError):
    """Operation attempted on a transaction that is not ACTIVE.

    Raised for reads/writes after commit or abort, double commit,
    commit after abort, savepoint use on a finished transaction, ...
    """


class DeadlockError(TransactionError):
    """This transaction was chosen as the deadlock victim.

    Attributes:
        victim: transaction id that must abort (the youngest in the cycle).
        cycle: the wait-for cycle, as a list of transaction ids where each
            waits on the next and the last waits on the first.
    """

    def __init__(self, victim: int, cycle: list[int] | None = None):
        self.victim = victim
        self.cycle = list(cycle or [])
        super().__init__(
            f"deadlock detected; victim txn {victim} must abort "
            f"(cycle: {' -> '.join(map(str, self.cycle))})"
        )


class LockTimeoutError(TransactionError):
    """A blocking lock acquisition exceeded its timeout."""

    def __init__(self, txn_id: int, resource: str, timeout: float):
        self.txn_id = txn_id
        self.resource = resource
        self.timeout = timeout
        super().__init__(
            f"txn {txn_id} timed out after {timeout}s waiting for {resource!r}"
        )


class LockPhaseError(TransactionError):
    """Strict two-phase locking violation.

    Raised when a transaction tries to acquire a *new* lock after it has
    entered the shrinking phase (released a lock), which would break the
    two-phase locking guarantee of conflict serializability.
    """


class WriteConflictError(TransactionError):
    """First-committer-wins violation (snapshot isolation).

    The key was modified by a transaction that committed after this
    transaction's snapshot was taken, so this transaction cannot write it.
    """

    def __init__(self, txn_id: int, key: str):
        self.txn_id = txn_id
        self.key = key
        super().__init__(
            f"txn {txn_id} write-write conflict on {key!r}: "
            "key changed after snapshot"
        )


class SerializationError(TransactionError):
    """Serializable validation failed at commit time.

    The transaction's read set (or a scanned range) was invalidated by a
    concurrently committed transaction; retrying the whole transaction is
    the correct response.
    """

    def __init__(self, txn_id: int, key: str | None = None):
        self.txn_id = txn_id
        self.key = key
        detail = f" on {key!r}" if key is not None else ""
        super().__init__(
            f"txn {txn_id} serialization failure{detail}: "
            "read set invalidated by concurrent commit"
        )


class ConstraintViolationError(TransactionError):
    """A registered consistency constraint rejected the commit."""

    def __init__(self, txn_id: int, constraint: str):
        self.txn_id = txn_id
        self.constraint = constraint
        super().__init__(
            f"txn {txn_id} aborted: constraint {constraint!r} violated"
        )
