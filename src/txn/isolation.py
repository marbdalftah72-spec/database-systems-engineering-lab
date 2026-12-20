"""Isolation-level anomaly demonstrations.

Each function runs one classic anomaly scenario as a deterministic,
single-threaded interleaving of two transactions (locking disabled, so
the interleaving is exactly the script) and returns the observations
plus whether the anomaly manifested at the requested level.

Expected matrix (``anomaly_matrix()``)::

    anomaly            RU    RC    RR    SER
    dirty read         yes   no    no    no
    non-repeatable     yes   yes   no    no
    phantom            yes   yes   no    no
    lost update        yes   yes   no    no   (write conflict instead)
    write skew         yes   yes   yes   no   (serialization failure)

Write skew surviving REPEATABLE READ is the textbook proof that snapshot
isolation is not serializable.
"""
from __future__ import annotations

from typing import Any

from .errors import SerializationError, WriteConflictError
from .manager import IsolationLevel, TransactionManager

RU = IsolationLevel.READ_UNCOMMITTED
RC = IsolationLevel.READ_COMMITTED
RR = IsolationLevel.REPEATABLE_READ
SER = IsolationLevel.SERIALIZABLE


def _manager(initial: dict[str, Any]) -> TransactionManager:
    return TransactionManager(initial, use_locking=False)


def dirty_read(level: IsolationLevel = RU) -> dict[str, Any]:
    """T2 reads T1's uncommitted write; T1 then aborts (value never existed)."""
    m = _manager({"x": 1})
    t1, t2 = m.begin(level), m.begin(level)
    m.write(t1, "x", 999)
    seen = m.read(t2, "x")
    m.abort(t1)
    after = m.read(t2, "x")
    m.commit(t2)
    return {"level": level.value, "seen_during": seen, "seen_after": after,
            "anomaly_present": seen == 999}


def non_repeatable_read(level: IsolationLevel = RC) -> dict[str, Any]:
    """T2 reads x twice; T1 commits a new x in between."""
    m = _manager({"x": 1})
    t2 = m.begin(level)
    first = m.read(t2, "x")
    t1 = m.begin(level)
    m.write(t1, "x", 2)
    m.commit(t1)
    second = m.read(t2, "x")
    m.commit(t2)
    return {"level": level.value, "first": first, "second": second,
            "anomaly_present": first != second}


def phantom(level: IsolationLevel = RC) -> dict[str, Any]:
    """T2 scans a prefix twice; T1 inserts a matching row in between."""
    m = _manager({"acct:a": 10, "acct:b": 20})
    t2 = m.begin(level)
    first = m.scan(t2, "acct:")
    t1 = m.begin(level)
    m.write(t1, "acct:c", 30)
    m.commit(t1)
    second = m.scan(t2, "acct:")
    m.commit(t2)
    return {"level": level.value, "first_count": len(first),
            "second_count": len(second),
            "anomaly_present": len(first) != len(second)}


def lost_update(level: IsolationLevel = RC) -> dict[str, Any]:
    """Both read balance=100; T1 adds 10, T2 subtracts 10.

    Correct serial result is 100.  Under RU/RC the second commit silently
    overwrites the first (final 90, the +10 is lost); under RR/SER the
    second writer gets a WriteConflictError and must retry.
    """
    m = _manager({"balance": 100})
    t1, t2 = m.begin(level), m.begin(level)
    b1, b2 = m.read(t1, "balance"), m.read(t2, "balance")
    m.write(t1, "balance", b1 + 10)
    m.commit(t1)
    conflict = False
    try:
        m.write(t2, "balance", b2 - 10)
        m.commit(t2)
    except WriteConflictError:
        conflict = True
    final = m.dump()["balance"]
    return {"level": level.value, "final": final,
            "write_conflict": conflict,
            "anomaly_present": final == 90}


def write_skew(level: IsolationLevel = RR) -> dict[str, Any]:
    """Two doctors on call; each checks both are on, then goes off call.

    Constraint "at least one on call" holds in each snapshot, yet under
    snapshot isolation both commits succeed and nobody is on call.
    SERIALIZABLE validation aborts the second committer.
    """
    m = _manager({"oncall:alice": True, "oncall:bob": True})
    t1, t2 = m.begin(level), m.begin(level)
    # Both check first, then both write -- otherwise at READ UNCOMMITTED
    # the second doctor would dirty-read the first's write and stay on.
    checks = [(txn, me, m.read(txn, "oncall:alice")
               and m.read(txn, "oncall:bob"))
              for txn, me in ((t1, "oncall:alice"), (t2, "oncall:bob"))]
    for txn, me, both_on in checks:
        if both_on:
            m.write(txn, me, False)
    m.commit(t1)
    serialization_failure = False
    try:
        m.commit(t2)
    except SerializationError:
        serialization_failure = True
    final = m.dump()
    nobody_on = not final["oncall:alice"] and not final["oncall:bob"]
    return {"level": level.value, "final": final,
            "serialization_failure": serialization_failure,
            "anomaly_present": nobody_on}


def read_skew(level: IsolationLevel = RC) -> dict[str, Any]:
    """T2 reads x, T1 moves 50 from x to y and commits, T2 reads y.

    T2 observes a state that never existed (x pre-transfer, y
    post-transfer): the pair sums to 150 instead of the invariant 100.
    """
    m = _manager({"x": 50, "y": 50})
    t2 = m.begin(level)
    x = m.read(t2, "x")
    t1 = m.begin(level)
    m.write(t1, "x", 0)
    m.write(t1, "y", 100)
    m.commit(t1)
    y = m.read(t2, "y")
    m.commit(t2)
    return {"level": level.value, "x": x, "y": y, "sum": x + y,
            "anomaly_present": x + y != 100}


DEMOS = {
    "dirty_read": dirty_read,
    "non_repeatable_read": non_repeatable_read,
    "phantom": phantom,
    "lost_update": lost_update,
    "write_skew": write_skew,
    "read_skew": read_skew,
}


def anomaly_matrix() -> dict[str, dict[str, bool]]:
    """Run every demo at every level: {anomaly: {level: present?}}."""
    return {
        name: {level.value: demo(level)["anomaly_present"]
               for level in IsolationLevel}
        for name, demo in DEMOS.items()
    }
