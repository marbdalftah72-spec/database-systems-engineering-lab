"""Two-phase locking (2PL) lock manager with deadlock detection.

Features
--------
* Shared (S) / exclusive (X) locks with the classic compatibility matrix::

              held S    held X
      req S     yes       no
      req X     no        no

* Re-entrant acquisition (a holder re-requesting a mode it already covers
  succeeds immediately) and S->X lock *upgrade*.
* FIFO fairness: a request may not barge ahead of an earlier queued
  request it conflicts with, so writers cannot starve.
* Two-phase discipline: once a transaction releases an individual lock it
  is in the shrinking phase and may not acquire new locks
  (:class:`LockPhaseError`).  In ``strict`` mode individual release is
  forbidden altogether -- locks are held until ``release_all`` at
  commit/abort time (strict 2PL, which also prevents cascading aborts).
* Deadlock detection via a wait-for graph.  Edges run from a waiting
  transaction to every holder / earlier waiter blocking it.  A new edge
  is the only thing that can close a cycle, so detection runs on enqueue.
  The victim is the youngest transaction in the cycle (largest id; the
  policy is configurable).  The victim's blocking ``acquire`` raises
  :class:`DeadlockError`; the victim is then expected to abort and call
  ``release_all``, which unblocks the survivor(s).

All state is guarded by one condition variable; waiters sleep on it and
re-check grantability when notified.  No polling, no busy-wait.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from enum import Enum

from .errors import DeadlockError, LockPhaseError, LockTimeoutError


class LockMode(Enum):
    SHARED = "S"
    EXCLUSIVE = "X"

    def conflicts_with(self, other: "LockMode") -> bool:
        """True if two *different* transactions cannot hold these modes."""
        return self is LockMode.EXCLUSIVE or other is LockMode.EXCLUSIVE

    def covers(self, other: "LockMode") -> bool:
        """True if holding ``self`` already satisfies a request for ``other``."""
        return self is LockMode.EXCLUSIVE or self is other


@dataclass
class _Waiter:
    txn_id: int
    mode: LockMode


class LockManager:
    """Thread-safe S/X lock manager with wait-for-graph deadlock detection."""

    def __init__(self, strict: bool = False, victim_policy: str = "youngest"):
        if victim_policy not in ("youngest", "oldest"):
            raise ValueError("victim_policy must be 'youngest' or 'oldest'")
        self.strict = strict
        self.victim_policy = victim_policy
        self._cond = threading.Condition(threading.RLock())
        self._holders: dict[str, dict[int, LockMode]] = {}
        self._queues: dict[str, list[_Waiter]] = {}
        self._shrinking: set[int] = set()
        self._victims: dict[int, DeadlockError] = {}
        self.deadlocks_detected = 0

    # ------------------------------------------------------------------ #
    # introspection
    # ------------------------------------------------------------------ #
    def holders(self, resource: str) -> dict[int, LockMode]:
        with self._cond:
            return dict(self._holders.get(resource, {}))

    def mode_of(self, txn_id: int, resource: str) -> LockMode | None:
        with self._cond:
            return self._holders.get(resource, {}).get(txn_id)

    def held_by(self, txn_id: int) -> dict[str, LockMode]:
        with self._cond:
            return {
                res: modes[txn_id]
                for res, modes in self._holders.items()
                if txn_id in modes
            }

    def queued(self, resource: str) -> list[tuple[int, LockMode]]:
        with self._cond:
            return [(w.txn_id, w.mode) for w in self._queues.get(resource, [])]

    def is_shrinking(self, txn_id: int) -> bool:
        with self._cond:
            return txn_id in self._shrinking

    def wait_for_graph(self) -> dict[int, set[int]]:
        """Current wait-for graph: waiter -> set of transactions blocking it."""
        with self._cond:
            return self._wait_for_graph_locked()

    def find_cycle(self) -> list[int] | None:
        """Return one wait-for cycle (list of txn ids) or ``None``."""
        with self._cond:
            return self._find_cycle_locked(self._wait_for_graph_locked())

    # ------------------------------------------------------------------ #
    # acquisition
    # ------------------------------------------------------------------ #
    def acquire(
        self,
        txn_id: int,
        resource: str,
        mode: LockMode = LockMode.EXCLUSIVE,
        timeout: float | None = None,
    ) -> LockMode:
        """Block until ``txn_id`` holds ``mode`` on ``resource``.

        Raises DeadlockError if this transaction is chosen as victim,
        LockTimeoutError if ``timeout`` (seconds) elapses first, and
        LockPhaseError on a 2PL phase violation.
        """
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._cond:
            held = self.mode_of(txn_id, resource)
            if held is not None and held.covers(mode):
                return held
            if txn_id in self._shrinking:
                raise LockPhaseError(
                    f"txn {txn_id} is in shrinking phase; cannot acquire "
                    f"{mode.value} on {resource!r} (2PL violation)"
                )
            if self._can_grant_locked(txn_id, resource, mode, queue_pos=None):
                self._grant_locked(txn_id, resource, mode)
                return mode

            waiter = _Waiter(txn_id, mode)
            queue = self._queues.setdefault(resource, [])
            queue.append(waiter)
            try:
                # A new wait edge is the only way a cycle can form.
                self._detect_deadlock_locked(requester=txn_id)
                while True:
                    if txn_id in self._victims:
                        raise self._victims.pop(txn_id)
                    pos = queue.index(waiter)
                    if self._can_grant_locked(txn_id, resource, mode, pos):
                        queue.pop(pos)
                        self._grant_locked(txn_id, resource, mode)
                        self._cond.notify_all()  # queue advanced
                        return mode
                    remaining = (
                        None if deadline is None else deadline - time.monotonic()
                    )
                    if remaining is not None and remaining <= 0:
                        raise LockTimeoutError(txn_id, resource, timeout or 0.0)
                    self._cond.wait(remaining)
            except BaseException:
                if waiter in queue:
                    queue.remove(waiter)
                    self._cond.notify_all()
                raise

    def try_acquire(
        self,
        txn_id: int,
        resource: str,
        mode: LockMode = LockMode.EXCLUSIVE,
    ) -> bool:
        """Non-blocking acquire; True iff granted (fairness still applies)."""
        with self._cond:
            held = self.mode_of(txn_id, resource)
            if held is not None and held.covers(mode):
                return True
            if txn_id in self._shrinking:
                raise LockPhaseError(
                    f"txn {txn_id} is in shrinking phase; cannot acquire "
                    f"{mode.value} on {resource!r} (2PL violation)"
                )
            # queue_pos = len(queue): every queued waiter is ahead of us.
            pos = len(self._queues.get(resource, []))
            if not self._can_grant_locked(txn_id, resource, mode, pos):
                return False
            self._grant_locked(txn_id, resource, mode)
            return True

    # ------------------------------------------------------------------ #
    # release
    # ------------------------------------------------------------------ #
    def release(self, txn_id: int, resource: str) -> bool:
        """Release one lock; enters the shrinking phase (non-strict mode)."""
        with self._cond:
            if self.strict:
                raise LockPhaseError(
                    "strict 2PL: locks are held until release_all() "
                    "at commit/abort"
                )
            modes = self._holders.get(resource, {})
            if txn_id not in modes:
                return False
            del modes[txn_id]
            self._shrinking.add(txn_id)
            self._cond.notify_all()
            return True

    def downgrade(self, txn_id: int, resource: str) -> bool:
        """Convert a held X lock to S (enters shrinking phase)."""
        with self._cond:
            if self.strict:
                raise LockPhaseError("strict 2PL: no downgrade before end")
            modes = self._holders.get(resource, {})
            if modes.get(txn_id) is not LockMode.EXCLUSIVE:
                return False
            modes[txn_id] = LockMode.SHARED
            self._shrinking.add(txn_id)
            self._cond.notify_all()
            return True

    def release_all(self, txn_id: int) -> int:
        """Release every lock (and queued request) of a finished txn.

        Returns the number of locks released.  Also clears the phase and
        any pending victim mark, so the id could be reused afterwards.
        """
        with self._cond:
            released = 0
            for modes in self._holders.values():
                if txn_id in modes:
                    del modes[txn_id]
                    released += 1
            for queue in self._queues.values():
                queue[:] = [w for w in queue if w.txn_id != txn_id]
            self._shrinking.discard(txn_id)
            self._victims.pop(txn_id, None)
            self._cond.notify_all()
            return released

    # ------------------------------------------------------------------ #
    # internals (condition lock held)
    # ------------------------------------------------------------------ #
    def _grant_locked(self, txn_id: int, resource: str, mode: LockMode) -> None:
        modes = self._holders.setdefault(resource, {})
        current = modes.get(txn_id)
        if current is None or mode is LockMode.EXCLUSIVE:
            modes[txn_id] = mode

    def _can_grant_locked(
        self, txn_id: int, resource: str, mode: LockMode, queue_pos: int | None
    ) -> bool:
        """Grantable w.r.t. holders and (for fairness) earlier waiters.

        ``queue_pos`` is the requester's index in the wait queue, or the
        queue length for a try-acquire, or ``None`` for a fresh request
        that has not queued yet (it must not barge past queued waiters).
        """
        for holder, held_mode in self._holders.get(resource, {}).items():
            if holder != txn_id and mode.conflicts_with(held_mode):
                return False
        queue = self._queues.get(resource, [])
        ahead = queue if queue_pos is None else queue[:queue_pos]
        for waiter in ahead:
            if waiter.txn_id != txn_id and mode.conflicts_with(waiter.mode):
                return False
        return True

    def _wait_for_graph_locked(self) -> dict[int, set[int]]:
        graph: dict[int, set[int]] = {}
        for resource, queue in self._queues.items():
            holders = self._holders.get(resource, {})
            for pos, waiter in enumerate(queue):
                blockers = graph.setdefault(waiter.txn_id, set())
                for holder, held_mode in holders.items():
                    if holder != waiter.txn_id and waiter.mode.conflicts_with(
                        held_mode
                    ):
                        blockers.add(holder)
                for earlier in queue[:pos]:
                    if earlier.txn_id != waiter.txn_id and waiter.mode.conflicts_with(
                        earlier.mode
                    ):
                        blockers.add(earlier.txn_id)
        return {txn: b for txn, b in graph.items() if b}

    @staticmethod
    def _find_cycle_locked(graph: dict[int, set[int]]) -> list[int] | None:
        """Deterministic DFS cycle search (sorted nodes and edges)."""
        WHITE, GRAY, BLACK = 0, 1, 2
        color: dict[int, int] = {}
        stack: list[int] = []

        def visit(node: int) -> list[int] | None:
            color[node] = GRAY
            stack.append(node)
            for nxt in sorted(graph.get(node, ())):
                state = color.get(nxt, WHITE)
                if state == GRAY:
                    return stack[stack.index(nxt):]
                if state == WHITE:
                    found = visit(nxt)
                    if found is not None:
                        return found
            stack.pop()
            color[node] = BLACK
            return None

        for node in sorted(graph):
            if color.get(node, WHITE) == WHITE:
                found = visit(node)
                if found is not None:
                    return found
        return None

    def _detect_deadlock_locked(self, requester: int) -> None:
        cycle = self._find_cycle_locked(self._wait_for_graph_locked())
        if cycle is None:
            return
        self.deadlocks_detected += 1
        victim = max(cycle) if self.victim_policy == "youngest" else min(cycle)
        error = DeadlockError(victim, cycle)
        if victim == requester:
            raise error
        # Victim is asleep in acquire(); mark and wake it.  It will raise
        # DeadlockError, abort, and release_all(), unblocking the cycle.
        self._victims[victim] = error
        self._cond.notify_all()
