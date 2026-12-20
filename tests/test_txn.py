"""Tests for src/txn: 2PL locking, MVCC, ACID manager, isolation, WAL.

Threaded tests are deterministic: synchronisation via Events/Barriers and
join-with-timeout assertions, never sleep-and-hope for correctness (short
sleeps are used only for negative "still blocked" checks).
"""
import sys
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from txn import (  # noqa: E402
    DELETED,
    ConstraintViolationError,
    DeadlockError,
    IsolationLevel,
    LockManager,
    LockMode,
    LockPhaseError,
    LockTimeoutError,
    RecordType,
    SerializationError,
    TransactionManager,
    TransactionStateError,
    TxnState,
    VersionStore,
    WriteConflictError,
    anomaly_matrix,
    recover,
    simulate_crash_and_recover,
)
from txn import isolation as iso  # noqa: E402

S, X = LockMode.SHARED, LockMode.EXCLUSIVE
RU, RC, RR, SER = (IsolationLevel.READ_UNCOMMITTED,
                   IsolationLevel.READ_COMMITTED,
                   IsolationLevel.REPEATABLE_READ,
                   IsolationLevel.SERIALIZABLE)


def wait_until(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.002)
    return predicate()


def run_thread(fn):
    box = {}

    def target():
        try:
            box["result"] = fn()
        except BaseException as exc:  # noqa: BLE001 - re-raised via box
            box["error"] = exc

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    return thread, box


class TestLocking(unittest.TestCase):
    def test_shared_shared_compatible(self):
        lm = LockManager()
        lm.acquire(1, "a", S)
        self.assertTrue(lm.try_acquire(2, "a", S))
        self.assertEqual(lm.holders("a"), {1: S, 2: S})

    def test_exclusive_conflicts_with_shared_and_exclusive(self):
        lm = LockManager()
        lm.acquire(1, "a", S)
        self.assertFalse(lm.try_acquire(2, "a", X))
        lm.release_all(1)
        lm.acquire(1, "a", X)
        self.assertFalse(lm.try_acquire(2, "a", S))
        self.assertFalse(lm.try_acquire(2, "a", X))

    def test_reentrant_and_upgrade(self):
        lm = LockManager()
        lm.acquire(1, "a", S)
        self.assertEqual(lm.acquire(1, "a", S), S)  # re-entrant
        self.assertEqual(lm.acquire(1, "a", X), X)  # upgrade, sole holder
        self.assertEqual(lm.acquire(1, "a", S), X)  # covered by X
        self.assertEqual(lm.mode_of(1, "a"), X)

    def test_different_resources_independent(self):
        lm = LockManager()
        lm.acquire(1, "a", X)
        self.assertTrue(lm.try_acquire(2, "b", X))

    def test_release_wakes_waiter(self):
        lm = LockManager()
        lm.acquire(1, "a", X)
        acquired = threading.Event()

        def waiter():
            lm.acquire(2, "a", X)
            acquired.set()

        thread, box = run_thread(waiter)
        self.assertTrue(wait_until(lambda: lm.queued("a") == [(2, X)]))
        self.assertFalse(acquired.wait(0.1))  # still blocked
        lm.release(1, "a")
        thread.join(5)
        self.assertFalse(thread.is_alive())
        self.assertTrue(acquired.is_set())
        self.assertNotIn("error", box)

    def test_fifo_fairness_no_barging(self):
        lm = LockManager()
        lm.acquire(1, "a", X)
        thread, _ = run_thread(lambda: lm.acquire(2, "a", X))
        self.assertTrue(wait_until(lambda: lm.queued("a") == [(2, X)]))
        # A shared request compatible with nobody queued ahead must wait
        # its turn even though it would conflict only with the waiter.
        lm2_holders = lm.holders("a")
        self.assertEqual(lm2_holders, {1: X})
        self.assertFalse(lm.try_acquire(3, "a", S))
        lm.release_all(1)
        thread.join(5)
        self.assertEqual(lm.holders("a"), {2: X})

    def test_lock_timeout(self):
        lm = LockManager()
        lm.acquire(1, "a", X)
        with self.assertRaises(LockTimeoutError):
            lm.acquire(2, "a", X, timeout=0.05)
        self.assertEqual(lm.queued("a"), [])  # waiter cleaned up

    def test_two_phase_shrinking_blocks_new_acquire(self):
        lm = LockManager()
        lm.acquire(1, "a", X)
        lm.acquire(1, "b", X)
        lm.release(1, "a")
        self.assertTrue(lm.is_shrinking(1))
        with self.assertRaises(LockPhaseError):
            lm.acquire(1, "c", X)
        lm.release_all(1)
        self.assertFalse(lm.is_shrinking(1))
        lm.acquire(1, "c", X)  # id reusable after end

    def test_strict_mode_forbids_early_release_and_downgrade(self):
        lm = LockManager(strict=True)
        lm.acquire(1, "a", X)
        with self.assertRaises(LockPhaseError):
            lm.release(1, "a")
        with self.assertRaises(LockPhaseError):
            lm.downgrade(1, "a")
        self.assertEqual(lm.release_all(1), 1)

    def test_downgrade_allows_shared(self):
        lm = LockManager()
        lm.acquire(1, "a", X)
        self.assertTrue(lm.downgrade(1, "a"))
        self.assertTrue(lm.try_acquire(2, "a", S))
        self.assertFalse(lm.try_acquire(3, "a", X))

    def test_wait_for_graph_edges(self):
        lm = LockManager()
        lm.acquire(1, "a", X)
        thread, _ = run_thread(lambda: lm.acquire(2, "a", S))
        self.assertTrue(wait_until(lambda: lm.wait_for_graph() == {2: {1}}))
        self.assertIsNone(lm.find_cycle())
        lm.release_all(1)
        thread.join(5)

    def _deadlock_scenario(self, lm):
        """T1 holds a, T2 holds b; both grab the other's. T2 (youngest)
        must be the victim regardless of who queues first."""
        lm.acquire(1, "a", X)
        lm.acquire(2, "b", X)
        barrier = threading.Barrier(2)
        outcomes = {}

        def grab(txn, resource):
            barrier.wait(5)
            try:
                lm.acquire(txn, resource, X)
                outcomes[txn] = "acquired"
            except DeadlockError as exc:
                outcomes[txn] = exc
                lm.release_all(txn)  # victim aborts

        t1, _ = run_thread(lambda: grab(1, "b"))
        t2, _ = run_thread(lambda: grab(2, "a"))
        t1.join(5)
        t2.join(5)
        self.assertFalse(t1.is_alive() or t2.is_alive())
        return outcomes

    def test_deadlock_youngest_victim(self):
        lm = LockManager()
        outcomes = self._deadlock_scenario(lm)
        self.assertEqual(outcomes[1], "acquired")  # survivor proceeds
        self.assertIsInstance(outcomes[2], DeadlockError)
        self.assertEqual(outcomes[2].victim, 2)
        self.assertEqual(set(outcomes[2].cycle), {1, 2})
        self.assertEqual(lm.deadlocks_detected, 1)
        self.assertEqual(lm.held_by(1), {"a": X, "b": X})
        self.assertEqual(lm.held_by(2), {})

    def test_deadlock_oldest_victim_policy(self):
        lm = LockManager(victim_policy="oldest")
        outcomes = self._deadlock_scenario(lm)
        self.assertIsInstance(outcomes[1], DeadlockError)
        self.assertEqual(outcomes[2], "acquired")

    def test_upgrade_deadlock(self):
        lm = LockManager()
        lm.acquire(1, "a", S)
        lm.acquire(2, "a", S)
        barrier = threading.Barrier(2)
        outcomes = {}

        def upgrade(txn):
            barrier.wait(5)
            try:
                lm.acquire(txn, "a", X)
                outcomes[txn] = "upgraded"
            except DeadlockError as exc:
                outcomes[txn] = exc
                lm.release_all(txn)

        threads = [run_thread(lambda t=t: upgrade(t))[0] for t in (1, 2)]
        for thread in threads:
            thread.join(5)
            self.assertFalse(thread.is_alive())
        self.assertEqual(outcomes[1], "upgraded")
        self.assertIsInstance(outcomes[2], DeadlockError)
        self.assertEqual(lm.mode_of(1, "a"), X)

    def test_three_way_deadlock_cycle(self):
        lm = LockManager()
        for txn, res in ((1, "a"), (2, "b"), (3, "c")):
            lm.acquire(txn, res, X)
        barrier = threading.Barrier(3)
        outcomes = {}

        def grab(txn, resource):
            barrier.wait(5)
            try:
                lm.acquire(txn, resource, X)
                outcomes[txn] = "acquired"
                # Release so the next waiter in the broken cycle proceeds:
                # victim 3 frees c -> 2 gets c, frees b -> 1 gets b.
                lm.release_all(txn)
            except DeadlockError as exc:
                outcomes[txn] = exc
                lm.release_all(txn)

        threads = [run_thread(lambda t=t, r=r: grab(t, r))[0]
                   for t, r in ((1, "b"), (2, "c"), (3, "a"))]
        for thread in threads:
            thread.join(5)
            self.assertFalse(thread.is_alive())
        victims = [t for t, o in outcomes.items()
                   if isinstance(o, DeadlockError)]
        self.assertEqual(victims, [3])  # youngest of the 3-cycle
        self.assertEqual(outcomes[1], "acquired")
        self.assertEqual(outcomes[2], "acquired")


class TestMVCC(unittest.TestCase):
    def test_snapshot_visibility(self):
        store = VersionStore({"x": 1})
        snap = store.snapshot()
        store.commit_write_set(7, {"x": 2})
        self.assertEqual(store.read("x", snap), 1)  # old snapshot stable
        self.assertEqual(store.latest("x"), 2)

    def test_absent_and_tombstone(self):
        store = VersionStore({"x": 1})
        snap = store.snapshot()
        store.commit_write_set(7, {"x": DELETED})
        self.assertEqual(store.read("x", snap), 1)
        self.assertIsNone(store.latest("x"))
        self.assertFalse(store.exists("x", store.current_ts()))
        self.assertIsNone(store.latest("never-existed"))

    def test_atomic_multi_key_commit_one_timestamp(self):
        store = VersionStore({"a": 1, "b": 1})
        before = store.current_ts()
        ts = store.commit_write_set(7, {"a": 2, "b": 2})
        self.assertEqual(ts, before + 1)
        self.assertEqual(store.dump(before), {"a": 1, "b": 1})
        self.assertEqual(store.dump(), {"a": 2, "b": 2})

    def test_empty_write_set_consumes_no_timestamp(self):
        store = VersionStore({"x": 1})
        self.assertEqual(store.commit_write_set(7, {}), store.current_ts())

    def test_scan_prefix_snapshot(self):
        store = VersionStore({"acct:a": 1, "acct:b": 2, "other": 3})
        snap = store.snapshot()
        store.commit_write_set(7, {"acct:c": 4, "acct:a": DELETED})
        self.assertEqual(store.scan("acct:", snap),
                         {"acct:a": 1, "acct:b": 2})
        self.assertEqual(store.scan("acct:", store.current_ts()),
                         {"acct:b": 2, "acct:c": 4})

    def test_modified_and_changed_after(self):
        store = VersionStore({"x": 1, "y": 1})
        snap = store.snapshot()
        store.commit_write_set(7, {"x": 2})
        self.assertTrue(store.modified_after("x", snap))
        self.assertFalse(store.modified_after("y", snap))
        self.assertEqual(store.changed_keys_after(snap), {"x"})
        self.assertEqual(store.changed_keys_after(snap, prefix="z"), set())
        self.assertEqual(store.first_conflict(["y", "x"], snap), "x")
        self.assertIsNone(store.first_conflict(["y"], snap))

    def test_version_chain_history(self):
        store = VersionStore({"x": 1})
        store.commit_write_set(7, {"x": 2})
        store.commit_write_set(8, {"x": 3})
        chain = store.versions("x")
        self.assertEqual([v.value for v in chain], [1, 2, 3])
        self.assertEqual([v.created_by for v in chain], [0, 7, 8])
        self.assertEqual(store.version_count(), 3)

    def test_gc_keeps_visible_drops_old(self):
        store = VersionStore({"x": 1, "y": 1})
        old_snap = store.snapshot()
        store.commit_write_set(7, {"x": 2})
        store.commit_write_set(8, {"x": 3, "y": DELETED})
        # GC horizon at old snapshot: nothing unreachable yet.
        self.assertEqual(store.gc(old_snap), 0)
        dropped = store.gc(store.current_ts())
        self.assertEqual(dropped, 4)  # x:1,2 and y chain (1 + tombstone)
        self.assertEqual(store.dump(), {"x": 3})
        self.assertEqual(store.version_count(), 1)

    def test_concurrent_readers_never_blocked_by_writer(self):
        store = VersionStore({"x": 0})
        snap = store.snapshot()
        done = threading.Event()

        def writer():
            for i in range(1, 200):
                store.commit_write_set(7, {"x": i})
            done.set()

        thread, _ = run_thread(writer)
        reads = {store.read("x", snap) for _ in range(200)}
        thread.join(5)
        self.assertTrue(done.is_set())
        self.assertEqual(reads, {0})  # snapshot perfectly stable
        self.assertEqual(store.latest("x"), 199)


class TestManager(unittest.TestCase):
    def test_commit_installs_atomically_invisible_before(self):
        m = TransactionManager({"x": 1, "y": 1})
        t1, t2 = m.begin(), m.begin()
        m.write(t1, "x", 2)
        m.write(t1, "y", 2)
        self.assertEqual((m.read(t2, "x"), m.read(t2, "y")), (1, 1))
        self.assertEqual((m.read(t1, "x"), m.read(t1, "y")), (2, 2))
        m.commit(t1)
        t3 = m.begin()
        self.assertEqual((m.read(t3, "x"), m.read(t3, "y")), (2, 2))
        m.abort(t2)
        m.commit(t3)

    def test_abort_discards_and_releases_locks(self):
        m = TransactionManager({"x": 1})
        t = m.begin()
        m.write(t, "x", 99)
        m.abort(t)
        m.abort(t)  # idempotent
        self.assertEqual(m.dump(), {"x": 1})
        self.assertEqual(m.locks.held_by(t.id), {})
        self.assertEqual(t.state, TxnState.ABORTED)

    def test_state_errors(self):
        m = TransactionManager({"x": 1})
        t = m.begin()
        m.commit(t)
        with self.assertRaises(TransactionStateError):
            m.commit(t)
        with self.assertRaises(TransactionStateError):
            m.read(t, "x")
        with self.assertRaises(TransactionStateError):
            m.abort(t)
        t2 = m.begin()
        m.abort(t2)
        with self.assertRaises(TransactionStateError):
            m.write(t2, "x", 2)

    def test_context_manager_commit_and_rollback(self):
        m = TransactionManager({"x": 1})
        with m.transaction() as t:
            m.write(t, "x", 2)
        self.assertEqual(m.dump()["x"], 2)
        with self.assertRaises(RuntimeError):
            with m.transaction() as t:
                m.write(t, "x", 3)
                raise RuntimeError("boom")
        self.assertEqual(m.dump()["x"], 2)
        self.assertEqual(m.stats["committed"], 1)
        self.assertEqual(m.stats["aborted"], 1)

    def test_delete_and_own_write_visibility(self):
        m = TransactionManager({"x": 1, "y": 2})
        t = m.begin()
        m.delete(t, "x")
        self.assertIsNone(m.read(t, "x"))
        self.assertEqual(m.scan(t, ""), {"y": 2})
        m.commit(t)
        self.assertEqual(m.dump(), {"y": 2})

    def test_savepoint_partial_rollback(self):
        m = TransactionManager({"x": 0})
        t = m.begin()
        m.write(t, "x", 1)
        m.savepoint(t, "sp")
        m.write(t, "x", 2)
        m.write(t, "y", 9)
        m.rollback_to_savepoint(t, "sp")
        self.assertEqual(m.read(t, "x"), 1)
        self.assertIsNone(m.read(t, "y"))
        m.commit(t)
        self.assertEqual(m.dump(), {"x": 1})

    def test_savepoint_unknown_and_release(self):
        m = TransactionManager()
        t = m.begin()
        with self.assertRaises(TransactionStateError):
            m.rollback_to_savepoint(t, "nope")
        m.savepoint(t, "sp")
        m.release_savepoint(t, "sp")
        with self.assertRaises(TransactionStateError):
            m.rollback_to_savepoint(t, "sp")
        m.abort(t)

    def test_constraint_violation_aborts(self):
        m = TransactionManager({"balance": 100})
        m.add_constraint("non-negative",
                         lambda s: s.get("balance", 0) >= 0)
        t = m.begin()
        m.write(t, "balance", -5)
        with self.assertRaises(ConstraintViolationError):
            m.commit(t)
        self.assertEqual(t.state, TxnState.ABORTED)
        self.assertEqual(m.dump()["balance"], 100)
        t2 = m.begin()
        m.write(t2, "balance", 50)
        m.commit(t2)
        self.assertEqual(m.dump()["balance"], 50)

    def test_write_conflict_at_write_time(self):
        m = TransactionManager({"x": 1}, use_locking=False)
        t1, t2 = m.begin(RR), m.begin(RR)
        m.write(t1, "x", 2)
        m.commit(t1)
        with self.assertRaises(WriteConflictError):
            m.write(t2, "x", 3)
        self.assertEqual(t2.state, TxnState.ABORTED)
        self.assertEqual(m.dump()["x"], 2)

    def test_write_conflict_at_commit_time(self):
        m = TransactionManager({"x": 1}, use_locking=False)
        t1, t2 = m.begin(RR), m.begin(RR)
        m.write(t2, "x", 3)  # buffered before t1 commits
        m.write(t1, "x", 2)
        m.commit(t1)
        with self.assertRaises(WriteConflictError):
            m.commit(t2)
        self.assertEqual(m.dump()["x"], 2)

    def test_read_committed_sees_new_commits_repeatable_does_not(self):
        m = TransactionManager({"x": 1}, use_locking=False)
        rc, rr = m.begin(RC), m.begin(RR)
        t = m.begin()
        m.write(t, "x", 2)
        m.commit(t)
        self.assertEqual(m.read(rc, "x"), 2)
        self.assertEqual(m.read(rr, "x"), 1)
        m.commit(rc)
        m.commit(rr)

    def test_serializable_phantom_validation(self):
        m = TransactionManager({"acct:a": 1}, use_locking=False)
        t = m.begin(SER)
        self.assertEqual(len(m.scan(t, "acct:")), 1)
        other = m.begin()
        m.write(other, "acct:b", 2)
        m.commit(other)
        m.write(t, "summary", 1)  # writes something else entirely
        with self.assertRaises(SerializationError):
            m.commit(t)
        self.assertEqual(t.state, TxnState.ABORTED)

    def test_serializable_readonly_never_aborts(self):
        m = TransactionManager({"x": 1}, use_locking=False)
        t = m.begin(SER)
        self.assertEqual(m.read(t, "x"), 1)
        other = m.begin()
        m.write(other, "x", 2)
        m.commit(other)
        m.commit(t)  # serialises at its snapshot

    def test_lock_reads_blocks_writer_until_commit(self):
        m = TransactionManager({"x": 1})
        reader = m.begin(RR, lock_reads=True)
        self.assertEqual(m.read(reader, "x"), 1)
        writer = m.begin(RC)
        wrote = threading.Event()

        def do_write():
            m.write(writer, "x", 2)
            wrote.set()

        thread, box = run_thread(do_write)
        self.assertTrue(wait_until(
            lambda: m.locks.queued("x") == [(writer.id, X)]))
        self.assertFalse(wrote.wait(0.1))
        m.commit(reader)  # strict 2PL: S lock held until here
        thread.join(5)
        self.assertTrue(wrote.is_set())
        self.assertNotIn("error", box)
        m.commit(writer)
        self.assertEqual(m.dump()["x"], 2)

    def test_manager_deadlock_victim_auto_aborts(self):
        m = TransactionManager({"a": 0, "b": 0})
        t1, t2 = m.begin(RC), m.begin(RC)
        m.write(t1, "a", 1)
        m.write(t2, "b", 2)
        barrier = threading.Barrier(2)
        outcomes = {}

        def cross(txn, key, value):
            barrier.wait(5)
            try:
                m.write(txn, key, value)
                outcomes[txn.id] = "wrote"
            except DeadlockError:
                outcomes[txn.id] = "victim"

        threads = [run_thread(lambda: cross(t1, "b", 10))[0],
                   run_thread(lambda: cross(t2, "a", 20))[0]]
        for thread in threads:
            thread.join(5)
            self.assertFalse(thread.is_alive())
        self.assertEqual(outcomes[t1.id], "wrote")
        self.assertEqual(outcomes[t2.id], "victim")
        self.assertEqual(t2.state, TxnState.ABORTED)
        self.assertEqual(m.stats["deadlocks"], 1)
        m.commit(t1)
        self.assertEqual(m.dump(), {"a": 1, "b": 10})

    def test_concurrent_increments_with_retry_exact_total(self):
        m = TransactionManager({"counter": 0})
        workers, per_worker = 4, 25

        def work():
            for _ in range(per_worker):
                while True:
                    t = m.begin(RR)
                    try:
                        m.update(t, "counter", lambda v: v + 1)
                        m.commit(t)
                        break
                    except (WriteConflictError, DeadlockError):
                        continue

        threads = [run_thread(work) for _ in range(workers)]
        for thread, box in threads:
            thread.join(10)
            self.assertFalse(thread.is_alive())
            self.assertNotIn("error", box)
        self.assertEqual(m.dump()["counter"], workers * per_worker)

    def test_active_and_oldest_snapshot(self):
        m = TransactionManager({"x": 1})
        self.assertIsNone(m.oldest_snapshot())
        t1 = m.begin()
        t2 = m.begin()
        m.write(t2, "x", 2)
        m.commit(t2)
        self.assertEqual([t.id for t in m.active_transactions()], [t1.id])
        self.assertEqual(m.oldest_snapshot(), t1.snapshot_ts)
        m.abort(t1)
        self.assertEqual(m.active_transactions(), [])


class TestIsolationDemos(unittest.TestCase):
    def test_dirty_read_only_at_read_uncommitted(self):
        self.assertTrue(iso.dirty_read(RU)["anomaly_present"])
        for level in (RC, RR, SER):
            result = iso.dirty_read(level)
            self.assertFalse(result["anomaly_present"], level)
            self.assertEqual(result["seen_during"], 1)

    def test_non_repeatable_read(self):
        self.assertTrue(iso.non_repeatable_read(RC)["anomaly_present"])
        self.assertFalse(iso.non_repeatable_read(RR)["anomaly_present"])
        self.assertFalse(iso.non_repeatable_read(SER)["anomaly_present"])

    def test_phantom(self):
        result = iso.phantom(RC)
        self.assertEqual((result["first_count"], result["second_count"]),
                         (2, 3))
        self.assertFalse(iso.phantom(RR)["anomaly_present"])
        self.assertFalse(iso.phantom(SER)["anomaly_present"])

    def test_lost_update(self):
        rc = iso.lost_update(RC)
        self.assertTrue(rc["anomaly_present"])
        self.assertEqual(rc["final"], 90)
        rr = iso.lost_update(RR)
        self.assertFalse(rr["anomaly_present"])
        self.assertTrue(rr["write_conflict"])
        self.assertEqual(rr["final"], 110)

    def test_write_skew_snapshot_isolation_not_serializable(self):
        rr = iso.write_skew(RR)
        self.assertTrue(rr["anomaly_present"])  # nobody on call
        ser = iso.write_skew(SER)
        self.assertFalse(ser["anomaly_present"])
        self.assertTrue(ser["serialization_failure"])

    def test_read_skew(self):
        self.assertEqual(iso.read_skew(RC)["sum"], 150)
        self.assertEqual(iso.read_skew(RR)["sum"], 100)

    def test_anomaly_matrix_exact(self):
        matrix = anomaly_matrix()
        expected = {
            #              RU     RC     RR     SER
            "dirty_read": [True, False, False, False],
            "non_repeatable_read": [True, True, False, False],
            "phantom": [True, True, False, False],
            "lost_update": [True, True, False, False],
            "write_skew": [True, True, True, False],
            "read_skew": [True, True, False, False],
        }
        levels = [lvl.value for lvl in IsolationLevel]
        for name, row in expected.items():
            self.assertEqual([matrix[name][lvl] for lvl in levels], row, name)


class TestWALRecovery(unittest.TestCase):
    def test_wal_records_begin_write_commit_with_images(self):
        m = TransactionManager({"x": 1})
        t = m.begin()
        m.write(t, "x", 2)
        m.commit(t)
        records = m.wal.records_for(t.id)
        self.assertEqual([r.type for r in records],
                         [RecordType.BEGIN, RecordType.WRITE,
                          RecordType.COMMIT])
        write = records[1]
        self.assertEqual((write.key, write.before, write.after), ("x", 1, 2))
        lsns = [r.lsn for r in m.wal.records()]
        self.assertEqual(lsns, sorted(lsns))
        self.assertEqual(len(set(lsns)), len(lsns))

    def test_hooks_fire_write_ahead_before_install(self):
        m = TransactionManager({"x": 1})
        seen_at_commit = []

        class Hook:
            def on_record(self, record):
                if record.type is RecordType.COMMIT:
                    seen_at_commit.append(m.dump()["x"])

        m.add_hook(Hook())
        t = m.begin()
        m.write(t, "x", 2)
        m.commit(t)
        # At COMMIT-record time the store still held the old value:
        # the log record genuinely precedes the state change.
        self.assertEqual(seen_at_commit, [1])
        self.assertEqual(m.dump()["x"], 2)

    def test_hook_failure_prevents_commit_ack(self):
        m = TransactionManager({"x": 1})

        class FailingHook:
            def on_record(self, record):
                if record.type is RecordType.COMMIT:
                    raise OSError("fsync failed")

        m.add_hook(FailingHook())
        t = m.begin()
        m.write(t, "x", 2)
        with self.assertRaises(OSError):
            m.commit(t)
        self.assertEqual(t.state, TxnState.ABORTED)
        self.assertEqual(m.dump()["x"], 1)  # never installed

    def test_recovery_redoes_committed_ignores_uncommitted(self):
        m = TransactionManager()
        t1 = m.begin()
        m.write(t1, "a", 1)
        m.commit(t1)
        t2 = m.begin()  # in flight at "crash": write buffered, no commit
        m.write(t2, "b", 2)
        # Simulate its WRITE reaching the log via a committed-then-crash
        # path is impossible; instead log manually as a real engine that
        # logs writes eagerly would.  Recovery must roll it back.
        m.wal.append(t2.id, RecordType.WRITE, key="b", before=None, after=2)
        store, report = simulate_crash_and_recover(m.wal)
        self.assertEqual(store.dump(), {"a": 1})
        self.assertEqual(report.redone, [t1.id])
        self.assertEqual(report.rolled_back, [t2.id])
        self.assertEqual(report.writes_replayed, 1)

    def test_recovery_aborted_not_reported_rolled_back(self):
        m = TransactionManager({"x": 1})
        t = m.begin()
        m.write(t, "x", 2)
        m.abort(t)
        store, report = recover(m.wal.records())
        self.assertEqual(store.dump(), {})  # seed data was not logged
        self.assertEqual(report.redone, [])
        self.assertEqual(report.rolled_back, [])

    def test_recovery_replays_deletes_and_order(self):
        m = TransactionManager()
        for key, value in (("x", 1), ("x", 2), ("y", 5)):
            t = m.begin()
            m.write(t, key, value)
            m.commit(t)
        t = m.begin()
        m.delete(t, "y")
        m.commit(t)
        store, report = simulate_crash_and_recover(m.wal)
        self.assertEqual(store.dump(), {"x": 2})
        self.assertEqual(len(report.redone), 4)
        self.assertEqual(report.writes_replayed, 4)

    def test_checkpoint_and_truncate(self):
        m = TransactionManager({"x": 1})
        t = m.begin()
        m.write(t, "x", 2)
        m.commit(t)
        result = m.checkpoint()
        self.assertGreater(result["lsn"], 0)
        types = [r.type for r in m.wal.records()]
        self.assertIn(RecordType.CHECKPOINT, types)
        dropped = m.wal.truncate_before_checkpoint()
        self.assertEqual(dropped, len(types))  # checkpoint was last
        self.assertEqual(len(m.wal), 0)

    def test_checkpoint_gcs_versions(self):
        m = TransactionManager({"x": 1})
        for value in (2, 3):
            t = m.begin()
            m.write(t, "x", value)
            m.commit(t)
        self.assertEqual(m.store.version_count(), 3)
        result = m.checkpoint()
        self.assertEqual(result["versions_dropped"], 2)
        self.assertEqual(m.dump(), {"x": 3})


if __name__ == "__main__":
    unittest.main()
