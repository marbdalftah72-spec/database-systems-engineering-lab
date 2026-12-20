"""Tests for oslab2: filesystem, deadlock, synchronization (45+)."""
import errno
import os
import sys
import threading

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from oslab2 import (FileSystem, FSError, ResourceAllocationGraph,
                    BankersAlgorithm, DeadlockDetector, ProcessInfo,
                    SimSemaphore, SimMutex, SimCondition, ProducerConsumerSim,
                    BoundedBuffer, DiningPhilosophersSim, dine_threaded,
                    ReadersWritersSim, RWLock)


@pytest.fixture
def fs():
    return FileSystem(total_blocks=256, block_size=64)


# ============================ filesystem ===================================
def test_create_write_read(fs):
    fs.create("/hello.txt", b"hello world")
    assert fs.read("/hello.txt") == b"hello world"
    assert fs.stat("/hello.txt").size == 11


def test_mkdir_and_nested(fs):
    fs.makedirs("/a/b/c")
    fs.create("/a/b/c/deep.txt", b"deep")
    assert fs.listdir("/a") == ["b"]
    assert fs.read("/a/b/c/deep.txt") == b"deep"


def test_create_existing_raises_eexist(fs):
    fs.create("/f")
    with pytest.raises(FSError) as e:
        fs.create("/f")
    assert e.value.errno == errno.EEXIST


def test_missing_raises_enoent(fs):
    with pytest.raises(FSError) as e:
        fs.read("/nope")
    assert e.value.errno == errno.ENOENT


def test_write_offset_and_append(fs):
    fs.create("/f", b"0123456789")
    fs.write("/f", b"XX", offset=3)
    assert fs.read("/f") == b"012XX56789"
    fs.append("/f", b"!")
    assert fs.read("/f") == b"012XX56789!"
    assert fs.read("/f", offset=3, length=2) == b"XX"


def test_sparse_write_zero_fills(fs):
    fs.create("/f", b"a")
    fs.write("/f", b"z", offset=200)
    data = fs.read("/f")
    assert len(data) == 201 and data[0:1] == b"a" and data[-1:] == b"z"
    assert data[1:200] == b"\x00" * 199


def test_large_file_uses_indirect_block(fs):
    payload = bytes(range(256)) * 20          # 5120 bytes = 80 blocks > 12 direct
    fs.create("/big", payload)
    assert fs.read("/big") == payload
    node = fs.resolve("/big")
    assert node.indirect is not None
    assert fs.stat("/big").blocks == 81       # 80 data + 1 indirect


def test_truncate_frees_blocks(fs):
    fs.create("/big", b"x" * 5000)
    used = fs.used_blocks
    fs.truncate("/big", 10)
    assert fs.read("/big") == b"x" * 10
    assert fs.used_blocks < used
    assert fs.resolve("/big").indirect is None
    assert fs.fsck().ok


def test_unlink_frees_blocks_and_inode(fs):
    fs.create("/f", b"x" * 500)
    before = fs.free_blocks
    ino = fs.stat("/f").ino
    fs.unlink("/f")
    assert not fs.exists("/f") and ino not in fs.inodes
    assert fs.free_blocks > before


def test_hard_link_shares_inode(fs):
    fs.create("/orig", b"shared")
    fs.link("/orig", "/alias")
    assert fs.stat("/orig").ino == fs.stat("/alias").ino
    assert fs.stat("/orig").link_count == 2
    fs.write("/alias", b"changed!", offset=0)
    assert fs.read("/orig") == b"changed!"


def test_hard_link_survives_unlink_of_original(fs):
    fs.create("/orig", b"data")
    fs.link("/orig", "/alias")
    fs.unlink("/orig")
    assert fs.read("/alias") == b"data"
    assert fs.stat("/alias").link_count == 1
    assert fs.fsck().ok


def test_hard_link_to_dir_forbidden(fs):
    fs.mkdir("/d")
    with pytest.raises(FSError) as e:
        fs.link("/d", "/d2")
    assert e.value.errno == errno.EPERM


def test_symlink_absolute_and_relative(fs):
    fs.makedirs("/a/b")
    fs.create("/a/b/target.txt", b"T")
    fs.symlink("/a/b/target.txt", "/abs_link")
    fs.symlink("b/target.txt", "/a/rel_link")
    assert fs.read("/abs_link") == b"T"
    assert fs.read("/a/rel_link") == b"T"
    assert fs.readlink("/abs_link") == "/a/b/target.txt"
    assert fs.lstat("/abs_link").kind == "symlink"
    assert fs.stat("/abs_link").kind == "file"


def test_symlink_to_dir_traversal(fs):
    fs.makedirs("/real/sub")
    fs.create("/real/sub/f", b"x")
    fs.symlink("/real", "/linkdir")
    assert fs.read("/linkdir/sub/f") == b"x"
    assert fs.listdir("/linkdir") == ["sub"]


def test_dangling_symlink(fs):
    fs.symlink("/gone", "/dangle")
    assert fs.exists("/dangle", follow=False)
    assert not fs.exists("/dangle")
    with pytest.raises(FSError) as e:
        fs.read("/dangle")
    assert e.value.errno == errno.ENOENT


def test_symlink_loop_eloop(fs):
    fs.symlink("/b", "/a")
    fs.symlink("/a", "/b")
    with pytest.raises(FSError) as e:
        fs.read("/a")
    assert e.value.errno == errno.ELOOP


def test_dot_and_dotdot_resolution(fs):
    fs.makedirs("/a/b")
    fs.create("/a/f.txt", b"f")
    assert fs.read("/a/b/../f.txt") == b"f"
    assert fs.read("/a/./f.txt") == b"f"
    assert fs.stat("/a/b/..").ino == fs.stat("/a").ino
    assert fs.stat("/..").ino == fs.stat("/").ino


def test_rmdir_rules(fs):
    fs.mkdir("/d")
    fs.create("/d/f")
    with pytest.raises(FSError) as e:
        fs.rmdir("/d")
    assert e.value.errno == errno.ENOTEMPTY
    fs.unlink("/d/f")
    fs.rmdir("/d")
    assert not fs.exists("/d")
    with pytest.raises(FSError):
        fs.rmdir("/")


def test_unlink_dir_rejected(fs):
    fs.mkdir("/d")
    with pytest.raises(FSError) as e:
        fs.unlink("/d")
    assert e.value.errno == errno.EISDIR


def test_rename_file_and_dir(fs):
    fs.makedirs("/a/b")
    fs.create("/a/b/f", b"data")
    fs.rename("/a/b/f", "/a/g")
    assert fs.read("/a/g") == b"data" and not fs.exists("/a/b/f")
    fs.mkdir("/dest")
    fs.rename("/a", "/dest/moved")
    assert fs.read("/dest/moved/g") == b"data"
    assert fs.stat("/dest/moved/..").ino == fs.stat("/dest").ino
    assert fs.fsck().ok


def test_rename_into_own_subtree_rejected(fs):
    fs.makedirs("/a/b")
    with pytest.raises(FSError):
        fs.rename("/a", "/a/b/c")


def test_rename_overwrites_file(fs):
    fs.create("/src", b"new")
    fs.create("/dst", b"old-content")
    fs.rename("/src", "/dst")
    assert fs.read("/dst") == b"new"
    assert fs.fsck().ok


def test_enospc_and_atomic_rollback():
    small = FileSystem(total_blocks=16, block_size=64)
    with pytest.raises(FSError) as e:
        small.create("/huge", b"x" * (64 * 100))
    assert e.value.errno == errno.ENOSPC
    # Transaction rolled back: no partial file, no leaked blocks.
    assert not small.exists("/huge")
    assert small.fsck().ok


def test_bitmap_accounting(fs):
    free0 = fs.free_blocks
    fs.create("/f", b"x" * 64)               # exactly 1 block
    assert fs.free_blocks == free0 - 1
    fs.create("/g", b"x" * 65)               # 2 blocks
    assert fs.free_blocks == free0 - 3
    info = fs.df()
    assert info["used"] + info["free"] == info["total_blocks"]


def test_walk_and_tree(fs):
    fs.makedirs("/a/b")
    fs.create("/a/f1")
    fs.create("/a/b/f2")
    seen = {p: (d, f) for p, d, f in fs.walk("/")}
    assert seen["/"] == (["a"], [])
    assert seen["/a"] == (["b"], ["f1"])
    tree = fs.tree("/")
    assert "f2" in tree and "├──" in tree or "└──" in tree


def test_chmod_and_stat(fs):
    fs.create("/f", b"x")
    fs.chmod("/f", 0o600)
    st = fs.stat("/f")
    assert st.mode == 0o600 and st.link_count == 1 and st.kind == "file"


# -- journaling --------------------------------------------------------------
def test_journal_recovery_replays_committed(fs):
    fs.create("/before", b"1")
    fs.checkpoint()
    fs.create("/after", b"2")                # committed, in journal only
    fs.write("/before", b"changed")
    result = fs.crash_and_recover()
    assert result["replayed"] >= 2
    assert fs.read("/after") == b"2"
    assert fs.read("/before") == b"changed"
    assert fs.fsck().ok


def test_uncommitted_transaction_lost_on_crash(fs):
    fs.create("/stable", b"s")
    fs.checkpoint()
    fs.begin()
    fs.create("/volatile", b"v")             # inside explicit txn, no commit
    fs.crash()
    fs.recover()
    assert fs.exists("/stable")
    assert not fs.exists("/volatile")


def test_abort_rolls_back(fs):
    fs.create("/f", b"orig")
    fs.begin()
    fs.write("/f", b"modified!!")
    fs.create("/temp", b"t")
    fs.abort()
    assert fs.read("/f") == b"orig"
    assert not fs.exists("/temp")
    assert fs.fsck().ok


def test_checkpoint_clears_journal(fs):
    fs.create("/f")
    assert len(fs.journal) >= 1
    n = fs.checkpoint()
    assert n >= 1 and fs.journal == []
    fs.crash()
    assert fs.exists("/f")                   # durable without journal


# -- fsck ---------------------------------------------------------------------
def test_fsck_clean(fs):
    fs.makedirs("/a/b")
    fs.create("/a/f", b"data")
    fs.link("/a/f", "/a/b/g")
    fs.symlink("/a/f", "/s")
    report = fs.fsck()
    assert report.ok, str(report)


def test_fsck_detects_and_repairs_bitmap_leak(fs):
    fs.create("/f", b"x")
    leaked = fs.alloc_block()                # allocated, owned by nobody
    report = fs.fsck()
    assert not report.ok
    assert any("leak" in e for e in report.errors)
    fixed = fs.fsck(repair=True)
    assert fixed.repaired
    assert fs.fsck().ok
    assert fs.bitmap[leaked] == 0


def test_fsck_detects_link_count_and_dangling(fs):
    fs.create("/f", b"x")
    fs.resolve("/f").link_count = 7          # corrupt
    root = fs.resolve("/")
    root.entries["ghost"] = 99999            # dangling entry
    report = fs.fsck()
    assert any("link_count" in e for e in report.errors)
    assert any("dangling" in e for e in report.errors)
    fs.fsck(repair=True)
    assert fs.fsck().ok
    assert fs.stat("/f").link_count == 1


def test_fsck_detects_orphan_and_double_owned_block(fs):
    fs.create("/f", b"x" * 100)
    fs.create("/g", b"y" * 100)
    # Double-own: point g's first block at f's first block.
    fs.resolve("/g").blocks[0] = fs.resolve("/f").blocks[0]
    report = fs.fsck()
    assert any("owned by both" in e for e in report.errors)

    fs2 = FileSystem(total_blocks=64, block_size=64)
    fs2.create("/f", b"x")
    del fs2.resolve("/").entries["f"]        # orphan the inode
    report2 = fs2.fsck()
    assert any("orphan" in e for e in report2.errors)
    fs2.fsck(repair=True)
    assert fs2.fsck().ok


# ============================ deadlock =====================================
def _classic_rag():
    rag = ResourceAllocationGraph()
    for r in ("R1", "R2"):
        rag.add_resource(r, 1)
    assert rag.assign("P1", "R1")
    assert rag.assign("P2", "R2")
    rag.request("P1", "R2")
    rag.request("P2", "R1")
    return rag


def test_rag_cycle_is_deadlock():
    rag = _classic_rag()
    assert rag.is_deadlocked()
    assert rag.deadlocked() == {"P1", "P2"}
    assert rag.find_cycles() == [["P1", "P2"]]


def test_rag_no_cycle_no_deadlock():
    rag = ResourceAllocationGraph()
    rag.add_resource("R1", 1)
    rag.assign("P1", "R1")
    rag.request("P2", "R1")                  # P2 waits, P1 runs: no cycle
    assert not rag.is_deadlocked()
    assert rag.wait_for_graph() == {"P1": set(), "P2": {"P1"}}


def test_rag_assign_blocks_when_exhausted():
    rag = ResourceAllocationGraph()
    rag.add_resource("printer", 2)
    assert rag.assign("P1", "printer")
    assert rag.assign("P2", "printer")
    assert not rag.assign("P3", "printer")   # becomes a request edge
    assert rag.available("printer") == 0
    rag.release("P1", "printer")
    assert rag.available("printer") == 1


def test_rag_multi_instance_cycle_not_sufficient():
    # Cycle in wait-for graph, but a third instance holder can finish.
    rag = ResourceAllocationGraph()
    rag.add_resource("R", 2)
    rag.assign("P1", "R")
    rag.assign("P2", "R")
    rag.request("P1", "R")
    rag.request("P2", "R")
    det = DeadlockDetector.from_rag(rag)
    assert det.detect() == {"P1", "P2"}      # both truly stuck here
    rag2 = ResourceAllocationGraph()
    rag2.add_resource("R", 2)
    rag2.assign("P1", "R")
    rag2.assign("P3", "R")                   # P3 not waiting -> will release
    rag2.request("P1", "R")
    assert DeadlockDetector.from_rag(rag2).detect() == set()


def _silberschatz_banker():
    # Textbook example: 5 processes, resources A=10 B=5 C=7.
    return BankersAlgorithm(
        available=[3, 3, 2],
        maximum=[[7, 5, 3], [3, 2, 2], [9, 0, 2], [2, 2, 2], [4, 3, 3]],
        allocation=[[0, 1, 0], [2, 0, 0], [3, 0, 2], [2, 1, 1], [0, 0, 2]])


def test_banker_need_matrix():
    b = _silberschatz_banker()
    assert b.need[0] == [7, 4, 3]
    assert b.need[2] == [6, 0, 0]


def test_banker_safe_state_sequence():
    safe, seq = _silberschatz_banker().is_safe()
    assert safe and sorted(seq) == list(range(5))


def test_banker_grants_safe_request():
    b = _silberschatz_banker()
    granted, _ = b.request(1, [1, 0, 2])     # textbook: P1 request granted
    assert granted
    assert b.state.available == [2, 3, 0]
    assert b.state.allocation[1] == [3, 0, 2]


def test_banker_denies_unsafe_request_and_rolls_back():
    b = _silberschatz_banker()
    assert b.request(1, [1, 0, 2])[0]
    granted, why = b.request(0, [0, 2, 0])   # textbook: unsafe -> wait
    assert not granted and "unsafe" in why
    assert b.state.available == [2, 3, 0]    # unchanged (rolled back)
    assert b.state.allocation[0] == [0, 1, 0]


def test_banker_denies_over_claim_and_unavailable():
    b = _silberschatz_banker()
    granted, why = b.request(0, [8, 0, 0])
    assert not granted and "exceeds" in why
    granted, why = b.request(2, [6, 0, 0])   # within claim, not available
    assert not granted and "not available" in why


def test_banker_unsafe_initial_state():
    b = BankersAlgorithm(available=[0], maximum=[[2], [2]], allocation=[[1], [1]])
    safe, seq = b.is_safe()
    assert not safe and seq == []


def test_banker_release_and_finish():
    b = _silberschatz_banker()
    b.finish_process(1)
    assert b.state.available == [5, 3, 2]
    assert b.need[1] == [0, 0, 0]


def test_detection_multiple_instances():
    # Silberschatz detection example: P1..P4 deadlocked, P0 not.
    det = DeadlockDetector(
        available=[0, 0, 0],
        processes=[
            ProcessInfo("P0", [0, 1, 0], [0, 0, 0]),
            ProcessInfo("P1", [2, 0, 0], [2, 0, 2]),
            ProcessInfo("P2", [3, 0, 3], [0, 0, 1]),
            ProcessInfo("P3", [2, 1, 1], [1, 0, 0]),
            ProcessInfo("P4", [0, 0, 2], [0, 0, 2]),
        ])
    # P0 can finish (request 0) freeing [0,1,0]; still nobody else can run.
    assert det.detect() == {"P1", "P2", "P3", "P4"}


def test_detection_no_deadlock():
    det = DeadlockDetector(
        available=[1, 1],
        processes=[ProcessInfo("P0", [1, 0], [0, 1]),
                   ProcessInfo("P1", [0, 1], [0, 0])])
    assert det.detect() == set()


def test_recovery_min_cost_victim():
    det = DeadlockDetector(
        available=[0, 0],
        processes=[ProcessInfo("P1", [1, 0], [0, 1], cost=10),
                   ProcessInfo("P2", [0, 1], [1, 0], cost=1)])
    assert det.detect() == {"P1", "P2"}
    victims = det.recover(policy="min_cost")
    assert victims == ["P2"]                 # cheapest victim breaks cycle
    assert det.detect() == set()


def test_recovery_policies():
    def make():
        return DeadlockDetector(
            available=[0, 0],
            processes=[ProcessInfo("P1", [1, 0], [0, 1], cost=5, start_time=1),
                       ProcessInfo("P2", [0, 1], [1, 0], cost=5, start_time=9)])
    assert make().recover("youngest") == ["P2"]
    assert make().recover("fewest_resources") in (["P1"], ["P2"])
    with pytest.raises(ValueError):
        make().recover("bogus")


# ============================ synchronization ==============================
def test_semaphore_blocks_and_wakes_fifo():
    sem = SimSemaphore(1)
    assert sem.acquire("A")
    assert not sem.acquire("B")
    assert not sem.acquire("C")
    assert sem.release("A") == "B"           # FIFO wakeup
    assert sem.value == 0
    assert sem.release("B") == "C"
    assert sem.release("C") is None
    assert sem.value == 1


def test_semaphore_counting_and_no_barging():
    sem = SimSemaphore(2)
    assert sem.acquire("A") and sem.acquire("B")
    assert not sem.acquire("C")
    assert not sem.try_acquire("D")          # queued waiter: no barging
    assert sem.release("A") == "C"


def test_mutex_ownership():
    m = SimMutex()
    assert m.acquire("A")
    assert not m.acquire("B")
    with pytest.raises(RuntimeError):
        m.acquire("A")                       # non-reentrant
    with pytest.raises(RuntimeError):
        m.release("B")                       # not the owner
    assert m.release("A") == "B"
    assert m.owner == "B"
    assert m.release("B") is None and not m.locked


def test_condition_wait_signal_broadcast():
    m = SimMutex()
    cond = SimCondition(m)
    assert cond.signal() is None             # lost signal: nobody waiting
    assert m.acquire("consumer")
    cond.wait("consumer")                    # releases mutex, blocks
    assert not m.locked
    assert m.acquire("producer")
    assert cond.signal() == "consumer"       # joins mutex queue
    assert m.release("producer") == "consumer"
    assert m.owner == "consumer"


def test_condition_broadcast_wakes_all():
    m = SimMutex()
    cond = SimCondition(m)
    for actor in ("W1", "W2"):
        assert m.acquire(actor)
        cond.wait(actor)
    assert m.acquire("boss")
    assert cond.broadcast() == ["W1", "W2"]
    assert m.release("boss") == "W1"


def test_producer_consumer_sim_blocks_at_bounds():
    pc = ProducerConsumerSim(capacity=2)
    assert pc.consume("C1") is None          # empty: blocks
    assert pc.produce("P1", "a")             # wakes C1, item delivered
    assert pc.delivered["C1"] == ["a"]
    assert pc.produce("P1", "b")
    assert pc.produce("P1", "c")             # buffer now full
    assert not pc.produce("P1", "d")         # full: blocks (pending)
    assert pc.consume("C2") == "b"           # FIFO; pending "d" auto-produced
    assert list(pc.buffer) == ["c", "d"]
    assert pc.consume("C2") == "c"
    assert pc.consume("C2") == "d"
    assert pc.consume("C2") is None
    assert pc.empty.value == 2 and pc.full.value == 0


def test_bounded_buffer_threaded():
    buf = BoundedBuffer(capacity=4)
    produced = list(range(200))
    consumed = []

    def producer():
        for i in produced:
            buf.put(i)
        buf.close()

    def consumer():
        while True:
            try:
                consumed.append(buf.get())
            except StopIteration:
                return

    threads = [threading.Thread(target=producer),
               threading.Thread(target=consumer),
               threading.Thread(target=consumer)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert sorted(consumed) == produced
    assert buf.max_occupancy <= 4


def test_dining_naive_deadlocks():
    sim = DiningPhilosophersSim(5, strategy="naive")
    # Everyone grabs their left fork before anyone reaches for the right.
    for p in range(5):
        sim.step(p)
    assert sim.is_deadlocked()
    assert all(len(h) == 1 for h in sim.held)


def test_dining_hierarchy_no_deadlock_all_eat():
    sim = DiningPhilosophersSim(5, strategy="hierarchy")
    result = sim.run(rounds=60)
    assert not result["deadlocked"]
    assert all(m >= 3 for m in result["meals"]), result


def test_dining_waiter_no_deadlock_all_eat():
    sim = DiningPhilosophersSim(5, strategy="waiter")
    result = sim.run(rounds=80)
    assert not result["deadlocked"]
    assert all(m >= 3 for m in result["meals"]), result


def test_dining_threaded_hierarchy():
    meals = dine_threaded(n=5, meals_each=30, timeout=10)
    assert meals == [30] * 5


def test_readers_writers_reader_pref_starves_writer():
    rw = ReadersWritersSim("reader_pref")
    assert rw.acquire_read("R1")
    assert not rw.acquire_write("W1")        # writer waits
    assert rw.acquire_read("R2")             # new reader barges in: starvation
    assert rw.release("R1") == []            # R2 still reading
    assert rw.release("R2") == ["W1"]


def test_readers_writers_writer_pref_blocks_new_readers():
    rw = ReadersWritersSim("writer_pref")
    assert rw.acquire_read("R1")
    assert not rw.acquire_write("W1")
    assert not rw.acquire_read("R2")         # queued behind writer
    assert rw.release("R1") == ["W1"]
    assert rw.release("W1") == ["R2"]


def test_readers_writers_fair_fifo():
    rw = ReadersWritersSim("fair")
    assert rw.acquire_write("W1")
    assert not rw.acquire_read("R1")
    assert not rw.acquire_write("W2")
    assert not rw.acquire_read("R2")
    # W1 done -> R1 (front) granted; W2 ahead of R2, so R2 still waits.
    assert rw.release("W1") == ["R1"]
    assert rw.release("R1") == ["W2"]
    assert rw.release("W2") == ["R2"]


def test_readers_writers_exclusion_invariant():
    rw = ReadersWritersSim("fair")
    assert rw.acquire_read("R1") and rw.acquire_read("R2")
    assert not rw.acquire_write("W1")
    assert rw.active_writer is None
    rw.release("R1")
    assert rw.active_writer is None          # R2 still active
    rw.release("R2")
    assert rw.active_writer == "W1"
    assert not rw.acquire_read("R3")


def test_rwlock_threaded_exclusion():
    lock = RWLock()
    counter = {"value": 0}
    errors = []

    def writer():
        for _ in range(200):
            with lock.write_lock():
                v = counter["value"]
                counter["value"] = v + 1

    def reader():
        for _ in range(200):
            with lock.read_lock():
                if not (0 <= counter["value"] <= 400):
                    errors.append(counter["value"])

    threads = ([threading.Thread(target=writer) for _ in range(2)] +
               [threading.Thread(target=reader) for _ in range(4)])
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert counter["value"] == 400
    assert errors == []
    assert lock.writer_violations == 0
