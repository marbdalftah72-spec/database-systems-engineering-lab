"""Tests for the storage engine (part 1/8). Run: python -m pytest tests/
or: python -m unittest discover -s tests -v   (from 05_database_os/)"""
import os
import random
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from storage import (PAGE_SIZE, WAL, BPlusTree, BufferPool,
                     BufferPoolFullError, HeapFile, InvalidPageError,
                     PageFullError, PageManager, SlottedPage)


class TmpDirTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = self._tmp.name

    def tearDown(self):
        self._tmp.cleanup()

    def path(self, name):
        return os.path.join(self.dir, name)


class TestSlottedPage(unittest.TestCase):
    def test_insert_and_get(self):
        p = SlottedPage(7)
        s = p.insert(b"hello")
        self.assertEqual(p.get(s), b"hello")
        self.assertEqual(len(p), 1)

    def test_multiple_records_slot_order(self):
        p = SlottedPage(1)
        ids = [p.insert(x) for x in (b"a", b"bb", b"ccc")]
        self.assertEqual(ids, [0, 1, 2])
        self.assertEqual([r for _, r in p.items()], [b"a", b"bb", b"ccc"])

    def test_delete_and_missing(self):
        p = SlottedPage(1)
        s = p.insert(b"x")
        self.assertTrue(p.delete(s))
        self.assertIsNone(p.get(s))
        self.assertFalse(p.delete(s))
        self.assertIsNone(p.get(99))
        self.assertEqual(len(p), 0)

    def test_deleted_slot_reused(self):
        p = SlottedPage(1)
        a, b = p.insert(b"a"), p.insert(b"b")
        p.delete(a)
        self.assertEqual(p.insert(b"c"), a)
        self.assertEqual(p.get(b), b"b")

    def test_free_space_shrinks(self):
        p = SlottedPage(1)
        before = p.free_space()
        p.insert(b"1234567890")
        self.assertEqual(before - p.free_space(), 10 + 4)  # record + slot

    def test_page_full_returns_none(self):
        p = SlottedPage(1)
        big = b"z" * 3000
        self.assertIsNotNone(p.insert(big))
        self.assertIsNone(p.insert(big))       # second copy cannot fit
        self.assertEqual(len(p), 1)

    def test_oversized_record_raises(self):
        with self.assertRaises(PageFullError):
            SlottedPage(1).insert(b"z" * PAGE_SIZE)

    def test_update_shrink_and_grow(self):
        p = SlottedPage(1)
        s = p.insert(b"hello world")
        self.assertTrue(p.update(s, b"hi"))
        self.assertEqual(p.get(s), b"hi")
        self.assertTrue(p.update(s, b"x" * 500))
        self.assertEqual(p.get(s), b"x" * 500)

    def test_update_missing_slot(self):
        self.assertFalse(SlottedPage(1).update(3, b"x"))

    def test_compact_reclaims_deleted_space(self):
        p = SlottedPage(1)
        ids = [p.insert(b"y" * 1000) for _ in range(3)]
        p.delete(ids[0]); p.delete(ids[1])
        self.assertIsNone(p.insert(b"y" * 3000))   # fragmented
        p.compact()
        self.assertIsNotNone(p.insert(b"y" * 3000))
        self.assertEqual(p.get(ids[2]), b"y" * 1000)

    def test_roundtrip_bytes(self):
        p = SlottedPage(42)
        p.insert(b"one"); p.insert(b"two")
        q = SlottedPage.from_bytes(42, p.to_bytes())
        self.assertEqual([r for _, r in q.items()], [b"one", b"two"])
        self.assertEqual(len(q.to_bytes()), PAGE_SIZE)

    def test_empty_record(self):
        p = SlottedPage(1)
        s = p.insert(b"")
        self.assertEqual(p.get(s), b"")


class TestPageManager(TmpDirTest):
    def test_allocate_read_write(self):
        with PageManager(self.path("db")) as pm:
            pid = pm.allocate_page()
            self.assertEqual(pid, 1)               # page 0 is metadata
            data = bytearray(PAGE_SIZE); data[:3] = b"abc"
            pm.write_page(pid, data)
            self.assertEqual(pm.read_page(pid)[:3], b"abc")

    def test_persistence_across_reopen(self):
        path = self.path("db")
        with PageManager(path) as pm:
            pid = pm.allocate_page()
            pm.write_page(pid, b"\x01" * PAGE_SIZE)
        with PageManager(path) as pm:
            self.assertTrue(pm.is_allocated(pid))
            self.assertEqual(pm.read_page(pid)[0], 1)

    def test_freed_page_reused(self):
        with PageManager(self.path("db")) as pm:
            a, b = pm.allocate_page(), pm.allocate_page()
            pm.deallocate_page(a)
            self.assertEqual(pm.allocate_page(), a)
            self.assertTrue(pm.is_allocated(b))

    def test_free_list_persists(self):
        path = self.path("db")
        with PageManager(path) as pm:
            a = pm.allocate_page(); pm.allocate_page()
            pm.deallocate_page(a)
        with PageManager(path) as pm:
            self.assertEqual(pm.allocate_page(), a)

    def test_invalid_page_raises(self):
        with PageManager(self.path("db")) as pm:
            with self.assertRaises(InvalidPageError):
                pm.read_page(99)
            with self.assertRaises(InvalidPageError):
                pm.deallocate_page(99)

    def test_wrong_size_write_raises(self):
        with PageManager(self.path("db")) as pm:
            pid = pm.allocate_page()
            with self.assertRaises(ValueError):
                pm.write_page(pid, b"short")

    def test_bad_magic_rejected(self):
        path = self.path("junk")
        with open(path, "wb") as f:
            f.write(b"x" * PAGE_SIZE)
        with self.assertRaises(InvalidPageError):
            PageManager(path)


class TestBufferPool(TmpDirTest):
    def setUp(self):
        super().setUp()
        self.disk = PageManager(self.path("db"))

    def tearDown(self):
        self.disk.close()
        super().tearDown()

    def test_fetch_pins_and_unpin(self):
        pool = BufferPool(self.disk, capacity=2)
        frame = pool.new_page()
        pid = frame.page_id
        self.assertEqual(pool.pin_count(pid), 1)
        self.assertTrue(pool.unpin_page(pid))
        self.assertEqual(pool.pin_count(pid), 0)
        self.assertFalse(pool.unpin_page(pid))     # already unpinned

    def test_cache_hit(self):
        pool = BufferPool(self.disk, capacity=4)
        pid = pool.new_page().page_id
        pool.unpin_page(pid)
        pool.fetch_page(pid); pool.unpin_page(pid)
        self.assertEqual(pool.hits, 1)

    def test_lru_eviction_order(self):
        pool = BufferPool(self.disk, capacity=2)
        a = pool.new_page().page_id; pool.unpin_page(a)
        b = pool.new_page().page_id; pool.unpin_page(b)
        pool.fetch_page(a); pool.unpin_page(a)     # a now most-recent
        c = pool.new_page().page_id; pool.unpin_page(c)
        self.assertIn(a, pool)
        self.assertNotIn(b, pool)                  # b was LRU
        self.assertIn(c, pool)
        self.assertEqual(pool.evictions, 1)

    def test_dirty_page_written_back_on_eviction(self):
        pool = BufferPool(self.disk, capacity=1)
        frame = pool.new_page()
        pid = frame.page_id
        frame.data[:5] = b"dirty"
        pool.unpin_page(pid, dirty=True)
        other = pool.new_page()                    # evicts pid
        pool.unpin_page(other.page_id)
        self.assertEqual(self.disk.read_page(pid)[:5], b"dirty")
        self.assertGreaterEqual(pool.writebacks, 1)

    def test_clean_eviction_no_writeback(self):
        pool = BufferPool(self.disk, capacity=1)
        a = pool.new_page().page_id; pool.unpin_page(a)
        pool.new_page()
        self.assertEqual(pool.writebacks, 0)

    def test_all_pinned_raises(self):
        pool = BufferPool(self.disk, capacity=1)
        pool.new_page()                            # stays pinned
        with self.assertRaises(BufferPoolFullError):
            pool.new_page()

    def test_flush_all_persists(self):
        pool = BufferPool(self.disk, capacity=4)
        frame = pool.new_page()
        frame.data[0] = 9
        pool.unpin_page(frame.page_id, dirty=True)
        pool.flush_all()
        self.assertFalse(pool.is_dirty(frame.page_id))
        self.assertEqual(self.disk.read_page(frame.page_id)[0], 9)

    def test_delete_page(self):
        pool = BufferPool(self.disk, capacity=4)
        pid = pool.new_page().page_id
        self.assertFalse(pool.delete_page(pid))    # pinned
        pool.unpin_page(pid)
        self.assertTrue(pool.delete_page(pid))
        self.assertFalse(self.disk.is_allocated(pid))

    def test_invalid_capacity(self):
        with self.assertRaises(ValueError):
            BufferPool(self.disk, capacity=0)


class TestBPlusTree(unittest.TestCase):
    def test_insert_search(self):
        t = BPlusTree(order=4)
        self.assertTrue(t.insert(10, "ten"))
        self.assertEqual(t.search(10), "ten")
        self.assertIsNone(t.search(11))
        self.assertIn(10, t)
        self.assertEqual(len(t), 1)

    def test_duplicate_insert_replaces(self):
        t = BPlusTree(order=4)
        t.insert(1, "a")
        self.assertFalse(t.insert(1, "b"))
        self.assertEqual(t.search(1), "b")
        self.assertEqual(len(t), 1)

    def test_splits_and_height(self):
        t = BPlusTree(order=4)
        for i in range(100):
            t.insert(i, i * 10)
        self.assertGreater(t.height, 2)
        self.assertTrue(t.validate())
        self.assertEqual([t.search(i) for i in range(100)],
                         [i * 10 for i in range(100)])

    def test_reverse_and_random_insert(self):
        rng = random.Random(42)
        keys = list(range(500)); rng.shuffle(keys)
        t = BPlusTree(order=8)
        for k in keys:
            t.insert(k, str(k))
        self.assertTrue(t.validate())
        self.assertEqual(list(t.keys()), list(range(500)))

    def test_range_scan_bounds(self):
        t = BPlusTree(order=4)
        for i in range(20):
            t.insert(i, i)
        self.assertEqual([k for k, _ in t.range_scan(5, 9)], [5, 6, 7, 8, 9])
        self.assertEqual([k for k, _ in t.range_scan(5, 9, include_hi=False)],
                         [5, 6, 7, 8])
        self.assertEqual([k for k, _ in t.range_scan(hi=2)], [0, 1, 2])
        self.assertEqual([k for k, _ in t.range_scan(lo=18)], [18, 19])
        self.assertEqual(list(t.range_scan(50, 60)), [])

    def test_delete_leaf(self):
        t = BPlusTree(order=4)
        for i in range(10):
            t.insert(i, i)
        self.assertTrue(t.delete(5))
        self.assertIsNone(t.search(5))
        self.assertFalse(t.delete(5))
        self.assertTrue(t.validate())

    def test_delete_all_merges_and_collapses(self):
        t = BPlusTree(order=4)
        for i in range(200):
            t.insert(i, i)
        for i in range(200):
            self.assertTrue(t.delete(i), i)
            t.validate()
        self.assertEqual(len(t), 0)
        self.assertEqual(t.height, 1)
        self.assertEqual(list(t.items()), [])

    def test_random_insert_delete_against_dict(self):
        rng = random.Random(7)
        t, ref = BPlusTree(order=6), {}
        for _ in range(3000):
            k = rng.randrange(300)
            if rng.random() < 0.55:
                t.insert(k, k * 2); ref[k] = k * 2
            else:
                self.assertEqual(t.delete(k), k in ref)
                ref.pop(k, None)
        t.validate()
        self.assertEqual(dict(t.items()), ref)
        self.assertEqual(len(t), len(ref))

    def test_odd_orders_random_against_dict(self):
        # Regression: internal-node minimum differs from leaf minimum
        # for odd orders; splits/merges must respect both.
        for order in (3, 5):
            rng = random.Random(order)
            t, ref = BPlusTree(order=order), {}
            for _ in range(2000):
                k = rng.randrange(300)
                if rng.random() < 0.5:
                    t.insert(k, k); ref[k] = k
                else:
                    self.assertEqual(t.delete(k), k in ref)
                    ref.pop(k, None)
            t.validate()
            self.assertEqual(dict(t.items()), ref)

    def test_string_keys(self):
        t = BPlusTree(order=4)
        for w in ["pear", "apple", "kiwi", "banana", "fig", "plum"]:
            t.insert(w, len(w))
        self.assertEqual(list(t.keys()),
                         ["apple", "banana", "fig", "kiwi", "pear", "plum"])
        self.assertEqual(t.search("kiwi"), 4)

    def test_delete_first_key_updates_separators(self):
        t = BPlusTree(order=4)
        for i in range(50):
            t.insert(i, i)
        for i in range(0, 50, 2):
            t.delete(i)
        t.validate()
        self.assertEqual(list(t.keys()), list(range(1, 50, 2)))

    def test_save_and_load(self):
        t = BPlusTree(order=4)
        for i in range(50):
            t.insert(i, f"v{i}")
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "tree.pkl")
            t.save(path)
            loaded = BPlusTree.load(path)
        self.assertEqual(dict(loaded.items()), dict(t.items()))
        self.assertEqual(loaded.order, 4)
        loaded.validate()

    def test_invalid_order(self):
        with self.assertRaises(ValueError):
            BPlusTree(order=2)


class TestWAL(TmpDirTest):
    def test_append_and_read(self):
        with WAL(self.path("wal")) as wal:
            wal.begin(1)
            wal.log_put(1, "a", None, b"1")
            wal.commit(1)
            records = wal.read_all()
        self.assertEqual([r.type for r in records], ["BEGIN", "PUT", "COMMIT"])
        self.assertEqual([r.lsn for r in records], [1, 2, 3])
        self.assertEqual(records[1].after, b"1")

    def test_lsn_continues_across_reopen(self):
        path = self.path("wal")
        with WAL(path) as wal:
            wal.begin(1)
        with WAL(path) as wal:
            self.assertEqual(wal.commit(1), 2)

    def test_recovery_redo_committed(self):
        with WAL(self.path("wal")) as wal:
            wal.begin(1); wal.log_put(1, "a", None, b"1"); wal.commit(1)
            self.assertEqual(wal.recover(), {"a": b"1"})

    def test_recovery_undo_uncommitted(self):
        with WAL(self.path("wal")) as wal:
            wal.begin(1); wal.log_put(1, "a", b"old", b"new")
            # crash before commit: undo restores the before-image
            self.assertEqual(wal.recover({"a": b"new"}), {"a": b"old"})

    def test_recovery_undo_insert_removes_key(self):
        with WAL(self.path("wal")) as wal:
            wal.begin(1); wal.log_put(1, "a", None, b"1")
            self.assertEqual(wal.recover(), {})

    def test_recovery_mixed_txns(self):
        with WAL(self.path("wal")) as wal:
            wal.begin(1); wal.log_put(1, "a", None, b"1"); wal.commit(1)
            wal.begin(2); wal.log_put(2, "b", None, b"2")   # loser
            wal.begin(3); wal.log_delete(3, "a", b"1"); wal.commit(3)
            state, report = wal.recover_with_report()
        self.assertEqual(state, {})
        self.assertEqual(report["committed"], [1, 3])
        self.assertEqual(report["losers"], [2])
        self.assertEqual(report["undo"], 1)

    def test_aborted_txn_undone(self):
        with WAL(self.path("wal")) as wal:
            wal.begin(1); wal.log_put(1, "a", None, b"1"); wal.abort(1)
            self.assertEqual(wal.recover(), {})

    def test_torn_tail_ignored(self):
        path = self.path("wal")
        with WAL(path) as wal:
            wal.begin(1); wal.log_put(1, "a", None, b"1"); wal.commit(1)
        with open(path, "ab") as f:                # crash mid-append
            f.write(b"\x40\x00\x00\x00partial")
        with WAL(path) as wal:
            self.assertEqual(len(wal.read_all()), 3)
            self.assertEqual(wal.recover(), {"a": b"1"})

    def test_corrupt_record_ignored(self):
        path = self.path("wal")
        with WAL(path) as wal:
            wal.begin(1); wal.commit(1)
        with open(path, "r+b") as f:               # flip a payload byte
            f.seek(10); f.write(b"X")
        with WAL(path) as wal:
            self.assertEqual(wal.read_all(), [])

    def test_checkpoint_snapshots_and_truncates(self):
        path = self.path("wal")
        with WAL(path) as wal:
            wal.begin(1); wal.log_put(1, "a", None, b"1"); wal.commit(1)
            wal.checkpoint({"a": b"1"})
            self.assertEqual(wal.read_all(), [])
            wal.begin(2); wal.log_put(2, "b", None, b"2"); wal.commit(2)
            self.assertEqual(wal.recover(), {"a": b"1", "b": b"2"})

    def test_lsn_monotonic_after_checkpoint(self):
        with WAL(self.path("wal")) as wal:
            wal.begin(1); wal.commit(1)
            ckpt = wal.checkpoint({})
            self.assertGreater(wal.begin(2), ckpt)


class TestHeapFile(TmpDirTest):
    def make(self, name="db"):
        disk = PageManager(self.path(name))
        return disk, HeapFile(disk)

    def test_insert_get_scan(self):
        disk, heap = self.make()
        r1 = heap.insert(b"alpha"); r2 = heap.insert(b"beta")
        self.assertEqual(heap.get(r1), b"alpha")
        self.assertEqual(heap.get(r2), b"beta")
        self.assertEqual(len(heap), 2)
        self.assertEqual([r for _, r in heap.scan()], [b"alpha", b"beta"])
        disk.close()

    def test_many_records_span_pages(self):
        disk, heap = self.make()
        rids = [heap.insert(b"x" * 500) for _ in range(50)]
        self.assertGreater(len(heap.page_ids), 1)
        for rid in rids:
            self.assertEqual(heap.get(rid), b"x" * 500)
        self.assertEqual(len(list(heap.scan())), 50)
        disk.close()

    def test_delete(self):
        disk, heap = self.make()
        rid = heap.insert(b"gone")
        self.assertTrue(heap.delete(rid))
        self.assertIsNone(heap.get(rid))
        self.assertFalse(heap.delete(rid))
        self.assertEqual(len(heap), 0)
        disk.close()

    def test_update_in_place_keeps_rid(self):
        disk, heap = self.make()
        rid = heap.insert(b"short")
        self.assertEqual(heap.update(rid, b"a bit longer"), rid)
        self.assertEqual(heap.get(rid), b"a bit longer")
        disk.close()

    def test_update_growing_record_moves(self):
        disk, heap = self.make()
        rid = heap.insert(b"s")
        for _ in range(7):                          # fill the page
            heap.insert(b"y" * 500)
        new_rid = heap.update(rid, b"z" * 3000)
        self.assertEqual(heap.get(new_rid), b"z" * 3000)
        if new_rid != rid:
            self.assertIsNone(heap.get(rid))
        disk.close()

    def test_update_missing_raises(self):
        disk, heap = self.make()
        rid = heap.insert(b"x"); heap.delete(rid)
        with self.assertRaises(KeyError):
            heap.update(rid, b"y")
        disk.close()

    def test_oversized_record_raises(self):
        disk, heap = self.make()
        with self.assertRaises(PageFullError):
            heap.insert(b"x" * PAGE_SIZE)
        disk.close()

    def test_persistence_across_reopen(self):
        path = self.path("db")
        disk = PageManager(path); heap = HeapFile(disk)
        rid = heap.insert(b"durable")
        heap.flush(); disk.close()
        disk = PageManager(path); heap = HeapFile(disk)
        self.assertEqual(heap.get(rid), b"durable")
        self.assertEqual(len(heap), 1)
        disk.close()

    def test_deleted_space_reused(self):
        disk, heap = self.make()
        rids = [heap.insert(b"x" * 1000) for _ in range(3)]
        pages_before = len(heap.page_ids)
        for rid in rids:
            heap.delete(rid)
        heap.insert(b"y" * 3000)                    # fits after compaction
        self.assertEqual(len(heap.page_ids), pages_before)
        disk.close()

    def test_small_buffer_pool_eviction(self):
        disk = PageManager(self.path("db"))
        heap = HeapFile(disk, BufferPool(disk, capacity=2))
        rids = [heap.insert(f"rec-{i}".encode() * 20) for i in range(100)]
        heap.flush()
        for i, rid in enumerate(rids):
            self.assertEqual(heap.get(rid), f"rec-{i}".encode() * 20)
        disk.close()


if __name__ == "__main__":
    unittest.main()
