# Storage engine (mega5 05_database_os, part 1/8)

Part of a **database + systems-engineering lab** for learning and
research. The goal is a readable, heavily tested implementation of
the classic storage mechanisms — slotted pages, an LRU buffer pool, a
B+tree, a write-ahead log with redo/undo recovery, and a heap file —
so each mechanism can be studied, measured, and extended.

**Honest scope:** this is not a production database and does not aim
to replace industry systems. It is single-process, has no concurrency
control or locking, records are capped at one page (no overflow
pages), the B+tree lives in memory (pickle save/load only), and WAL
recovery is a miniature of ARIES (redo-all / undo-losers), not a
crash-tested implementation. Those limits are deliberate lab
boundaries, documented here rather than hidden.

Pure Python 3 stdlib. Run tests from `05_database_os/`:

```
python3 -m unittest tests.test_storage -v
```

| Module | Contents |
|---|---|
| `page.py` | `PAGE_SIZE=4096`, `SlottedPage` (slot directory, free space, compaction, in-place update), `PageManager`/`DiskManager` (metadata page 0, persistent free list) |
| `buffer_pool.py` | `BufferPool` — LRU eviction of unpinned frames, pin/unpin, dirty write-back, hit/miss/eviction stats |
| `btree.py` | `BPlusTree` — insert/replace, search, range scan over linked leaves, delete with borrow/merge, `validate()`, pickle save/load |
| `wal.py` | `WAL` — length+CRC32 framed records, begin/commit/abort, put/delete with before-images, checkpoint snapshot + truncation, redo-all/undo-losers recovery, torn-tail tolerance |
| `heap_file.py` | `HeapFile` — `RID(page_id, slot_id)`, insert/get/delete/update (relocates when needed), scan, compaction, header page persisted |

Records are `bytes` (max `MAX_RECORD_SIZE` = 4076). B+tree keys may be
any comparable type; values are arbitrary Python objects.
