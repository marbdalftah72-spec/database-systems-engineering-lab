"""Heap file: unordered records in slotted pages, addressed by RID.

A header page (JSON) lists the data pages and the live record count.
Records are placed on the first page with room, else a new page is
allocated.  ``update`` keeps the RID when the new record fits on the
same page; otherwise the record moves and the new RID is returned.
"""
from __future__ import annotations

import json
from typing import Iterator, NamedTuple

from .buffer_pool import BufferPool
from .page import (MAX_RECORD_SIZE, PAGE_SIZE, PageFullError, PageManager,
                   SlottedPage)

_MAGIC = "mega5-heap-v1"


class RID(NamedTuple):
    page_id: int
    slot_id: int


class HeapFile:
    def __init__(self, disk: PageManager, buffer_pool: BufferPool | None = None,
                 header_page_id: int | None = None):
        self.disk = disk
        self.pool = buffer_pool or BufferPool(disk, capacity=32)
        if header_page_id is not None:
            self.header_page_id = header_page_id
            self._load_header()
        elif disk.is_allocated(1) and self._try_load_header(1):
            self.header_page_id = 1
        else:
            frame = self.pool.new_page()
            self.header_page_id = frame.page_id
            self._page_ids: list[int] = []
            self._count = 0
            self._write_header(frame)
            self.pool.unpin_page(frame.page_id, dirty=True)

    # -- header ---------------------------------------------------------
    def _try_load_header(self, page_id: int) -> bool:
        frame = self.pool.fetch_page(page_id)
        try:
            raw = bytes(frame.data).split(b"\x00", 1)[0]
            doc = json.loads(raw.decode("utf-8"))
            if doc.get("magic") != _MAGIC:
                return False
            self._page_ids = list(doc["pages"])
            self._count = int(doc["count"])
            return True
        except (ValueError, KeyError, UnicodeDecodeError):
            return False
        finally:
            self.pool.unpin_page(page_id)

    def _load_header(self) -> None:
        if not self._try_load_header(self.header_page_id):
            raise ValueError(f"page {self.header_page_id} is not a heap header")

    def _write_header(self, frame=None) -> None:
        doc = json.dumps({"magic": _MAGIC, "pages": self._page_ids,
                          "count": self._count}).encode("utf-8")
        if len(doc) >= PAGE_SIZE:
            raise PageFullError("heap header page is full")
        own = frame is None
        if own:
            frame = self.pool.fetch_page(self.header_page_id)
        frame.data[:] = doc + b"\x00" * (PAGE_SIZE - len(doc))
        if own:
            self.pool.unpin_page(self.header_page_id, dirty=True)

    @property
    def page_ids(self) -> tuple[int, ...]:
        return tuple(self._page_ids)

    def __len__(self) -> int:
        return self._count

    # -- CRUD -----------------------------------------------------------
    def insert(self, record: bytes) -> RID:
        record = bytes(record)
        if len(record) > MAX_RECORD_SIZE:
            raise PageFullError(
                f"record of {len(record)} bytes exceeds max {MAX_RECORD_SIZE}")
        for page_id in self._page_ids:
            frame = self.pool.fetch_page(page_id)
            page = SlottedPage(page_id, frame.data)
            slot_id = page.insert(record)
            if slot_id is None:
                # Maybe deleted-record fragmentation is in the way.
                page.compact()
                slot_id = page.insert(record)
            self.pool.unpin_page(page_id, dirty=slot_id is not None)
            if slot_id is not None:
                self._count += 1
                self._write_header()
                return RID(page_id, slot_id)
        frame = self.pool.new_page()
        page_id = frame.page_id
        page = SlottedPage(page_id, frame.data)
        slot_id = page.insert(record)
        assert slot_id is not None
        self.pool.unpin_page(page_id, dirty=True)
        self._page_ids.append(page_id)
        self._count += 1
        self._write_header()
        return RID(page_id, slot_id)

    def get(self, rid: RID) -> bytes | None:
        if rid.page_id not in self._page_ids:
            return None
        frame = self.pool.fetch_page(rid.page_id)
        try:
            return SlottedPage(rid.page_id, frame.data).get(rid.slot_id)
        finally:
            self.pool.unpin_page(rid.page_id)

    def delete(self, rid: RID) -> bool:
        if rid.page_id not in self._page_ids:
            return False
        frame = self.pool.fetch_page(rid.page_id)
        deleted = SlottedPage(rid.page_id, frame.data).delete(rid.slot_id)
        self.pool.unpin_page(rid.page_id, dirty=deleted)
        if deleted:
            self._count -= 1
            self._write_header()
        return deleted

    def update(self, rid: RID, record: bytes) -> RID:
        """Update a record; returns its (possibly new) RID."""
        if self.get(rid) is None:
            raise KeyError(f"no record at {rid}")
        frame = self.pool.fetch_page(rid.page_id)
        updated = SlottedPage(rid.page_id, frame.data).update(
            rid.slot_id, bytes(record))
        self.pool.unpin_page(rid.page_id, dirty=updated)
        if updated:
            return rid
        self.delete(rid)
        return self.insert(record)

    # -- scan / maintenance --------------------------------------------
    def scan(self) -> Iterator[tuple[RID, bytes]]:
        for page_id in list(self._page_ids):
            frame = self.pool.fetch_page(page_id)
            try:
                rows = [(RID(page_id, slot), rec)
                        for slot, rec in
                        SlottedPage(page_id, frame.data).items()]
            finally:
                self.pool.unpin_page(page_id)
            yield from rows

    def compact(self) -> None:
        for page_id in self._page_ids:
            frame = self.pool.fetch_page(page_id)
            SlottedPage(page_id, frame.data).compact()
            self.pool.unpin_page(page_id, dirty=True)

    def flush(self) -> None:
        self._write_header()
        self.pool.flush_all()
