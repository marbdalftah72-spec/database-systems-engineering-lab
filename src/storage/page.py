"""Fixed-size pages, slotted pages, and a disk/page manager.

Layout of a slotted page (PAGE_SIZE bytes)::

    +-------------------+-------------------------------------------+
    | header (16 bytes) | slot directory ->        <- record data  |
    +-------------------+-------------------------------------------+

Header: ``<IHHI I`` -- page_id, num_slots, free_ptr, num_records, reserved.
``free_ptr`` is the offset where record data begins; records grow
backwards from the end of the page while the slot directory grows
forwards from the header.  Each slot is ``<HH`` (offset, length);
``(0, 0)`` marks a deleted slot, which may be reused by a later insert.
Deleted record bytes are reclaimed by :meth:`SlottedPage.compact`.
"""
from __future__ import annotations

import os
import struct

PAGE_SIZE = 4096
_HEADER = struct.Struct("<IHHII")          # 16 bytes
_SLOT = struct.Struct("<HH")               # offset, length
HEADER_SIZE = _HEADER.size
SLOT_SIZE = _SLOT.size
MAX_RECORD_SIZE = PAGE_SIZE - HEADER_SIZE - SLOT_SIZE

_MAGIC = b"MEGA5DB1"
_META = struct.Struct("<8sII")             # magic, next_page_id, free_count


class StorageError(Exception):
    """Base class for storage-engine errors."""


class PageFullError(StorageError):
    """A record does not fit in the page / heap."""


class InvalidPageError(StorageError):
    """A page id is out of range, freed, or corrupt."""


class SlottedPage:
    """A slotted page wrapping a (possibly shared) ``bytearray``.

    If ``data`` is a bytearray it is mutated in place, so a buffer-pool
    frame and the page view stay in sync without copying.
    """

    def __init__(self, page_id: int, data: bytearray | bytes | None = None):
        self.page_id = page_id
        if data is None:
            self.data = bytearray(PAGE_SIZE)
            self._init_header()
        else:
            if len(data) != PAGE_SIZE:
                raise ValueError(f"page data must be {PAGE_SIZE} bytes")
            self.data = data if isinstance(data, bytearray) else bytearray(data)
            if not any(self.data):
                self._init_header()
            elif self._page_id_field() != page_id:
                # Trust the caller's id for a freshly formatted page whose
                # header was written under a placeholder id.
                self._write_header(page_id, self.num_slots,
                                   self._free_ptr(), self.num_records)

    # -- header helpers -------------------------------------------------
    def _init_header(self) -> None:
        self._write_header(self.page_id, 0, PAGE_SIZE, 0)

    def _write_header(self, page_id, num_slots, free_ptr, num_records):
        _HEADER.pack_into(self.data, 0, page_id, num_slots, free_ptr,
                          num_records, 0)

    def _page_id_field(self) -> int:
        return _HEADER.unpack_from(self.data, 0)[0]

    @property
    def num_slots(self) -> int:
        return _HEADER.unpack_from(self.data, 0)[1]

    def _free_ptr(self) -> int:
        return _HEADER.unpack_from(self.data, 0)[2]

    @property
    def num_records(self) -> int:
        return _HEADER.unpack_from(self.data, 0)[3]

    def __len__(self) -> int:
        return self.num_records

    # -- slots ----------------------------------------------------------
    def _slot(self, slot_id: int) -> tuple[int, int]:
        return _SLOT.unpack_from(self.data, HEADER_SIZE + slot_id * SLOT_SIZE)

    def _set_slot(self, slot_id: int, offset: int, length: int) -> None:
        _SLOT.pack_into(self.data, HEADER_SIZE + slot_id * SLOT_SIZE,
                        offset, length)

    def free_space(self) -> int:
        """Bytes available for a new record plus (possibly) a new slot."""
        directory_end = HEADER_SIZE + self.num_slots * SLOT_SIZE
        return self._free_ptr() - directory_end

    def _deleted_slot(self) -> int | None:
        for i in range(self.num_slots):
            if self._slot(i) == (0, 0):
                return i
        return None

    def can_fit(self, record: bytes) -> bool:
        needed = len(record) + (0 if self._deleted_slot() is not None
                                else SLOT_SIZE)
        return needed <= self.free_space()

    # -- CRUD -----------------------------------------------------------
    def insert(self, record: bytes) -> int | None:
        """Insert ``record``; return its slot id, or None if it won't fit."""
        record = bytes(record)
        if len(record) > MAX_RECORD_SIZE:
            raise PageFullError(
                f"record of {len(record)} bytes exceeds max {MAX_RECORD_SIZE}")
        slot_id = self._deleted_slot()
        needed = len(record) + (0 if slot_id is not None else SLOT_SIZE)
        if needed > self.free_space():
            return None
        free_ptr = self._free_ptr() - len(record)
        self.data[free_ptr:free_ptr + len(record)] = record
        if slot_id is None:
            slot_id = self.num_slots
            self._write_header(self.page_id, slot_id + 1, free_ptr,
                               self.num_records + 1)
        else:
            self._write_header(self.page_id, self.num_slots, free_ptr,
                               self.num_records + 1)
        self._set_slot(slot_id, free_ptr, len(record))
        return slot_id

    def get(self, slot_id: int) -> bytes | None:
        if not 0 <= slot_id < self.num_slots:
            return None
        offset, length = self._slot(slot_id)
        if (offset, length) == (0, 0):
            return None
        return bytes(self.data[offset:offset + length])

    def delete(self, slot_id: int) -> bool:
        if self.get(slot_id) is None:
            return False
        self._set_slot(slot_id, 0, 0)
        self._write_header(self.page_id, self.num_slots, self._free_ptr(),
                           self.num_records - 1)
        return True

    def update(self, slot_id: int, record: bytes) -> bool:
        """Replace a record in place, relocating it if it grew.

        Returns False (leaving the old record intact) if the new record
        cannot fit even after compaction.
        """
        old = self.get(slot_id)
        if old is None:
            return False
        record = bytes(record)
        if len(record) > MAX_RECORD_SIZE:
            raise PageFullError(
                f"record of {len(record)} bytes exceeds max {MAX_RECORD_SIZE}")
        offset, length = self._slot(slot_id)
        if len(record) <= length:
            self.data[offset:offset + len(record)] = record
            self._set_slot(slot_id, offset, len(record))
            return True
        # Needs relocation: temporarily delete, compact, then re-insert
        # into the same slot so the RID stays stable.
        self._set_slot(slot_id, 0, 0)
        self._write_header(self.page_id, self.num_slots, self._free_ptr(),
                           self.num_records - 1)
        self.compact()
        if len(record) > self.free_space():
            # Roll back.
            restored = self.insert(old)
            assert restored == slot_id
            return False
        new_slot = self.insert(record)
        assert new_slot == slot_id
        return True

    def compact(self) -> None:
        """Rewrite live records contiguously at the end of the page."""
        live = [(i, self.get(i)) for i in range(self.num_slots)]
        live = [(i, r) for i, r in live if r is not None]
        free_ptr = PAGE_SIZE
        for slot_id, record in live:
            free_ptr -= len(record)
            self.data[free_ptr:free_ptr + len(record)] = record
            self._set_slot(slot_id, free_ptr, len(record))
        self._write_header(self.page_id, self.num_slots, free_ptr,
                           len(live))

    def items(self):
        """Yield ``(slot_id, record)`` for every live record, in slot order."""
        for i in range(self.num_slots):
            record = self.get(i)
            if record is not None:
                yield i, record

    def to_bytes(self) -> bytes:
        return bytes(self.data)

    @classmethod
    def from_bytes(cls, page_id: int, data: bytes) -> "SlottedPage":
        return cls(page_id, bytearray(data))


class PageManager:
    """Owns a database file of fixed-size pages.

    Page 0 is a metadata page holding the next page id and the free
    list, so freed pages are reused across restarts.  The first user
    page allocated is therefore page 1.
    """

    def __init__(self, path: str):
        self.path = path
        parent = os.path.dirname(os.path.abspath(path))
        os.makedirs(parent, exist_ok=True)
        if os.path.exists(path) and os.path.getsize(path) > 0:
            self._file = open(path, "r+b")
            try:
                self._load_meta()
            except Exception:
                self._file.close()
                raise
        else:
            self._file = open(path, "w+b")
            self._next_page_id = 1
            self._free: list[int] = []
            self._write_meta()
            self.flush()

    # -- metadata -------------------------------------------------------
    def _load_meta(self) -> None:
        self._file.seek(0)
        raw = self._file.read(PAGE_SIZE)
        if len(raw) < PAGE_SIZE:
            raise InvalidPageError("database file is truncated")
        magic, next_id, free_count = _META.unpack_from(raw, 0)
        if magic != _MAGIC:
            raise InvalidPageError("not a mega5 database file (bad magic)")
        self._next_page_id = next_id
        fmt = f"<{free_count}I"
        self._free = list(struct.unpack_from(fmt, raw, _META.size)) \
            if free_count else []

    def _write_meta(self) -> None:
        page = bytearray(PAGE_SIZE)
        free = self._free[:(PAGE_SIZE - _META.size) // 4]
        _META.pack_into(page, 0, _MAGIC, self._next_page_id, len(free))
        if free:
            struct.pack_into(f"<{len(free)}I", page, _META.size, *free)
        self._file.seek(0)
        self._file.write(page)

    # -- allocation -----------------------------------------------------
    @property
    def num_pages(self) -> int:
        """Total pages in the file, including the metadata page."""
        return self._next_page_id

    @property
    def free_page_ids(self) -> tuple[int, ...]:
        return tuple(self._free)

    def is_allocated(self, page_id: int) -> bool:
        return 1 <= page_id < self._next_page_id and page_id not in self._free

    def allocate_page(self) -> int:
        """Allocate a zeroed page, reusing a freed page when possible."""
        if self._free:
            page_id = self._free.pop()
        else:
            page_id = self._next_page_id
            self._next_page_id += 1
        self._file.seek(page_id * PAGE_SIZE)
        self._file.write(bytearray(PAGE_SIZE))
        self._write_meta()
        self._file.flush()
        return page_id

    def deallocate_page(self, page_id: int) -> None:
        if not self.is_allocated(page_id):
            raise InvalidPageError(f"page {page_id} is not allocated")
        self._free.append(page_id)
        self._write_meta()
        self._file.flush()

    # -- I/O ------------------------------------------------------------
    def read_page(self, page_id: int) -> bytearray:
        if not self.is_allocated(page_id):
            raise InvalidPageError(f"page {page_id} is not allocated")
        self._file.seek(page_id * PAGE_SIZE)
        raw = self._file.read(PAGE_SIZE)
        if len(raw) < PAGE_SIZE:
            raw += b"\x00" * (PAGE_SIZE - len(raw))
        return bytearray(raw)

    def write_page(self, page_id: int, data: bytes | bytearray) -> None:
        if not self.is_allocated(page_id):
            raise InvalidPageError(f"page {page_id} is not allocated")
        if len(data) != PAGE_SIZE:
            raise ValueError(f"page data must be {PAGE_SIZE} bytes")
        self._file.seek(page_id * PAGE_SIZE)
        self._file.write(data)

    def flush(self) -> None:
        self._file.flush()
        os.fsync(self._file.fileno())

    def close(self) -> None:
        if not self._file.closed:
            self._write_meta()
            self.flush()
            self._file.close()

    def __enter__(self) -> "PageManager":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


# Familiar alias from textbook terminology.
DiskManager = PageManager
