"""Buffer pool with LRU replacement, pin/unpin, and dirty tracking."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field

from .page import PAGE_SIZE, PageManager, StorageError


class BufferPoolFullError(StorageError):
    """Every frame is pinned, so no page can be evicted."""


@dataclass
class Frame:
    page_id: int
    data: bytearray = field(default_factory=lambda: bytearray(PAGE_SIZE))
    pin_count: int = 0
    dirty: bool = False


class BufferPool:
    """Caches up to ``capacity`` pages from a :class:`PageManager`.

    ``fetch_page`` pins the returned frame; callers must
    ``unpin_page(page_id, dirty=...)`` when done.  Eviction picks the
    least-recently-used *unpinned* frame and writes it back first if
    it is dirty.
    """

    def __init__(self, disk: PageManager, capacity: int = 64):
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        self.disk = disk
        self.capacity = capacity
        self._frames: OrderedDict[int, Frame] = OrderedDict()  # LRU -> MRU
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.writebacks = 0

    def __len__(self) -> int:
        return len(self._frames)

    def __contains__(self, page_id: int) -> bool:
        return page_id in self._frames

    def pin_count(self, page_id: int) -> int:
        frame = self._frames.get(page_id)
        return frame.pin_count if frame else 0

    def is_dirty(self, page_id: int) -> bool:
        frame = self._frames.get(page_id)
        return bool(frame and frame.dirty)

    # -- core operations ------------------------------------------------
    def fetch_page(self, page_id: int) -> Frame:
        frame = self._frames.get(page_id)
        if frame is not None:
            self.hits += 1
            self._frames.move_to_end(page_id)
            frame.pin_count += 1
            return frame
        self.misses += 1
        self._make_room()
        frame = Frame(page_id, self.disk.read_page(page_id), pin_count=1)
        self._frames[page_id] = frame
        return frame

    def new_page(self) -> Frame:
        """Allocate a fresh page on disk and return it pinned."""
        self._make_room()               # fail before allocating on disk
        page_id = self.disk.allocate_page()
        frame = Frame(page_id, bytearray(PAGE_SIZE), pin_count=1)
        self._frames[page_id] = frame
        return frame

    def unpin_page(self, page_id: int, dirty: bool = False) -> bool:
        frame = self._frames.get(page_id)
        if frame is None or frame.pin_count == 0:
            return False
        frame.pin_count -= 1
        if dirty:
            frame.dirty = True
        return True

    def flush_page(self, page_id: int) -> bool:
        frame = self._frames.get(page_id)
        if frame is None:
            return False
        if frame.dirty:
            self.disk.write_page(page_id, frame.data)
            self.writebacks += 1
            frame.dirty = False
        return True

    def flush_all(self) -> None:
        for page_id in list(self._frames):
            self.flush_page(page_id)
        self.disk.flush()

    def delete_page(self, page_id: int) -> bool:
        """Drop a page from the pool and free it on disk (must be unpinned)."""
        frame = self._frames.get(page_id)
        if frame is not None:
            if frame.pin_count > 0:
                return False
            del self._frames[page_id]
        self.disk.deallocate_page(page_id)
        return True

    # -- eviction -------------------------------------------------------
    def _make_room(self) -> None:
        if len(self._frames) < self.capacity:
            return
        for page_id, frame in list(self._frames.items()):
            if frame.pin_count == 0:
                if frame.dirty:
                    self.disk.write_page(page_id, frame.data)
                    self.writebacks += 1
                del self._frames[page_id]
                self.evictions += 1
                return
        raise BufferPoolFullError(
            f"all {self.capacity} frames are pinned")

    def stats(self) -> dict:
        return {"hits": self.hits, "misses": self.misses,
                "evictions": self.evictions, "writebacks": self.writebacks,
                "frames": len(self._frames), "capacity": self.capacity}
