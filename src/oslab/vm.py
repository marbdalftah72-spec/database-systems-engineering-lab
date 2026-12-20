"""Virtual-memory address translation (pure stdlib).

Pieces
------
* ``split_address`` / ``compose_address`` — page number + offset maths.
* ``TLB`` — translation lookaside buffer with LRU/FIFO eviction,
  hit/miss statistics and shootdown (invalidate / flush).
* ``PageTable`` — single-level table with valid / dirty / referenced
  bits and rwx protection.
* ``AddressTranslator`` — TLB-first translation with statistics and
  effective-access-time reporting.
* ``TwoLevelPageTable`` — outer/inner tables, allocated on demand,
  with a memory-footprint comparison against a flat table.
* ``DemandPager`` — ties it together: a fixed pool of physical frames,
  demand loading on fault, FIFO/LRU/Clock eviction, dirty write-back
  accounting and TLB invalidation of evicted pages.

Example
-------
>>> vm = AddressTranslator(page_size=4096, num_frames=64, tlb_entries=16)
>>> vm.map_page(5, frame=9)
>>> hex(vm.translate(5 * 4096 + 0x123).physical)
'0x9123'
>>> vm.tlb.hits, vm.tlb.misses
(0, 1)
>>> vm.translate(5 * 4096).tlb_hit
True
"""

from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Optional

# Protection bits
READ, WRITE, EXECUTE = 0b100, 0b010, 0b001
_ACCESS_BITS = {"r": READ, "w": WRITE, "x": EXECUTE}


def _check_page_size(page_size: int) -> None:
    if page_size <= 0 or page_size & (page_size - 1):
        raise ValueError(f"page_size must be a power of two, got {page_size!r}")


def offset_bits(page_size: int) -> int:
    """Number of offset bits for ``page_size`` (4096 -> 12)."""
    _check_page_size(page_size)
    return page_size.bit_length() - 1


def split_address(virtual: int, page_size: int) -> tuple[int, int]:
    """Split a virtual address into (page number, offset)."""
    _check_page_size(page_size)
    if virtual < 0:
        raise ValueError(f"virtual address must be >= 0, got {virtual!r}")
    return virtual // page_size, virtual % page_size


def compose_address(frame: int, offset: int, page_size: int) -> int:
    """Build a physical address from a frame number and offset."""
    _check_page_size(page_size)
    if frame < 0:
        raise ValueError("frame must be >= 0")
    if not 0 <= offset < page_size:
        raise ValueError(f"offset {offset} outside page of size {page_size}")
    return frame * page_size + offset


# --------------------------------------------------------------------------
# Exceptions
# --------------------------------------------------------------------------

class PageFault(Exception):
    """The page is not resident (or not mapped) — OS must load it."""

    def __init__(self, page: int, virtual: int, access: str = "r"):
        self.page = page
        self.virtual = virtual
        self.access = access
        super().__init__(
            f"page fault: page {page} (vaddr {virtual:#x}, access {access!r}) not resident"
        )


class ProtectionFault(Exception):
    """The page is resident but the access violates its protection."""

    def __init__(self, page: int, virtual: int, access: str, protection: int):
        self.page = page
        self.virtual = virtual
        self.access = access
        self.protection = protection
        super().__init__(
            f"protection fault: {access!r} access to page {page} "
            f"(vaddr {virtual:#x}, protection {protection:03b})"
        )


# --------------------------------------------------------------------------
# TLB
# --------------------------------------------------------------------------

@dataclass
class TLBEntry:
    page: int
    frame: int
    protection: int = READ | WRITE


class TLB:
    """Translation lookaside buffer with LRU (default) or FIFO eviction."""

    def __init__(self, capacity: int = 16, policy: str = "lru"):
        if capacity <= 0:
            raise ValueError("TLB capacity must be > 0")
        if policy not in ("lru", "fifo"):
            raise ValueError(f"policy must be 'lru' or 'fifo', got {policy!r}")
        self.capacity = capacity
        self.policy = policy
        self._entries: "OrderedDict[int, TLBEntry]" = OrderedDict()
        self.hits = 0
        self.misses = 0

    def lookup(self, page: int) -> Optional[TLBEntry]:
        entry = self._entries.get(page)
        if entry is None:
            self.misses += 1
            return None
        self.hits += 1
        if self.policy == "lru":
            self._entries.move_to_end(page)
        return entry

    def insert(self, page: int, frame: int, protection: int = READ | WRITE) -> Optional[int]:
        """Insert/update a mapping; returns the evicted page, if any."""
        evicted = None
        if page in self._entries:
            self._entries[page] = TLBEntry(page, frame, protection)
            if self.policy == "lru":
                self._entries.move_to_end(page)
            return None
        if len(self._entries) >= self.capacity:
            evicted, _ = self._entries.popitem(last=False)
        self._entries[page] = TLBEntry(page, frame, protection)
        return evicted

    def invalidate(self, page: int) -> bool:
        """Shoot down one entry (e.g. its page was evicted)."""
        return self._entries.pop(page, None) is not None

    def flush(self) -> None:
        """Drop all entries (context switch without ASIDs)."""
        self._entries.clear()

    def __contains__(self, page: int) -> bool:
        return page in self._entries

    def __len__(self) -> int:
        return len(self._entries)

    @property
    def hit_ratio(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0

    def reset_stats(self) -> None:
        self.hits = self.misses = 0


# --------------------------------------------------------------------------
# Single-level page table
# --------------------------------------------------------------------------

@dataclass
class PageTableEntry:
    frame: Optional[int] = None
    valid: bool = False
    dirty: bool = False
    referenced: bool = False
    protection: int = READ | WRITE


class PageTable:
    """Sparse single-level page table (only mapped pages stored)."""

    def __init__(self, num_pages: Optional[int] = None):
        if num_pages is not None and num_pages <= 0:
            raise ValueError("num_pages must be > 0")
        self.num_pages = num_pages
        self._entries: dict[int, PageTableEntry] = {}

    def _check_page(self, page: int) -> None:
        if page < 0 or (self.num_pages is not None and page >= self.num_pages):
            raise ValueError(f"page {page} outside address space "
                             f"(num_pages={self.num_pages})")

    def map(self, page: int, frame: int, protection: int = READ | WRITE) -> None:
        self._check_page(page)
        if frame < 0:
            raise ValueError("frame must be >= 0")
        self._entries[page] = PageTableEntry(frame=frame, valid=True,
                                             protection=protection)

    def unmap(self, page: int) -> Optional[PageTableEntry]:
        return self._entries.pop(page, None)

    def lookup(self, page: int) -> Optional[PageTableEntry]:
        entry = self._entries.get(page)
        return entry if entry is not None and entry.valid else None

    def set_protection(self, page: int, protection: int) -> None:
        entry = self._entries.get(page)
        if entry is None:
            raise KeyError(f"page {page} is not mapped")
        entry.protection = protection

    @property
    def mapped_pages(self) -> list[int]:
        return sorted(p for p, e in self._entries.items() if e.valid)

    def __len__(self) -> int:
        return len(self.mapped_pages)


# --------------------------------------------------------------------------
# Address translator (TLB + page table)
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Translation:
    virtual: int
    physical: int
    page: int
    frame: int
    offset: int
    tlb_hit: bool


class AddressTranslator:
    """TLB-first virtual->physical translation for one address space."""

    def __init__(self, page_size: int = 4096, num_pages: Optional[int] = None,
                 num_frames: Optional[int] = None, tlb_entries: int = 16,
                 tlb_policy: str = "lru"):
        _check_page_size(page_size)
        self.page_size = page_size
        self.num_frames = num_frames
        self.page_table = PageTable(num_pages)
        self.tlb = TLB(tlb_entries, tlb_policy)
        self.translations = 0
        self.page_faults = 0
        self.protection_faults = 0

    # -- mapping management -------------------------------------------------
    def map_page(self, page: int, frame: int,
                 protection: int = READ | WRITE) -> None:
        if self.num_frames is not None and frame >= self.num_frames:
            raise ValueError(f"frame {frame} >= num_frames {self.num_frames}")
        self.page_table.map(page, frame, protection)
        self.tlb.invalidate(page)  # stale translation must not survive

    def unmap_page(self, page: int) -> None:
        self.page_table.unmap(page)
        self.tlb.invalidate(page)

    def set_protection(self, page: int, protection: int) -> None:
        self.page_table.set_protection(page, protection)
        self.tlb.invalidate(page)

    # -- translation ----------------------------------------------------------
    def translate(self, virtual: int, access: str = "r") -> Translation:
        """Translate ``virtual`` or raise PageFault / ProtectionFault."""
        if access not in _ACCESS_BITS:
            raise ValueError(f"access must be 'r', 'w' or 'x', got {access!r}")
        page, offset = split_address(virtual, self.page_size)
        self.translations += 1

        entry = self.tlb.lookup(page)
        tlb_hit = entry is not None
        if entry is None:
            pte = self.page_table.lookup(page)
            if pte is None:
                self.page_faults += 1
                raise PageFault(page, virtual, access)
            frame, protection = pte.frame, pte.protection
            self.tlb.insert(page, frame, protection)
        else:
            frame, protection = entry.frame, entry.protection
            pte = self.page_table.lookup(page)

        if not protection & _ACCESS_BITS[access]:
            self.protection_faults += 1
            raise ProtectionFault(page, virtual, access, protection)

        if pte is not None:  # hardware sets these bits on access
            pte.referenced = True
            if access == "w":
                pte.dirty = True
        physical = compose_address(frame, offset, self.page_size)
        return Translation(virtual, physical, page, frame, offset, tlb_hit)

    def effective_access_time(self, tlb_time: float, mem_time: float) -> float:
        """EAT from this translator's measured TLB hit ratio."""
        from .paging import effective_access_time as _eat
        return _eat(self.tlb.hit_ratio, tlb_time, mem_time)

    def stats(self) -> dict:
        return {
            "translations": self.translations,
            "tlb_hits": self.tlb.hits,
            "tlb_misses": self.tlb.misses,
            "tlb_hit_ratio": self.tlb.hit_ratio,
            "page_faults": self.page_faults,
            "protection_faults": self.protection_faults,
            "mapped_pages": len(self.page_table),
        }


# --------------------------------------------------------------------------
# Two-level page table
# --------------------------------------------------------------------------

class TwoLevelPageTable:
    """Two-level table: outer index | inner index | offset.

    Inner tables are allocated only when a page in their range is
    mapped — the whole point of multi-level paging.
    """

    def __init__(self, page_size: int = 4096, virtual_bits: int = 32,
                 entry_size: int = 4):
        _check_page_size(page_size)
        self.page_size = page_size
        self.virtual_bits = virtual_bits
        self.entry_size = entry_size
        self.offset_bits = offset_bits(page_size)
        page_bits = virtual_bits - self.offset_bits
        if page_bits <= 0:
            raise ValueError("virtual_bits too small for page_size")
        # Split page-number bits evenly; outer gets the extra bit.
        self.inner_bits = page_bits // 2
        self.outer_bits = page_bits - self.inner_bits
        self._outer: dict[int, dict[int, PageTableEntry]] = {}

    @property
    def outer_entries(self) -> int:
        return 1 << self.outer_bits

    @property
    def inner_entries(self) -> int:
        return 1 << self.inner_bits

    def split_page(self, page: int) -> tuple[int, int]:
        """(outer index, inner index) for a page number."""
        return page >> self.inner_bits, page & (self.inner_entries - 1)

    def map(self, page: int, frame: int, protection: int = READ | WRITE) -> None:
        outer_idx, inner_idx = self.split_page(page)
        inner = self._outer.setdefault(outer_idx, {})
        inner[inner_idx] = PageTableEntry(frame=frame, valid=True,
                                          protection=protection)

    def lookup(self, page: int) -> Optional[PageTableEntry]:
        outer_idx, inner_idx = self.split_page(page)
        entry = self._outer.get(outer_idx, {}).get(inner_idx)
        return entry if entry is not None and entry.valid else None

    def unmap(self, page: int) -> bool:
        outer_idx, inner_idx = self.split_page(page)
        inner = self._outer.get(outer_idx)
        if not inner or inner.pop(inner_idx, None) is None:
            return False
        if not inner:  # free the inner table itself
            del self._outer[outer_idx]
        return True

    def translate(self, virtual: int, access: str = "r") -> int:
        """Physical address, or raise PageFault / ProtectionFault."""
        if access not in _ACCESS_BITS:
            raise ValueError(f"access must be 'r', 'w' or 'x', got {access!r}")
        page, offset = split_address(virtual, self.page_size)
        entry = self.lookup(page)
        if entry is None:
            raise PageFault(page, virtual, access)
        if not entry.protection & _ACCESS_BITS[access]:
            raise ProtectionFault(page, virtual, access, entry.protection)
        entry.referenced = True
        if access == "w":
            entry.dirty = True
        return compose_address(entry.frame, offset, self.page_size)

    # -- footprint ------------------------------------------------------------
    @property
    def allocated_inner_tables(self) -> int:
        return len(self._outer)

    def memory_bytes(self) -> int:
        """Bytes for the outer table + allocated inner tables."""
        return (self.outer_entries
                + self.allocated_inner_tables * self.inner_entries) * self.entry_size

    def flat_memory_bytes(self) -> int:
        """Bytes a single-level table for the same space would need."""
        return (1 << (self.virtual_bits - self.offset_bits)) * self.entry_size


# --------------------------------------------------------------------------
# Demand pager: frames + replacement + TLB shootdown
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class AccessResult:
    virtual: int
    physical: int
    page: int
    frame: int
    tlb_hit: bool
    page_fault: bool
    evicted_page: Optional[int] = None
    wrote_back: bool = False  # evicted page was dirty


class DemandPager:
    """Demand-paged address space over a fixed pool of physical frames.

    On a fault the page is loaded into a free frame or evicts another
    page per the replacement policy (``fifo`` | ``lru`` | ``clock``);
    a dirty victim counts as a write-back, and its TLB entry is shot
    down so no stale translation survives.
    """

    def __init__(self, num_frames: int, page_size: int = 4096,
                 policy: str = "lru", tlb_entries: int = 16):
        if num_frames <= 0:
            raise ValueError("num_frames must be > 0")
        if policy not in ("fifo", "lru", "clock"):
            raise ValueError(f"policy must be fifo/lru/clock, got {policy!r}")
        _check_page_size(page_size)
        self.num_frames = num_frames
        self.page_size = page_size
        self.policy = policy
        self.tlb = TLB(tlb_entries, "lru" if policy == "lru" else "fifo")
        self._frame_page: list[Optional[int]] = [None] * num_frames
        self._page_frame: dict[int, int] = {}
        self._dirty: set[int] = set()
        self._order: deque[int] = deque()          # FIFO load order
        self._recency: "OrderedDict[int, None]" = OrderedDict()  # LRU
        self._ref_bit = [0] * num_frames           # Clock
        self._hand = 0
        self.accesses = 0
        self.faults = 0
        self.writebacks = 0
        self.evictions = 0

    # -- replacement internals ------------------------------------------------
    def _touch(self, page: int, frame: int) -> None:
        if self.policy == "lru":
            self._recency.move_to_end(page)
        elif self.policy == "clock":
            self._ref_bit[frame] = 1

    def _pick_victim_frame(self) -> int:
        if self.policy == "fifo":
            victim_page = self._order.popleft()
            return self._page_frame[victim_page]
        if self.policy == "lru":
            victim_page, _ = self._recency.popitem(last=False)
            return self._page_frame[victim_page]
        # clock: sweep, clearing reference bits
        while self._ref_bit[self._hand] == 1:
            self._ref_bit[self._hand] = 0
            self._hand = (self._hand + 1) % self.num_frames
        frame = self._hand
        self._hand = (self._hand + 1) % self.num_frames
        return frame

    def _load(self, page: int) -> tuple[int, Optional[int], bool]:
        """Load ``page``; return (frame, evicted_page, wrote_back)."""
        evicted, wrote_back = None, False
        if None in self._frame_page:
            frame = self._frame_page.index(None)
        else:
            frame = self._pick_victim_frame()
            evicted = self._frame_page[frame]
            self.evictions += 1
            wrote_back = evicted in self._dirty
            if wrote_back:
                self.writebacks += 1
            self._dirty.discard(evicted)
            del self._page_frame[evicted]
            self.tlb.invalidate(evicted)  # shootdown
        self._frame_page[frame] = page
        self._page_frame[page] = frame
        if self.policy == "fifo":
            self._order.append(page)
        elif self.policy == "lru":
            self._recency[page] = None
        else:
            self._ref_bit[frame] = 1
        return frame, evicted, wrote_back

    # -- public API -------------------------------------------------------------
    @property
    def resident_pages(self) -> list[int]:
        return sorted(self._page_frame)

    def is_resident(self, page: int) -> bool:
        return page in self._page_frame

    def access(self, virtual: int, access: str = "r") -> AccessResult:
        """Access a virtual address, demand-loading its page if needed."""
        if access not in _ACCESS_BITS:
            raise ValueError(f"access must be 'r', 'w' or 'x', got {access!r}")
        page, offset = split_address(virtual, self.page_size)
        self.accesses += 1
        evicted, wrote_back, fault = None, False, False

        entry = self.tlb.lookup(page)
        if entry is not None:
            frame, tlb_hit = entry.frame, True
        elif page in self._page_frame:
            frame, tlb_hit = self._page_frame[page], False
            self.tlb.insert(page, frame)
        else:
            fault = True
            self.faults += 1
            frame, evicted, wrote_back = self._load(page)
            tlb_hit = False
            self.tlb.insert(page, frame)

        self._touch(page, frame)
        if access == "w":
            self._dirty.add(page)
        physical = compose_address(frame, offset, self.page_size)
        return AccessResult(virtual, physical, page, frame, tlb_hit,
                            fault, evicted, wrote_back)

    def access_pages(self, pages, access: str = "r") -> list[AccessResult]:
        """Access the first byte of each page in a reference string."""
        return [self.access(p * self.page_size, access) for p in pages]

    @property
    def fault_rate(self) -> float:
        return self.faults / self.accesses if self.accesses else 0.0

    def stats(self) -> dict:
        return {
            "accesses": self.accesses,
            "faults": self.faults,
            "fault_rate": self.fault_rate,
            "evictions": self.evictions,
            "writebacks": self.writebacks,
            "tlb_hits": self.tlb.hits,
            "tlb_misses": self.tlb.misses,
            "tlb_hit_ratio": self.tlb.hit_ratio,
            "resident_pages": self.resident_pages,
        }
