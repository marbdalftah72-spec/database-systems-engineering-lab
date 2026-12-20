"""Page-replacement simulator (pure stdlib).

Algorithms: FIFO, LRU, OPT (Belady optimal), Clock (second chance).
Plus working-set analysis, thrashing detection, Belady's-anomaly
scanning and effective-access-time arithmetic.

A *reference string* is any iterable of hashable page ids, e.g.
``[7, 0, 1, 2, 0, 3, 0, 4, ...]`` (the classic Silberschatz example).

Example
-------
>>> refs = [7, 0, 1, 2, 0, 3, 0, 4, 2, 3, 0, 3, 2]
>>> fifo(refs, frames=3).faults
10
>>> lru(refs, frames=3).faults
9
>>> opt(refs, frames=3).faults
7
"""

from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass
from typing import Hashable, Iterable, Optional, Sequence

Page = Hashable


# --------------------------------------------------------------------------
# Result types
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Step:
    """One reference: outcome plus a snapshot of the frames afterwards.

    ``frames`` is in frame-slot order; ``None`` marks an empty slot.
    ``victim`` is the page evicted to service a fault, else ``None``.
    """

    page: Page
    hit: bool
    frames: tuple
    victim: Optional[Page] = None

    @property
    def fault(self) -> bool:
        return not self.hit


@dataclass
class PagingResult:
    algorithm: str
    num_frames: int
    steps: list[Step]

    @property
    def references(self) -> int:
        return len(self.steps)

    @property
    def faults(self) -> int:
        return sum(1 for s in self.steps if s.fault)

    @property
    def hits(self) -> int:
        return self.references - self.faults

    @property
    def fault_rate(self) -> float:
        return self.faults / self.references if self.references else 0.0

    @property
    def hit_rate(self) -> float:
        return self.hits / self.references if self.references else 0.0

    @property
    def final_frames(self) -> tuple:
        return self.steps[-1].frames if self.steps else (None,) * self.num_frames

    def trace_str(self) -> str:
        """Human-readable per-reference trace."""
        lines = [f"{self.algorithm}, {self.num_frames} frames"]
        for i, s in enumerate(self.steps):
            frames = " ".join("-" if f is None else str(f) for f in s.frames)
            outcome = "hit  " if s.hit else "FAULT"
            victim = f"  evict {s.victim}" if s.victim is not None else ""
            lines.append(f"{i:3d}  ref {s.page!s:>4}  {outcome}  [{frames}]{victim}")
        lines.append(
            f"faults={self.faults}/{self.references} "
            f"({self.fault_rate:.1%})  hits={self.hits}"
        )
        return "\n".join(lines)

    def summary(self) -> str:
        return (f"{self.algorithm} ({self.num_frames} frames): "
                f"faults={self.faults} hits={self.hits} "
                f"fault_rate={self.fault_rate:.1%}")


def _check_frames(num_frames: int) -> None:
    if num_frames <= 0:
        raise ValueError(f"num_frames must be > 0, got {num_frames!r}")


# --------------------------------------------------------------------------
# Replacement algorithms
# --------------------------------------------------------------------------

def fifo(references: Iterable[Page], num_frames: int = None, *, frames: int = None) -> PagingResult:
    """First-In, First-Out: evict the longest-resident page.

    Accepts ``num_frames`` positionally or ``frames=`` as a keyword.
    Hits do not change eviction order (that is what makes it FIFO,
    and what allows Belady's anomaly).
    """
    n = _resolve_frames(num_frames, frames)
    refs = list(references)
    slots: list[Optional[Page]] = [None] * n
    order: deque[Page] = deque()  # resident pages, oldest first
    steps: list[Step] = []
    for page in refs:
        if page in order:
            steps.append(Step(page, True, tuple(slots)))
            continue
        victim = None
        if len(order) == n:
            victim = order.popleft()
            slots[slots.index(victim)] = page
        else:
            slots[slots.index(None)] = page
        order.append(page)
        steps.append(Step(page, False, tuple(slots), victim))
    return PagingResult("FIFO", n, steps)


def lru(references: Iterable[Page], num_frames: int = None, *, frames: int = None) -> PagingResult:
    """Least Recently Used: evict the page idle for the longest time."""
    n = _resolve_frames(num_frames, frames)
    refs = list(references)
    slots: list[Optional[Page]] = [None] * n
    recency: "OrderedDict[Page, None]" = OrderedDict()  # LRU .. MRU
    steps: list[Step] = []
    for page in refs:
        if page in recency:
            recency.move_to_end(page)
            steps.append(Step(page, True, tuple(slots)))
            continue
        victim = None
        if len(recency) == n:
            victim, _ = recency.popitem(last=False)
            slots[slots.index(victim)] = page
        else:
            slots[slots.index(None)] = page
        recency[page] = None
        steps.append(Step(page, False, tuple(slots), victim))
    return PagingResult("LRU", n, steps)


def opt(references: Iterable[Page], num_frames: int = None, *, frames: int = None) -> PagingResult:
    """Optimal (Belady/MIN): evict the page used farthest in the future.

    Unimplementable in a real OS (needs future knowledge) but the
    lower bound every other algorithm is measured against. Ties —
    pages never referenced again — break by frame-slot order.
    """
    n = _resolve_frames(num_frames, frames)
    refs = list(references)
    slots: list[Optional[Page]] = [None] * n
    steps: list[Step] = []
    for i, page in enumerate(refs):
        if page in slots:
            steps.append(Step(page, True, tuple(slots)))
            continue
        victim = None
        if None in slots:
            slots[slots.index(None)] = page
        else:
            def next_use(slot_page: Page) -> float:
                try:
                    return refs.index(slot_page, i + 1)
                except ValueError:
                    return float("inf")

            victim = max(slots, key=next_use)
            slots[slots.index(victim)] = page
        steps.append(Step(page, False, tuple(slots), victim))
    return PagingResult("OPT", n, steps)


def clock(references: Iterable[Page], num_frames: int = None, *, frames: int = None) -> PagingResult:
    """Clock / second-chance replacement.

    Frames form a circle; each has a reference bit set on load and on
    every hit. On a fault the hand sweeps, clearing 1-bits (giving a
    "second chance"), and evicts the first frame whose bit is 0.
    """
    n = _resolve_frames(num_frames, frames)
    refs = list(references)
    slots: list[Optional[Page]] = [None] * n
    ref_bit = [0] * n
    hand = 0
    steps: list[Step] = []
    for page in refs:
        if page in slots:
            ref_bit[slots.index(page)] = 1
            steps.append(Step(page, True, tuple(slots)))
            continue
        victim = None
        while True:
            if slots[hand] is None:
                slots[hand] = page
                ref_bit[hand] = 1
                hand = (hand + 1) % n
                break
            if ref_bit[hand] == 1:
                ref_bit[hand] = 0
                hand = (hand + 1) % n
                continue
            victim = slots[hand]
            slots[hand] = page
            ref_bit[hand] = 1
            hand = (hand + 1) % n
            break
        steps.append(Step(page, False, tuple(slots), victim))
    return PagingResult("Clock", n, steps)


def _resolve_frames(num_frames: Optional[int], frames: Optional[int]) -> int:
    n = frames if frames is not None else num_frames
    if n is None:
        raise TypeError("number of frames is required (num_frames or frames=)")
    _check_frames(n)
    return n


ALGORITHMS = {"fifo": fifo, "lru": lru, "opt": opt, "clock": clock}


def simulate(references: Iterable[Page], num_frames: int,
             algorithm: str = "lru") -> PagingResult:
    """Dispatch by name: ``fifo`` | ``lru`` | ``opt`` | ``clock``."""
    try:
        fn = ALGORITHMS[algorithm.lower()]
    except KeyError:
        raise ValueError(
            f"unknown algorithm {algorithm!r}; choose from {sorted(ALGORITHMS)}"
        ) from None
    return fn(list(references), num_frames)


def compare(references: Iterable[Page], num_frames: int) -> list[PagingResult]:
    """All four algorithms on one reference string, fewest faults first."""
    refs = list(references)
    results = [fn(refs, num_frames) for fn in ALGORITHMS.values()]
    return sorted(results, key=lambda r: r.faults)


def fault_curve(references: Iterable[Page], max_frames: int,
                algorithm: str = "fifo") -> list[int]:
    """Fault count for 1..``max_frames`` frames (index 0 = 1 frame)."""
    if max_frames <= 0:
        raise ValueError("max_frames must be > 0")
    refs = list(references)
    return [simulate(refs, n, algorithm).faults for n in range(1, max_frames + 1)]


def belady_anomaly(references: Iterable[Page], max_frames: int = 10) -> list[tuple[int, int, int]]:
    """Frame counts where FIFO faults *increase* with more frames.

    Returns ``(frames, faults_at_frames, faults_at_frames+1)`` triples.
    LRU/OPT are stack algorithms and can never appear here.
    """
    curve = fault_curve(references, max_frames + 1, "fifo")
    return [(n + 1, curve[n], curve[n + 1])
            for n in range(len(curve) - 1) if curve[n + 1] > curve[n]]


# --------------------------------------------------------------------------
# Working set & thrashing
# --------------------------------------------------------------------------

def working_set(references: Sequence[Page], window: int) -> list[frozenset]:
    """Working set W(t, window) after each reference.

    The set of distinct pages in the last ``window`` references
    (fewer at the start of the string).
    """
    if window <= 0:
        raise ValueError("window must be > 0")
    refs = list(references)
    return [frozenset(refs[max(0, i - window + 1): i + 1])
            for i in range(len(refs))]


def working_set_sizes(references: Sequence[Page], window: int) -> list[int]:
    return [len(ws) for ws in working_set(references, window)]


def avg_working_set_size(references: Sequence[Page], window: int) -> float:
    sizes = working_set_sizes(references, window)
    return sum(sizes) / len(sizes) if sizes else 0.0


@dataclass
class ThrashingReport:
    """Sliding-window page-fault-rate analysis."""

    window: int
    threshold: float
    fault_rates: list[float]        # per reference, over trailing window
    thrashing_intervals: list[tuple[int, int]]  # [start, end) ref indices

    @property
    def is_thrashing(self) -> bool:
        return bool(self.thrashing_intervals)

    @property
    def peak_fault_rate(self) -> float:
        """Peak trailing-window fault rate after the warm-up window."""
        post_warmup = self.fault_rates[self.window:]
        rates = post_warmup if post_warmup else self.fault_rates
        return max(rates) if rates else 0.0

    def summary(self) -> str:
        if not self.is_thrashing:
            return (f"no thrashing (window={self.window}, "
                    f"peak fault rate={self.peak_fault_rate:.1%} "
                    f"<= threshold={self.threshold:.1%})")
        spans = ", ".join(f"refs {a}-{b - 1}" for a, b in self.thrashing_intervals)
        return (f"THRASHING during {spans} (window={self.window}, "
                f"peak fault rate={self.peak_fault_rate:.1%} "
                f"> threshold={self.threshold:.1%})")


def detect_thrashing(references: Iterable[Page], num_frames: int,
                     window: int = 20, threshold: float = 0.5,
                     algorithm: str = "lru") -> ThrashingReport:
    """Flag stretches where the trailing-window fault rate is too high.

    Thrashing = the working set no longer fits in the allocated
    frames, so the process spends more time paging than executing.
    A reference index is "thrashing" when the fault rate over the
    trailing ``window`` references exceeds ``threshold``; consecutive
    such indices merge into intervals. The first ``window`` references
    are warm-up (compulsory faults) and never flagged.
    """
    if window <= 0:
        raise ValueError("window must be > 0")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be in [0, 1]")
    result = simulate(references, num_frames, algorithm)
    fault_flags = [1 if s.fault else 0 for s in result.steps]
    rates: list[float] = []
    for i in range(len(fault_flags)):
        lo = max(0, i - window + 1)
        rates.append(sum(fault_flags[lo:i + 1]) / (i + 1 - lo))

    intervals: list[tuple[int, int]] = []
    start: Optional[int] = None
    for i, rate in enumerate(rates):
        bad = i >= window and rate > threshold
        if bad and start is None:
            start = i
        elif not bad and start is not None:
            intervals.append((start, i))
            start = None
    if start is not None:
        intervals.append((start, len(rates)))
    return ThrashingReport(window, threshold, rates, intervals)


def frames_needed(references: Sequence[Page], window: int) -> int:
    """Frames required to hold the largest working set (no thrashing)."""
    sizes = working_set_sizes(references, window)
    return max(sizes) if sizes else 0


# --------------------------------------------------------------------------
# Effective access time
# --------------------------------------------------------------------------

def effective_access_time(hit_ratio: float, tlb_time: float, mem_time: float,
                          page_fault_rate: float = 0.0,
                          fault_service_time: float = 0.0) -> float:
    """EAT with a TLB and optional demand paging (all times same unit).

    TLB hit:  ``tlb_time + mem_time``
    TLB miss: ``tlb_time + mem_time (page table) + mem_time (data)``
    A page fault additionally costs ``fault_service_time`` (disk I/O
    etc.), weighted by ``page_fault_rate`` per memory reference.
    """
    if not 0.0 <= hit_ratio <= 1.0:
        raise ValueError("hit_ratio must be in [0, 1]")
    if not 0.0 <= page_fault_rate <= 1.0:
        raise ValueError("page_fault_rate must be in [0, 1]")
    if min(tlb_time, mem_time, fault_service_time) < 0:
        raise ValueError("times must be >= 0")
    eat = hit_ratio * (tlb_time + mem_time) \
        + (1 - hit_ratio) * (tlb_time + 2 * mem_time)
    return eat + page_fault_rate * fault_service_time
