"""CPU scheduling simulator (pure stdlib).

Algorithms
----------
FCFS, SJF (non-preemptive), SRTF (preemptive SJF), Round Robin,
Priority (non-preemptive and preemptive) and MLFQ (multi-level
feedback queue with demotion, optional periodic priority boost).

Conventions
-----------
* Time is discrete but bursts/arrivals may be any non-negative number.
* ``priority``: a *lower* number means *higher* priority (1 beats 5).
* Ties are broken by earlier arrival, then by smaller ``pid`` — except
  Round Robin / MLFQ, where ties keep FIFO queue order.
* The Gantt chart includes explicit idle segments (``pid is None``)
  whenever no arrived process is ready.
* Metrics per process: completion, turnaround (= completion - arrival),
  waiting (= turnaround - burst), response (= first start - arrival).

Example
-------
>>> procs = [Process("P1", 0, 5), Process("P2", 1, 3)]
>>> result = fcfs(procs)
>>> result.gantt_str()
'| P1 | P2 |'
>>> result.avg_waiting
2.0
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Hashable, Iterable, Optional, Sequence

Pid = Hashable
IDLE = None  # pid used for idle Gantt segments


# --------------------------------------------------------------------------
# Data types
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Process:
    """A single CPU-bound job. ``burst`` must be > 0, ``arrival`` >= 0."""

    pid: Pid
    arrival: float = 0
    burst: float = 1
    priority: int = 0

    def __post_init__(self) -> None:
        if self.burst <= 0:
            raise ValueError(f"burst must be > 0, got {self.burst!r}")
        if self.arrival < 0:
            raise ValueError(f"arrival must be >= 0, got {self.arrival!r}")


@dataclass(frozen=True)
class Segment:
    """One contiguous slice of the Gantt chart. ``pid is None`` = idle."""

    pid: Optional[Pid]
    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start

    @property
    def is_idle(self) -> bool:
        return self.pid is None


@dataclass(frozen=True)
class ProcessMetrics:
    pid: Pid
    arrival: float
    burst: float
    first_start: float
    completion: float

    @property
    def turnaround(self) -> float:
        return self.completion - self.arrival

    @property
    def waiting(self) -> float:
        return self.turnaround - self.burst

    @property
    def response(self) -> float:
        return self.first_start - self.arrival


@dataclass
class ScheduleResult:
    algorithm: str
    segments: list[Segment]
    metrics: dict[Pid, ProcessMetrics]

    # -- aggregate metrics -------------------------------------------------
    def _avg(self, attr: str) -> float:
        if not self.metrics:
            return 0.0
        return sum(getattr(m, attr) for m in self.metrics.values()) / len(self.metrics)

    @property
    def avg_turnaround(self) -> float:
        return self._avg("turnaround")

    @property
    def avg_waiting(self) -> float:
        return self._avg("waiting")

    @property
    def avg_response(self) -> float:
        return self._avg("response")

    @property
    def makespan(self) -> float:
        """Time from 0 until the last process completes."""
        return self.segments[-1].end if self.segments else 0

    @property
    def busy_time(self) -> float:
        return sum(s.duration for s in self.segments if not s.is_idle)

    @property
    def idle_time(self) -> float:
        return sum(s.duration for s in self.segments if s.is_idle)

    @property
    def cpu_utilization(self) -> float:
        """Fraction of the makespan the CPU was busy, in [0, 1]."""
        return self.busy_time / self.makespan if self.makespan else 0.0

    @property
    def throughput(self) -> float:
        """Processes completed per unit time."""
        return len(self.metrics) / self.makespan if self.makespan else 0.0

    @property
    def context_switches(self) -> int:
        """Transitions between two different non-idle pids."""
        busy = [s.pid for s in self.segments if not s.is_idle]
        return sum(1 for a, b in zip(busy, busy[1:]) if a != b)

    # -- presentation ------------------------------------------------------
    def gantt_str(self) -> str:
        """e.g. ``| P1 | P2 | IDLE | P3 |``"""
        if not self.segments:
            return "|"
        cells = " | ".join("IDLE" if s.is_idle else str(s.pid) for s in self.segments)
        return f"| {cells} |"

    def gantt_timeline(self) -> str:
        """Two-line Gantt chart with start/end times under the boundaries."""
        if not self.segments:
            return "|"
        cells = [("IDLE" if s.is_idle else str(s.pid)) for s in self.segments]
        widths = [max(len(c) + 2, len(_fmt(s.end)) + 1) for c, s in zip(cells, self.segments)]
        top = "|" + "|".join(c.center(w) for c, w in zip(cells, widths)) + "|"
        times = [_fmt(self.segments[0].start)] + [_fmt(s.end) for s in self.segments]
        bottom = times[0]
        pos = len(bottom)
        for w, t in zip(widths, times[1:]):
            target = pos + w + 1 - len(t)  # right-align under the boundary
            bottom += " " * max(1, target - len(bottom)) + t
            pos += w + 1
        return top + "\n" + bottom

    def summary(self) -> str:
        lines = [
            f"{self.algorithm}: {self.gantt_str()}",
            f"  avg turnaround={self.avg_turnaround:.2f}  "
            f"avg waiting={self.avg_waiting:.2f}  "
            f"avg response={self.avg_response:.2f}",
            f"  makespan={_fmt(self.makespan)}  utilization={self.cpu_utilization:.1%}  "
            f"throughput={self.throughput:.3f}/unit  "
            f"context switches={self.context_switches}",
        ]
        return "\n".join(lines)


def _fmt(x: float) -> str:
    return str(int(x)) if float(x).is_integer() else f"{x:g}"


# --------------------------------------------------------------------------
# Internal engine helpers
# --------------------------------------------------------------------------

def _validate(processes: Sequence[Process]) -> list[Process]:
    procs = list(processes)
    seen: set[Pid] = set()
    for p in procs:
        if p.pid in seen:
            raise ValueError(f"duplicate pid: {p.pid!r}")
        seen.add(p.pid)
    return procs


def _build_result(algorithm: str, procs: Sequence[Process],
                  raw_segments: list[Segment]) -> ScheduleResult:
    """Merge adjacent same-pid segments, trim trailing idle, compute metrics."""
    merged: list[Segment] = []
    for seg in raw_segments:
        if seg.duration <= 0:
            continue
        if merged and merged[-1].pid == seg.pid and merged[-1].end == seg.start:
            merged[-1] = Segment(seg.pid, merged[-1].start, seg.end)
        else:
            merged.append(seg)
    while merged and merged[-1].is_idle:
        merged.pop()

    by_pid = {p.pid: p for p in procs}
    first_start: dict[Pid, float] = {}
    completion: dict[Pid, float] = {}
    for seg in merged:
        if seg.is_idle:
            continue
        first_start.setdefault(seg.pid, seg.start)
        completion[seg.pid] = seg.end
    metrics = {
        pid: ProcessMetrics(pid, p.arrival, p.burst, first_start[pid], completion[pid])
        for pid, p in by_pid.items()
    }
    return ScheduleResult(algorithm, merged, metrics)


def _nonpreemptive(processes: Iterable[Process], algorithm: str, key) -> ScheduleResult:
    """Shared engine for FCFS / SJF / non-preemptive Priority.

    ``key(process)`` orders the ready queue; smallest runs first.
    """
    procs = _validate(list(processes))
    pending = sorted(procs, key=lambda p: (p.arrival, str(p.pid)))
    segments: list[Segment] = []
    time = 0.0
    idx = 0
    ready: list[Process] = []
    while idx < len(pending) or ready:
        while idx < len(pending) and pending[idx].arrival <= time:
            ready.append(pending[idx])
            idx += 1
        if not ready:  # CPU idles until the next arrival
            nxt = pending[idx].arrival
            segments.append(Segment(IDLE, time, nxt))
            time = nxt
            continue
        ready.sort(key=key)
        proc = ready.pop(0)
        segments.append(Segment(proc.pid, time, time + proc.burst))
        time += proc.burst
    return _build_result(algorithm, procs, segments)


def _preemptive(processes: Iterable[Process], algorithm: str, key) -> ScheduleResult:
    """Shared event-driven engine for SRTF / preemptive Priority.

    ``key(process, remaining)`` orders candidates; smallest runs. The
    running process is only preempted at an arrival instant, and only by
    a strictly better key, so equal-key arrivals never cause churn.
    """
    procs = _validate(list(processes))
    remaining = {p.pid: float(p.burst) for p in procs}
    by_pid = {p.pid: p for p in procs}
    pending = sorted(procs, key=lambda p: (p.arrival, str(p.pid)))
    segments: list[Segment] = []
    time = 0.0
    idx = 0
    ready: list[Pid] = []  # arrived, unfinished pids

    def admit() -> None:
        nonlocal idx
        while idx < len(pending) and pending[idx].arrival <= time:
            ready.append(pending[idx].pid)
            idx += 1

    while ready or idx < len(pending):
        admit()
        if not ready:
            nxt = pending[idx].arrival
            segments.append(Segment(IDLE, time, nxt))
            time = nxt
            continue
        current = min(ready, key=lambda pid: key(by_pid[pid], remaining[pid]))
        # Run until completion or the next arrival, whichever is sooner.
        run_until = time + remaining[current]
        if idx < len(pending):
            run_until = min(run_until, pending[idx].arrival)
        run = run_until - time
        segments.append(Segment(current, time, run_until))
        remaining[current] -= run
        time = run_until
        if remaining[current] <= 0:
            ready.remove(current)
    return _build_result(algorithm, procs, segments)


# --------------------------------------------------------------------------
# Public algorithms
# --------------------------------------------------------------------------

def fcfs(processes: Iterable[Process]) -> ScheduleResult:
    """First-Come, First-Served (non-preemptive, arrival order)."""
    return _nonpreemptive(processes, "FCFS",
                          key=lambda p: (p.arrival, str(p.pid)))


def sjf(processes: Iterable[Process]) -> ScheduleResult:
    """Shortest Job First (non-preemptive)."""
    return _nonpreemptive(processes, "SJF",
                          key=lambda p: (p.burst, p.arrival, str(p.pid)))


def srtf(processes: Iterable[Process]) -> ScheduleResult:
    """Shortest Remaining Time First (preemptive SJF)."""
    return _preemptive(processes, "SRTF",
                       key=lambda p, rem: (rem, p.arrival, str(p.pid)))


def priority(processes: Iterable[Process], preemptive: bool = False) -> ScheduleResult:
    """Priority scheduling; lower ``priority`` number wins.

    Ties fall back to arrival order, then pid.
    """
    if preemptive:
        return _preemptive(processes, "Priority (preemptive)",
                           key=lambda p, rem: (p.priority, p.arrival, str(p.pid)))
    return _nonpreemptive(processes, "Priority",
                          key=lambda p: (p.priority, p.arrival, str(p.pid)))


def round_robin(processes: Iterable[Process], quantum: float = 4) -> ScheduleResult:
    """Round Robin with the given time ``quantum`` (> 0).

    Processes arriving exactly when a quantum expires join the queue
    *before* the preempted process re-joins it (the common textbook
    convention).
    """
    if quantum <= 0:
        raise ValueError(f"quantum must be > 0, got {quantum!r}")
    procs = _validate(list(processes))
    remaining = {p.pid: float(p.burst) for p in procs}
    pending = sorted(procs, key=lambda p: (p.arrival, str(p.pid)))
    segments: list[Segment] = []
    queue: deque[Pid] = deque()
    time = 0.0
    idx = 0

    def admit() -> None:
        nonlocal idx
        while idx < len(pending) and pending[idx].arrival <= time:
            queue.append(pending[idx].pid)
            idx += 1

    while queue or idx < len(pending):
        admit()
        if not queue:
            nxt = pending[idx].arrival
            segments.append(Segment(IDLE, time, nxt))
            time = nxt
            continue
        pid = queue.popleft()
        run = min(quantum, remaining[pid])
        segments.append(Segment(pid, time, time + run))
        remaining[pid] -= run
        time += run
        admit()  # newcomers queue ahead of the preempted process
        if remaining[pid] > 0:
            queue.append(pid)
    return _build_result(f"Round Robin (q={_fmt(quantum)})", procs, segments)


def mlfq(processes: Iterable[Process],
         quanta: Sequence[float] = (8, 16, 32),
         boost_interval: Optional[float] = None) -> ScheduleResult:
    """Multi-Level Feedback Queue.

    * New jobs enter the top queue (level 0, smallest quantum).
    * A job that uses its whole quantum is demoted one level (the
      bottom queue is effectively Round Robin with its own quantum).
    * A job that finishes / would block keeps its level — here, jobs
      only leave by finishing, so demotion is the only movement down.
    * Higher queues always preempt lower ones: if a job arrives (or is
      boosted) into a higher queue while a lower-queue job runs, the
      running job is preempted at that instant and returns to the head
      of its own queue with its remaining quantum intact.
    * ``boost_interval``: if set, every ``boost_interval`` time units
      all waiting jobs move back to the top queue (anti-starvation,
      à la OSTEP Rule 5). The running job is not interrupted by a boost
      unless a boosted job lands in a strictly higher queue.
    """
    if not quanta or any(q <= 0 for q in quanta):
        raise ValueError("quanta must be a non-empty sequence of positive numbers")
    if boost_interval is not None and boost_interval <= 0:
        raise ValueError("boost_interval must be > 0")
    procs = _validate(list(processes))
    levels = len(quanta)
    remaining = {p.pid: float(p.burst) for p in procs}
    level_of = {p.pid: 0 for p in procs}
    quantum_left = {p.pid: float(quanta[0]) for p in procs}
    queues: list[deque[Pid]] = [deque() for _ in range(levels)]
    pending = sorted(procs, key=lambda p: (p.arrival, str(p.pid)))
    segments: list[Segment] = []
    time = 0.0
    idx = 0
    next_boost = boost_interval  # absolute time of next boost, or None

    def admit() -> None:
        nonlocal idx
        while idx < len(pending) and pending[idx].arrival <= time:
            pid = pending[idx].pid
            level_of[pid] = 0
            quantum_left[pid] = float(quanta[0])
            queues[0].append(pid)
            idx += 1

    def any_ready() -> bool:
        return any(queues)

    def boost() -> None:
        for lvl in range(1, levels):
            while queues[lvl]:
                pid = queues[lvl].popleft()
                level_of[pid] = 0
                quantum_left[pid] = float(quanta[0])
                queues[0].append(pid)

    while any_ready() or idx < len(pending):
        admit()
        if not any_ready():
            nxt = pending[idx].arrival
            segments.append(Segment(IDLE, time, nxt))
            time = nxt
            if next_boost is not None:
                while next_boost <= time:
                    next_boost += boost_interval
            continue

        lvl = next(i for i in range(levels) if queues[i])
        pid = queues[lvl].popleft()

        # How long may this job run before something can preempt it?
        run = min(remaining[pid], quantum_left[pid])
        horizon = time + run
        if idx < len(pending):  # next arrival enters level 0
            horizon = min(horizon, pending[idx].arrival) if lvl > 0 else horizon
        if next_boost is not None and lvl > 0:
            horizon = min(horizon, next_boost)
        run = horizon - time
        if run <= 0:  # boost/arrival exactly now: handle it, then retry
            if next_boost is not None and time >= next_boost:
                queues[lvl].appendleft(pid)
                boost()
                while next_boost <= time:
                    next_boost += boost_interval
                continue
            queues[lvl].appendleft(pid)
            admit()
            continue

        segments.append(Segment(pid, time, time + run))
        remaining[pid] -= run
        quantum_left[pid] -= run
        time += run
        admit()

        boosted = False
        if next_boost is not None and time >= next_boost:
            boost()  # waiting jobs only; the runner is handled below
            boosted = True
            while next_boost <= time:
                next_boost += boost_interval

        if remaining[pid] <= 0:
            continue  # finished
        if quantum_left[pid] <= 0:
            # Demote (or stay at the bottom) with a fresh quantum.
            new_lvl = min(lvl + 1, levels - 1)
            level_of[pid] = new_lvl
            quantum_left[pid] = float(quanta[new_lvl])
            queues[new_lvl].append(pid)
        elif boosted and lvl > 0:
            # Boost lifts the preempted runner too.
            level_of[pid] = 0
            quantum_left[pid] = float(quanta[0])
            queues[0].append(pid)
        else:
            # Preempted by a higher-queue arrival: back to head of queue,
            # remaining quantum preserved.
            queues[lvl].appendleft(pid)

    name = "MLFQ (quanta=" + ",".join(_fmt(q) for q in quanta)
    if boost_interval is not None:
        name += f", boost={_fmt(boost_interval)}"
    name += ")"
    return _build_result(name, procs, segments)


# Convenience registry: name -> callable(processes) with default params.
ALGORITHMS = {
    "fcfs": fcfs,
    "sjf": sjf,
    "srtf": srtf,
    "rr": round_robin,
    "priority": priority,
    "priority_preemptive": lambda ps: priority(ps, preemptive=True),
    "mlfq": mlfq,
}


def compare(processes: Iterable[Process],
            algorithms: Optional[Iterable[str]] = None) -> list[ScheduleResult]:
    """Run several algorithms on the same workload, best avg waiting first."""
    procs = list(processes)
    names = list(algorithms) if algorithms is not None else list(ALGORITHMS)
    results = [ALGORITHMS[name](procs) for name in names]
    return sorted(results, key=lambda r: r.avg_waiting)
