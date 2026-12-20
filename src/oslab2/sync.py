"""Synchronization: deterministic simulations of semaphore / mutex /
condition variables, producer-consumer, dining philosophers and
readers-writers, plus real threaded versions. Pure stdlib.

The ``Sim*`` classes are step-driven (no threads, no races): an actor that
cannot proceed is queued FIFO and reported as blocked; a release reports
which actor was woken. That makes deadlock / starvation scenarios exactly
reproducible in tests. The threaded classes (``BoundedBuffer``, ``RWLock``,
``dine_threaded``) use real ``threading`` primitives for end-to-end checks.
"""
from __future__ import annotations

import threading
from collections import deque
from contextlib import contextmanager


# --------------------------------------------------------------------------
# Deterministic primitives
# --------------------------------------------------------------------------
class SimSemaphore:
    """Counting semaphore with FIFO wait queue (no barging)."""

    def __init__(self, value: int = 1, name: str = "sem"):
        if value < 0:
            raise ValueError("semaphore value must be >= 0")
        self.value = value
        self.name = name
        self.waiters: deque[str] = deque()
        self.holders: dict[str, int] = {}

    def acquire(self, actor: str) -> bool:
        """True if granted immediately, False if actor must block."""
        if self.value > 0 and not self.waiters:
            self.value -= 1
            self.holders[actor] = self.holders.get(actor, 0) + 1
            return True
        if actor not in self.waiters:
            self.waiters.append(actor)
        return False

    def try_acquire(self, actor: str) -> bool:
        if self.value > 0 and not self.waiters:
            return self.acquire(actor)
        return False

    def release(self, actor: str | None = None) -> str | None:
        """Release one unit; returns the woken waiter (granted directly,
        value unchanged) or None if the value simply increments."""
        if actor is not None and self.holders.get(actor, 0) > 0:
            self.holders[actor] -= 1
            if self.holders[actor] == 0:
                del self.holders[actor]
        if self.waiters:
            woken = self.waiters.popleft()
            self.holders[woken] = self.holders.get(woken, 0) + 1
            return woken
        self.value += 1
        return None


class SimMutex:
    """Non-reentrant mutex with FIFO wait queue and ownership checking."""

    def __init__(self, name: str = "mutex"):
        self.name = name
        self.owner: str | None = None
        self.waiters: deque[str] = deque()

    @property
    def locked(self) -> bool:
        return self.owner is not None

    def acquire(self, actor: str) -> bool:
        if self.owner is None and not self.waiters:
            self.owner = actor
            return True
        if self.owner == actor:
            raise RuntimeError(f"{actor} already holds {self.name} (non-reentrant)")
        if actor not in self.waiters:
            self.waiters.append(actor)
        return False

    def try_acquire(self, actor: str) -> bool:
        if self.owner is None and not self.waiters:
            self.owner = actor
            return True
        return False

    def release(self, actor: str) -> str | None:
        if self.owner != actor:
            raise RuntimeError(f"{actor} cannot release {self.name} owned by {self.owner}")
        if self.waiters:
            self.owner = self.waiters.popleft()
            return self.owner
        self.owner = None
        return None


class SimCondition:
    """Condition variable paired with a SimMutex (Mesa semantics: a woken
    waiter must re-acquire the mutex and re-check its predicate)."""

    def __init__(self, mutex: SimMutex, name: str = "cond"):
        self.mutex = mutex
        self.name = name
        self.waiters: deque[str] = deque()

    def wait(self, actor: str) -> str | None:
        """Atomically release mutex and block. Returns actor woken by the
        mutex release, if any."""
        if self.mutex.owner != actor:
            raise RuntimeError(f"{actor} waits on {self.name} without holding mutex")
        self.waiters.append(actor)
        return self.mutex.release(actor)

    def signal(self) -> str | None:
        """Wake one waiter: it joins the mutex queue (or takes it if free).
        Returns the signalled actor, or None if nobody waits (signal lost,
        as with real condition variables)."""
        if not self.waiters:
            return None
        actor = self.waiters.popleft()
        if self.mutex.owner is None and not self.mutex.waiters:
            self.mutex.owner = actor
        else:
            self.mutex.waiters.append(actor)
        return actor

    def broadcast(self) -> list[str]:
        out = []
        while self.waiters:
            out.append(self.signal())
        return out


# --------------------------------------------------------------------------
# Producer-consumer (bounded buffer)
# --------------------------------------------------------------------------
class ProducerConsumerSim:
    """Classic empty/full semaphore + mutex solution, step-driven.

    A blocked producer/consumer is queued with its pending operation; when
    a counterpart frees space / adds an item, the scheduler completes the
    pending operation automatically (as a real wakeup would). Items handed
    to previously-blocked consumers land in ``delivered[actor]``.
    """

    def __init__(self, capacity: int):
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.capacity = capacity
        self.buffer: deque = deque()
        self.empty = SimSemaphore(capacity, "empty")
        self.full = SimSemaphore(0, "full")
        self.mutex = SimMutex("buffer-mutex")
        self.pending_producers: deque = deque()   # (actor, item)
        self.pending_consumers: deque = deque()   # actor
        self.delivered: dict[str, list] = {}
        self.trace: list[str] = []

    def _sync_semaphores(self):
        self.empty.value = self.capacity - len(self.buffer)
        self.full.value = len(self.buffer)

    def _pump(self):
        """Complete pending ops while progress is possible (FIFO)."""
        progress = True
        while progress:
            progress = False
            while self.buffer and self.pending_consumers:
                actor = self.pending_consumers.popleft()
                item = self.buffer.popleft()
                self.delivered.setdefault(actor, []).append(item)
                self.trace.append(f"{actor} woke and consumed {item!r}")
                progress = True
            while len(self.buffer) < self.capacity and self.pending_producers:
                actor, item = self.pending_producers.popleft()
                self.buffer.append(item)
                self.trace.append(f"{actor} woke and produced {item!r}")
                progress = True
        self._sync_semaphores()

    def produce(self, actor: str, item) -> bool:
        if self.pending_producers or len(self.buffer) >= self.capacity:
            self.pending_producers.append((actor, item))
            self.trace.append(f"{actor} blocks (buffer full)")
            return False
        self.buffer.append(item)
        self.trace.append(f"{actor} produced {item!r}")
        self._pump()
        return True

    def consume(self, actor: str):
        """Returns the item, or None if the consumer blocks (buffer empty);
        a blocked consumer later receives its item via ``delivered``."""
        if self.pending_consumers or not self.buffer:
            self.pending_consumers.append(actor)
            self.trace.append(f"{actor} blocks (buffer empty)")
            return None
        item = self.buffer.popleft()
        self.trace.append(f"{actor} consumed {item!r}")
        self._pump()
        return item


class BoundedBuffer:
    """Threaded bounded buffer on a Condition (monitor style)."""

    def __init__(self, capacity: int):
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.capacity = capacity
        self._buf: deque = deque()
        self._cond = threading.Condition()
        self._closed = False
        self.max_occupancy = 0

    def put(self, item) -> None:
        with self._cond:
            while len(self._buf) >= self.capacity and not self._closed:
                self._cond.wait()
            if self._closed:
                raise RuntimeError("put on closed buffer")
            self._buf.append(item)
            self.max_occupancy = max(self.max_occupancy, len(self._buf))
            self._cond.notify_all()

    def get(self):
        with self._cond:
            while not self._buf and not self._closed:
                self._cond.wait()
            if not self._buf:
                raise StopIteration
            item = self._buf.popleft()
            self._cond.notify_all()
            return item

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    def __len__(self) -> int:
        with self._cond:
            return len(self._buf)


# --------------------------------------------------------------------------
# Dining philosophers
# --------------------------------------------------------------------------
class DiningPhilosophersSim:
    """Step-driven philosophers. Each ``step(p)`` performs one action:
    think->hungry (take first fork), take second fork, eat, release.

    Strategies:
    * ``naive``     — everyone takes left fork first: circular wait possible.
    * ``hierarchy`` — take the lower-numbered fork first: no circular wait.
    * ``waiter``    — at most n-1 philosophers seated (arbitrator semaphore).
    """

    def __init__(self, n: int = 5, strategy: str = "naive"):
        if n < 2:
            raise ValueError("need at least 2 philosophers")
        if strategy not in ("naive", "hierarchy", "waiter"):
            raise ValueError(f"unknown strategy {strategy!r}")
        self.n = n
        self.strategy = strategy
        self.forks: list[str | None] = [None] * n     # owner per fork
        self.state = ["thinking"] * n                  # thinking|hungry|eating
        self.held: list[list[int]] = [[] for _ in range(n)]
        self.meals = [0] * n
        self.seats = SimSemaphore(n - 1, "seats") if strategy == "waiter" else None
        self.seated = [False] * n
        self.trace: list[str] = []

    def _fork_order(self, p: int) -> tuple[int, int]:
        left, right = p, (p + 1) % self.n
        if self.strategy == "hierarchy":
            return (min(left, right), max(left, right))
        return (left, right)

    def step(self, p: int) -> str:
        name = f"P{p}"
        if self.state[p] == "thinking":
            if self.seats is not None and not self.seated[p]:
                if name in self.seats.holders:
                    self.seated[p] = True       # woken waiter: seat granted
                elif not self.seats.acquire(name):
                    return f"{name} waits for a seat"
                else:
                    self.seated[p] = True
            self.state[p] = "hungry"
            return self._take(p, self._fork_order(p)[0])
        if self.state[p] == "hungry":
            first, second = self._fork_order(p)
            if first not in self.held[p]:
                return self._take(p, first)
            if second not in self.held[p]:
                return self._take(p, second)
            self.state[p] = "eating"
            self.meals[p] += 1
            self.trace.append(f"{name} eats (meal {self.meals[p]})")
            return f"{name} eats"
        # eating -> release both forks, think
        for f in self.held[p]:
            self.forks[f] = None
        self.held[p] = []
        self.state[p] = "thinking"
        if self.seats is not None and self.seated[p]:
            self.seated[p] = False
            self.seats.release(name)
        return f"{name} releases forks, thinks"

    def _take(self, p: int, fork: int) -> str:
        if self.forks[fork] is None:
            self.forks[fork] = f"P{p}"
            self.held[p].append(fork)
            return f"P{p} takes fork {fork}"
        return f"P{p} waits for fork {fork} (held by {self.forks[fork]})"

    def is_deadlocked(self) -> bool:
        """All hungry, each holding exactly one fork, nobody can proceed."""
        return all(s == "hungry" for s in self.state) and \
            all(len(h) == 1 for h in self.held)

    def run(self, rounds: int = 100) -> dict:
        """Round-robin steps; stops early on deadlock."""
        for r in range(rounds):
            for p in range(self.n):
                self.step(p)
            if self.is_deadlocked():
                return {"deadlocked": True, "rounds": r + 1, "meals": list(self.meals)}
        return {"deadlocked": self.is_deadlocked(), "rounds": rounds,
                "meals": list(self.meals)}


def dine_threaded(n: int = 5, meals_each: int = 20, timeout: float = 10.0) -> list[int]:
    """Real threads + fork locks with resource-hierarchy ordering."""
    forks = [threading.Lock() for _ in range(n)]
    meals = [0] * n

    def philosopher(p: int):
        left, right = p, (p + 1) % n
        first, second = min(left, right), max(left, right)
        for _ in range(meals_each):
            with forks[first]:
                with forks[second]:
                    meals[p] += 1

    threads = [threading.Thread(target=philosopher, args=(p,)) for p in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout)
    if any(t.is_alive() for t in threads):
        raise RuntimeError("philosophers deadlocked (thread still alive)")
    return meals


# --------------------------------------------------------------------------
# Readers-writers
# --------------------------------------------------------------------------
class ReadersWritersSim:
    """Policies: reader_pref (writers may starve), writer_pref (readers may
    starve), fair (FIFO queue; consecutive readers at the front batch)."""

    def __init__(self, policy: str = "fair"):
        if policy not in ("reader_pref", "writer_pref", "fair"):
            raise ValueError(f"unknown policy {policy!r}")
        self.policy = policy
        self.active_readers: set[str] = set()
        self.active_writer: str | None = None
        self.queue: deque[tuple[str, str]] = deque()   # (actor, 'read'|'write')

    def _can_grant(self, actor: str, kind: str) -> bool:
        if kind == "read":
            if self.active_writer is not None:
                return False
            if self.policy == "reader_pref":
                return True
            if self.policy == "writer_pref":
                return not any(k == "write" for _, k in self.queue)
            # fair: no writer queued ahead of this reader
            for a, k in self.queue:
                if a == actor:
                    break
                if k == "write":
                    return False
            return True
        # write
        if self.active_writer is not None or self.active_readers:
            return False
        if self.policy == "fair":
            return not self.queue or self.queue[0][0] == actor
        return True

    def acquire_read(self, actor: str) -> bool:
        if (actor, "read") not in self.queue:
            self.queue.append((actor, "read"))
        return self._try_grant(actor, "read")

    def acquire_write(self, actor: str) -> bool:
        if (actor, "write") not in self.queue:
            self.queue.append((actor, "write"))
        return self._try_grant(actor, "write")

    def _try_grant(self, actor: str, kind: str) -> bool:
        if not self._can_grant(actor, kind):
            return False
        self.queue.remove((actor, kind))
        if kind == "read":
            self.active_readers.add(actor)
        else:
            self.active_writer = actor
        return True

    def release(self, actor: str) -> list[str]:
        """Release and grant whoever can now proceed (FIFO scan).
        Returns actors granted."""
        if actor in self.active_readers:
            self.active_readers.discard(actor)
        elif self.active_writer == actor:
            self.active_writer = None
        else:
            raise RuntimeError(f"{actor} holds no lock")
        granted = []
        progress = True
        while progress:
            progress = False
            for actor2, kind in list(self.queue):
                if self._can_grant(actor2, kind):
                    self._try_grant(actor2, kind)
                    granted.append(actor2)
                    progress = True
                    if kind == "write":
                        return granted
        return granted


class RWLock:
    """Threaded readers-writers lock (writer-preference via Condition)."""

    def __init__(self):
        self._cond = threading.Condition()
        self._readers = 0
        self._writer = False
        self._writers_waiting = 0
        self.max_concurrent_readers = 0
        self.writer_violations = 0     # writer active while readers active

    @contextmanager
    def read_lock(self):
        with self._cond:
            while self._writer or self._writers_waiting:
                self._cond.wait()
            self._readers += 1
            self.max_concurrent_readers = max(self.max_concurrent_readers, self._readers)
        try:
            yield
        finally:
            with self._cond:
                self._readers -= 1
                if self._readers == 0:
                    self._cond.notify_all()

    @contextmanager
    def write_lock(self):
        with self._cond:
            self._writers_waiting += 1
            try:
                while self._writer or self._readers:
                    self._cond.wait()
            finally:
                self._writers_waiting -= 1
            self._writer = True
            if self._readers:
                self.writer_violations += 1
        try:
            yield
        finally:
            with self._cond:
                self._writer = False
                self._cond.notify_all()
