"""Deadlock: resource-allocation graph, Banker's algorithm, detection and
recovery. Pure stdlib.

* ``ResourceAllocationGraph`` — processes + resource types with instances;
  request edges (P -> R) and assignment edges (R -> P). Cycle detection and
  wait-for-graph reduction (single-instance resources: cycle <=> deadlock).
* ``BankersAlgorithm`` — avoidance: safety algorithm (safe sequence),
  resource-request algorithm with tentative allocation + rollback.
* ``DeadlockDetector`` — detection for multiple instances (Work/Finish
  matrix algorithm, as in Silberschatz) and recovery by victim selection
  (minimum-cost / youngest / fewest-resources) with re-detection loop.
"""
from __future__ import annotations

from dataclasses import dataclass, field


# --------------------------------------------------------------------------
# Resource allocation graph
# --------------------------------------------------------------------------
class ResourceAllocationGraph:
    def __init__(self):
        self.processes: set[str] = set()
        self.resources: dict[str, int] = {}          # name -> total instances
        self.assignment: dict[tuple[str, str], int] = {}  # (proc, res) -> count
        self.requests: dict[tuple[str, str], int] = {}    # (proc, res) -> count

    def add_process(self, p: str) -> None:
        self.processes.add(p)

    def add_resource(self, r: str, instances: int = 1) -> None:
        if instances < 1:
            raise ValueError("instances must be >= 1")
        self.resources[r] = instances

    def available(self, r: str) -> int:
        used = sum(c for (p, res), c in self.assignment.items() if res == r)
        return self.resources[r] - used

    def assign(self, p: str, r: str, count: int = 1) -> bool:
        """Grant if enough instances are free; else record a request edge."""
        self.add_process(p)
        if self.available(r) >= count:
            self.assignment[(p, r)] = self.assignment.get((p, r), 0) + count
            return True
        self.request(p, r, count)
        return False

    def request(self, p: str, r: str, count: int = 1) -> None:
        self.add_process(p)
        self.requests[(p, r)] = self.requests.get((p, r), 0) + count

    def release(self, p: str, r: str, count: int = 1) -> None:
        held = self.assignment.get((p, r), 0)
        if count > held:
            raise ValueError(f"{p} holds {held} of {r}, cannot release {count}")
        if count == held:
            del self.assignment[(p, r)]
        else:
            self.assignment[(p, r)] = held - count

    def held_by(self, p: str) -> dict[str, int]:
        return {r: c for (pp, r), c in self.assignment.items() if pp == p}

    def waiting_for(self, p: str) -> dict[str, int]:
        return {r: c for (pp, r), c in self.requests.items() if pp == p}

    def edges(self) -> list[tuple[str, str, str]]:
        """(from, to, kind): request P->R, assignment R->P."""
        out = [(p, r, "request") for (p, r) in sorted(self.requests)]
        out += [(r, p, "assignment") for (p, r) in sorted(self.assignment)]
        return out

    def wait_for_graph(self) -> dict[str, set[str]]:
        """P -> {Q} when P waits for a resource held by Q (unsatisfiable req)."""
        wfg: dict[str, set[str]] = {p: set() for p in self.processes}
        for (p, r), count in self.requests.items():
            if self.available(r) >= count:
                continue                      # could be granted: not waiting
            for (q, res) in self.assignment:
                if res == r and q != p:
                    wfg[p].add(q)
        return wfg

    def find_cycles(self) -> list[list[str]]:
        """All elementary cycles in the wait-for graph (DFS, canonicalised)."""
        wfg = self.wait_for_graph()
        cycles: set[tuple[str, ...]] = set()

        def dfs(start: str, node: str, path: list[str], seen: set[str]):
            for nxt in wfg.get(node, ()):
                if nxt == start and len(path) >= 2:
                    # canonical rotation: smallest node first
                    i = path.index(min(path))
                    cycles.add(tuple(path[i:] + path[:i]))
                elif nxt not in seen:
                    seen.add(nxt)
                    dfs(start, nxt, path + [nxt], seen)
                    seen.discard(nxt)

        for p in sorted(wfg):
            dfs(p, p, [p], {p})
        return [list(c) for c in sorted(cycles)]

    def deadlocked(self) -> set[str]:
        """Processes in a wait-for cycle. Exact for single-instance
        resources; for multi-instance use DeadlockDetector (a cycle is
        necessary but not sufficient there)."""
        out: set[str] = set()
        for c in self.find_cycles():
            out.update(c)
        return out

    def is_deadlocked(self) -> bool:
        return bool(self.deadlocked())


# --------------------------------------------------------------------------
# Banker's algorithm (avoidance)
# --------------------------------------------------------------------------
@dataclass
class BankerState:
    available: list[int]
    maximum: list[list[int]]
    allocation: list[list[int]]

    @property
    def n(self) -> int:
        return len(self.allocation)

    @property
    def m(self) -> int:
        return len(self.available)

    def need(self) -> list[list[int]]:
        return [[self.maximum[i][j] - self.allocation[i][j]
                 for j in range(self.m)] for i in range(self.n)]


class BankersAlgorithm:
    def __init__(self, available: list[int], maximum: list[list[int]],
                 allocation: list[list[int]]):
        n, m = len(allocation), len(available)
        if len(maximum) != n or any(len(r) != m for r in maximum + allocation):
            raise ValueError("dimension mismatch")
        for i in range(n):
            for j in range(m):
                if allocation[i][j] > maximum[i][j]:
                    raise ValueError(f"allocation[{i}][{j}] exceeds maximum")
                if allocation[i][j] < 0 or maximum[i][j] < 0:
                    raise ValueError("negative values not allowed")
        if any(a < 0 for a in available):
            raise ValueError("negative available")
        self.state = BankerState(list(available),
                                 [list(r) for r in maximum],
                                 [list(r) for r in allocation])

    @property
    def need(self) -> list[list[int]]:
        return self.state.need()

    def is_safe(self, state: BankerState | None = None) -> tuple[bool, list[int]]:
        """Safety algorithm. Returns (safe, safe_sequence)."""
        st = state or self.state
        need = st.need()
        work = list(st.available)
        finish = [False] * st.n
        sequence: list[int] = []
        progress = True
        while progress:
            progress = False
            for i in range(st.n):
                if not finish[i] and all(need[i][j] <= work[j] for j in range(st.m)):
                    for j in range(st.m):
                        work[j] += st.allocation[i][j]
                    finish[i] = True
                    sequence.append(i)
                    progress = True
        return all(finish), sequence

    def request(self, pid: int, req: list[int]) -> tuple[bool, str]:
        """Resource-request algorithm: grant only if the resulting state is
        safe; otherwise roll back and make the process wait."""
        st = self.state
        if len(req) != st.m:
            raise ValueError("request dimension mismatch")
        if any(r < 0 for r in req):
            raise ValueError("negative request")
        need = st.need()
        if any(req[j] > need[pid][j] for j in range(st.m)):
            return False, "error: request exceeds maximum claim"
        if any(req[j] > st.available[j] for j in range(st.m)):
            return False, "wait: resources not available"
        # Tentative allocation.
        trial = BankerState(
            [st.available[j] - req[j] for j in range(st.m)],
            [list(r) for r in st.maximum],
            [list(r) for r in st.allocation])
        for j in range(st.m):
            trial.allocation[pid][j] += req[j]
        safe, seq = self.is_safe(trial)
        if not safe:
            return False, "wait: granting would enter an unsafe state"
        self.state = trial
        return True, f"granted; safe sequence {seq}"

    def release(self, pid: int, rel: list[int]) -> None:
        st = self.state
        for j in range(st.m):
            if rel[j] > st.allocation[pid][j]:
                raise ValueError("release exceeds allocation")
        for j in range(st.m):
            st.allocation[pid][j] -= rel[j]
            st.available[j] += rel[j]

    def finish_process(self, pid: int) -> None:
        """Process terminates: release everything, zero its claim."""
        self.release(pid, list(self.state.allocation[pid]))
        self.state.maximum[pid] = [0] * self.state.m


# --------------------------------------------------------------------------
# Detection + recovery (multiple instances)
# --------------------------------------------------------------------------
@dataclass
class ProcessInfo:
    pid: str
    allocation: list[int]
    request: list[int]
    cost: float = 1.0        # termination cost (work lost)
    start_time: int = 0      # larger = younger


class DeadlockDetector:
    def __init__(self, available: list[int], processes: list[ProcessInfo]):
        self.available = list(available)
        self.processes = {p.pid: p for p in processes}
        self.m = len(available)

    def detect(self) -> set[str]:
        """Work/Finish detection algorithm. Returns deadlocked pids."""
        work = list(self.available)
        finish = {}
        for pid, p in self.processes.items():
            # A process holding nothing cannot be part of a deadlock cycle
            # in the classic algorithm (it is marked finished initially
            # only if it also requests nothing satisfiable... standard:
            # Finish[i] = True iff Allocation[i] == 0).
            finish[pid] = all(a == 0 for a in p.allocation)
        progress = True
        while progress:
            progress = False
            for pid, p in self.processes.items():
                if not finish[pid] and all(p.request[j] <= work[j] for j in range(self.m)):
                    for j in range(self.m):
                        work[j] += p.allocation[j]
                    finish[pid] = True
                    progress = True
        return {pid for pid, done in finish.items() if not done}

    def choose_victim(self, deadlocked: set[str], policy: str = "min_cost") -> str:
        if not deadlocked:
            raise ValueError("no deadlocked processes")
        cands = [self.processes[pid] for pid in deadlocked]
        if policy == "min_cost":
            return min(cands, key=lambda p: (p.cost, p.pid)).pid
        if policy == "youngest":
            return max(cands, key=lambda p: (p.start_time, p.pid)).pid
        if policy == "fewest_resources":
            return min(cands, key=lambda p: (sum(p.allocation), p.pid)).pid
        if policy == "most_resources":
            return max(cands, key=lambda p: (sum(p.allocation), p.pid)).pid
        raise ValueError(f"unknown policy {policy!r}")

    def recover(self, policy: str = "min_cost") -> list[str]:
        """Repeatedly abort one victim (releasing its resources) and
        re-detect, until no deadlock remains. Returns victims in order."""
        victims: list[str] = []
        while True:
            dead = self.detect()
            if not dead:
                return victims
            victim = self.choose_victim(dead, policy)
            p = self.processes.pop(victim)
            for j in range(self.m):
                self.available[j] += p.allocation[j]
            victims.append(victim)

    @classmethod
    def from_rag(cls, rag: ResourceAllocationGraph,
                 costs: dict[str, float] | None = None) -> "DeadlockDetector":
        resources = sorted(rag.resources)
        idx = {r: i for i, r in enumerate(resources)}
        available = [rag.available(r) for r in resources]
        procs = []
        for pid in sorted(rag.processes):
            alloc = [0] * len(resources)
            req = [0] * len(resources)
            for r, c in rag.held_by(pid).items():
                alloc[idx[r]] = c
            for r, c in rag.waiting_for(pid).items():
                req[idx[r]] = c
            procs.append(ProcessInfo(pid, alloc, req,
                                     cost=(costs or {}).get(pid, 1.0)))
        return cls(available, procs)
