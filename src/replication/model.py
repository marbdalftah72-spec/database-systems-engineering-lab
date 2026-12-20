"""Core data model for the deterministic primary/replica simulation.

Time is measured in discrete *ticks*, never wall-clock seconds.  That makes
every run reproducible: the same seed and the same sequence of operations
produce byte-for-byte identical event logs, lag samples and election
outcomes.  A tick is an abstract unit -- read it as "one network step" --
so latencies reported by this package are in ticks throughout.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class ReplicationMode(Enum):
    """How many acknowledgements a write needs before it is committed.

    ASYNC   -- commit on the primary alone, ship the log in the background.
               Fastest, but acknowledged writes can be lost on failover.
    QUORUM  -- commit once a majority (primary included) has the entry.
               Survives any minority failure with zero committed loss.
    SYNC    -- commit only once *every* configured replica has the entry.
               Strongest, but one dead replica blocks all writes.
    """

    ASYNC = "async"
    QUORUM = "quorum"
    SYNC = "sync"

    @classmethod
    def parse(cls, value: "str | ReplicationMode") -> "ReplicationMode":
        if isinstance(value, cls):
            return value
        return cls(str(value).lower())


class Role(Enum):
    PRIMARY = "primary"
    REPLICA = "replica"
    CANDIDATE = "candidate"
    DOWN = "down"


class ReplicationError(Exception):
    """Base class for simulation errors."""


class NoPrimaryError(ReplicationError):
    """No node currently holds a valid primary lease."""


class LeaseExpiredError(NoPrimaryError):
    """The old primary lost quorum contact and is fenced off."""


class StaleReadError(ReplicationError):
    """No reachable node is fresh enough for the requested consistency."""


@dataclass(frozen=True)
class LogEntry:
    """One write-ahead-log record.  ``lsn`` is 1-based and gap-free."""

    lsn: int
    term: int
    key: str
    value: str
    client_id: str
    seq: int          # per-client sequence number
    tick: int         # tick at which the primary appended the entry

    @property
    def size_bytes(self) -> int:
        # Fixed framing overhead + payload, for byte-lag accounting.
        return 32 + len(self.key.encode()) + len(self.value.encode())

    def identity(self) -> tuple:
        """What makes two entries at the same LSN 'the same' entry."""
        return (self.term, self.key, self.value)


@dataclass
class Node:
    """A single database node: log, commit pointer, applied state."""

    node_id: int
    role: Role = Role.REPLICA
    term: int = 1
    alive: bool = True
    log: list = field(default_factory=list)          # list[LogEntry]
    commit_index: int = 0                             # highest committed LSN
    applied_index: int = 0                            # highest applied LSN
    kv: dict = field(default_factory=dict)
    voted_for: dict = field(default_factory=dict)     # term -> candidate id
    last_heartbeat_tick: int = 0
    next_election_tick: int = 0
    election: dict | None = None                      # in-flight election
    rewound_entries: int = 0                          # rolled back on rejoin
    last_quorum_contact_tick: int = 0                 # primary lease clock

    # -- log helpers -----------------------------------------------------
    @property
    def last_lsn(self) -> int:
        return len(self.log)

    @property
    def last_log_term(self) -> int:
        return self.log[-1].term if self.log else 0

    def entry_at(self, lsn: int) -> LogEntry | None:
        if 1 <= lsn <= len(self.log):
            return self.log[lsn - 1]
        return None

    def log_freshness(self) -> tuple:
        """Raft-style election restriction key: (last term, last LSN)."""
        return (self.last_log_term, self.last_lsn)

    def apply_committed(self) -> int:
        """Apply committed-but-unapplied entries to the KV state."""
        target = min(self.commit_index, len(self.log))
        applied = 0
        while self.applied_index < target:
            entry = self.log[self.applied_index]
            self.kv[entry.key] = entry.value
            self.applied_index += 1
            applied += 1
        return applied

    def rebuild_state(self) -> None:
        """Re-derive KV state from scratch (after a log truncation)."""
        self.kv = {}
        self.applied_index = 0
        self.commit_index = min(self.commit_index, len(self.log))
        self.apply_committed()

    def truncate_from(self, lsn: int) -> int:
        """Drop every entry at ``lsn`` and beyond; returns entries dropped.

        Entries that had already been applied are counted as *rewound*:
        that is exactly the acknowledged-write loss an async primary can
        suffer when it rejoins after a failover (pg_rewind territory).
        """
        if lsn > len(self.log):
            return 0
        dropped = len(self.log) - lsn + 1
        if self.applied_index >= lsn:
            self.rewound_entries += self.applied_index - lsn + 1
        del self.log[lsn - 1:]
        if self.commit_index > len(self.log):
            self.commit_index = len(self.log)
        self.rebuild_state()
        return dropped


@dataclass(frozen=True)
class WriteResult:
    committed: bool
    lsn: int | None
    term: int | None
    primary_id: int | None
    mode: str
    acks: int
    required_acks: int
    latency_ticks: int
    error: str | None = None


@dataclass(frozen=True)
class ReadResult:
    value: str | None
    key: str
    served_by: int
    applied_lsn: int
    stale_by_entries: int
    waited_ticks: int
    consistency: str


@dataclass
class Session:
    """Per-client session state powering read-your-writes routing."""

    client_id: str
    last_write_lsn: int = 0
    last_read_lsn: int = 0
    write_seq: int = 0

    @property
    def freshness_floor(self) -> int:
        # Read-your-writes + monotonic reads: never serve anything older
        # than the newest LSN this client has written *or* already seen.
        return max(self.last_write_lsn, self.last_read_lsn)
