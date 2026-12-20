"""MVCC version store with snapshot visibility.

Model
-----
Every committed write appends a new :class:`Version` to the key's chain,
stamped with a monotonically increasing *commit timestamp* handed out by
the store.  Deletes append a tombstone version.  Nothing is ever updated
in place, so a reader holding an old snapshot keeps seeing the old value
while writers proceed concurrently -- readers never block writers and
writers never block readers.

Visibility rule: a snapshot taken at timestamp ``T`` sees, for each key,
the newest version with ``commit_ts <= T``; if that version is a
tombstone (or no such version exists) the key is absent in the snapshot.
A transaction's own uncommitted writes are *not* in the store at all --
they live in the transaction's private write buffer (see manager.py) and
are overlaid on snapshot reads there.

The store also remembers which keys changed at each commit timestamp,
which powers write-write conflict detection (first-committer-wins) and
serializable read-set / phantom validation in the manager.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any, Iterable, Mapping


class _Deleted:
    """Sentinel marking a delete in a write set (distinct from value None)."""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return "DELETED"

    def __bool__(self) -> bool:
        return False


DELETED = _Deleted()


@dataclass(frozen=True)
class Version:
    key: str
    value: Any  # None when tombstone
    commit_ts: int
    created_by: int  # transaction id, 0 for seeded data
    deleted: bool = False


class VersionStore:
    """Thread-safe multi-version key/value store."""

    def __init__(self, initial: Mapping[str, Any] | None = None):
        self._lock = threading.RLock()
        self._chains: dict[str, list[Version]] = {}
        self._clock = 0  # last handed-out commit timestamp
        # (commit_ts, changed keys) per commit, ascending; for validation.
        self._commit_log: list[tuple[int, frozenset[str]]] = []
        if initial:
            self.seed(initial)

    # ------------------------------------------------------------------ #
    # timestamps / seeding
    # ------------------------------------------------------------------ #
    def current_ts(self) -> int:
        """Latest commit timestamp; a snapshot taken now reads at this ts."""
        with self._lock:
            return self._clock

    def snapshot(self) -> int:
        return self.current_ts()

    def seed(self, data: Mapping[str, Any]) -> int:
        """Install initial committed data as one commit; returns its ts."""
        return self.commit_write_set(0, dict(data))

    # ------------------------------------------------------------------ #
    # reads
    # ------------------------------------------------------------------ #
    def read_version(self, key: str, snapshot_ts: int) -> Version | None:
        """Newest version of ``key`` visible at ``snapshot_ts`` (or None)."""
        with self._lock:
            visible = None
            for version in self._chains.get(key, ()):
                if version.commit_ts > snapshot_ts:
                    break
                visible = version
            return visible

    def read(self, key: str, snapshot_ts: int) -> Any:
        """Value visible at ``snapshot_ts``; None if absent/deleted."""
        version = self.read_version(key, snapshot_ts)
        if version is None or version.deleted:
            return None
        return version.value

    def exists(self, key: str, snapshot_ts: int) -> bool:
        version = self.read_version(key, snapshot_ts)
        return version is not None and not version.deleted

    def latest(self, key: str) -> Any:
        return self.read(key, self.current_ts())

    def scan(self, prefix: str, snapshot_ts: int) -> dict[str, Any]:
        """All live key/value pairs under ``prefix`` visible at snapshot."""
        with self._lock:
            result = {}
            for key in sorted(self._chains):
                if not key.startswith(prefix):
                    continue
                version = self.read_version(key, snapshot_ts)
                if version is not None and not version.deleted:
                    result[key] = version.value
            return result

    def dump(self, snapshot_ts: int | None = None) -> dict[str, Any]:
        ts = self.current_ts() if snapshot_ts is None else snapshot_ts
        return self.scan("", ts)

    # ------------------------------------------------------------------ #
    # writes
    # ------------------------------------------------------------------ #
    def commit_write_set(
        self, txn_id: int, writes: Mapping[str, Any]
    ) -> int:
        """Atomically install a whole write set; returns the commit ts.

        Values equal to :data:`DELETED` become tombstones.  An empty write
        set still consumes a timestamp only if ``writes`` is non-empty;
        read-only commits return the current clock unchanged.
        """
        with self._lock:
            if not writes:
                return self._clock
            self._clock += 1
            ts = self._clock
            for key in sorted(writes):
                value = writes[key]
                version = Version(
                    key=key,
                    value=None if value is DELETED else value,
                    commit_ts=ts,
                    created_by=txn_id,
                    deleted=value is DELETED,
                )
                self._chains.setdefault(key, []).append(version)
            self._commit_log.append((ts, frozenset(writes)))
            return ts

    # ------------------------------------------------------------------ #
    # conflict / validation support
    # ------------------------------------------------------------------ #
    def modified_after(self, key: str, snapshot_ts: int) -> bool:
        """True if ``key`` has a committed version newer than the snapshot."""
        with self._lock:
            chain = self._chains.get(key, ())
            return bool(chain) and chain[-1].commit_ts > snapshot_ts

    def changed_keys_after(
        self, snapshot_ts: int, prefix: str | None = None
    ) -> set[str]:
        """Keys changed by commits with ts > snapshot (optionally by prefix).

        Used for serializable validation: a phantom is any changed key
        under a scanned prefix; a read-set violation is a changed key the
        transaction read.
        """
        with self._lock:
            changed: set[str] = set()
            for ts, keys in self._commit_log:
                if ts > snapshot_ts:
                    changed.update(keys)
            if prefix is not None:
                changed = {k for k in changed if k.startswith(prefix)}
            return changed

    def first_conflict(
        self, keys: Iterable[str], snapshot_ts: int
    ) -> str | None:
        """First key (sorted, deterministic) modified after the snapshot."""
        for key in sorted(keys):
            if self.modified_after(key, snapshot_ts):
                return key
        return None

    # ------------------------------------------------------------------ #
    # maintenance
    # ------------------------------------------------------------------ #
    def versions(self, key: str) -> list[Version]:
        with self._lock:
            return list(self._chains.get(key, ()))

    def version_count(self) -> int:
        with self._lock:
            return sum(len(chain) for chain in self._chains.values())

    def keys(self) -> list[str]:
        with self._lock:
            return sorted(self._chains)

    def gc(self, oldest_active_snapshot: int) -> int:
        """Drop versions no live snapshot can ever see; return drop count.

        For each key, all versions strictly older than the newest version
        visible at ``oldest_active_snapshot`` are unreachable (every live
        and future snapshot is >= that ts).  A chain whose visible version
        is a tombstone at or before the horizon is dropped entirely.
        Commit-log entries at or before the horizon are pruned too, since
        validation only asks about changes after a live snapshot.
        """
        with self._lock:
            dropped = 0
            for key in list(self._chains):
                chain = self._chains[key]
                visible_idx = -1
                for i, version in enumerate(chain):
                    if version.commit_ts <= oldest_active_snapshot:
                        visible_idx = i
                    else:
                        break
                if visible_idx < 0:
                    continue
                if (
                    chain[visible_idx].deleted
                    and visible_idx == len(chain) - 1
                ):
                    dropped += len(chain)
                    del self._chains[key]
                elif visible_idx > 0:
                    dropped += visible_idx
                    self._chains[key] = chain[visible_idx:]
            self._commit_log = [
                entry for entry in self._commit_log
                if entry[0] > oldest_active_snapshot
            ]
            return dropped
