"""Write-ahead log with checkpointing and redo/undo recovery.

Each record is framed as ``<II`` (payload length, CRC-32 of payload)
followed by a JSON payload.  A torn or corrupt tail -- the classic
crash-mid-append case -- is detected by the length/CRC check and
ignored by :meth:`WAL.read_all`.

Recovery follows the textbook ARIES shape in miniature: redo every
logged update in LSN order, then undo the updates of transactions
that never committed, in reverse LSN order, using their before-images.
"""
from __future__ import annotations

import base64
import json
import os
import struct
import zlib
from dataclasses import dataclass

_FRAME = struct.Struct("<II")

BEGIN, COMMIT, ABORT = "BEGIN", "COMMIT", "ABORT"
PUT, DELETE, CHECKPOINT = "PUT", "DELETE", "CHECKPOINT"


def _enc(value: bytes | None) -> str | None:
    return None if value is None else base64.b64encode(value).decode("ascii")


def _dec(value: str | None) -> bytes | None:
    return None if value is None else base64.b64decode(value.encode("ascii"))


@dataclass
class LogRecord:
    lsn: int
    txn_id: int
    type: str
    key: str | None = None
    before: bytes | None = None   # before-image (None = key was absent)
    after: bytes | None = None    # after-image  (None = key deleted)

    def to_json(self) -> bytes:
        return json.dumps({
            "lsn": self.lsn, "txn": self.txn_id, "type": self.type,
            "key": self.key, "before": _enc(self.before),
            "after": _enc(self.after),
        }).encode("utf-8")

    @classmethod
    def from_json(cls, raw: bytes) -> "LogRecord":
        d = json.loads(raw.decode("utf-8"))
        return cls(lsn=d["lsn"], txn_id=d["txn"], type=d["type"],
                   key=d.get("key"), before=_dec(d.get("before")),
                   after=_dec(d.get("after")))


class WAL:
    def __init__(self, path: str, sync: bool = True):
        self.path = path
        self.sync = sync
        parent = os.path.dirname(os.path.abspath(path))
        os.makedirs(parent, exist_ok=True)
        records = self.read_all() if os.path.exists(path) else []
        snapshot = self._read_snapshot()
        base_lsn = snapshot["next_lsn"] if snapshot else 1
        self._next_lsn = max([base_lsn] + [r.lsn + 1 for r in records])
        self._file = open(path, "ab")

    # -- appending ------------------------------------------------------
    def append(self, record_type: str, txn_id: int, key: str | None = None,
               before: bytes | None = None,
               after: bytes | None = None) -> int:
        record = LogRecord(self._next_lsn, txn_id, record_type, key,
                           before, after)
        payload = record.to_json()
        self._file.write(_FRAME.pack(len(payload), zlib.crc32(payload)))
        self._file.write(payload)
        self._file.flush()
        if self.sync:
            os.fsync(self._file.fileno())
        self._next_lsn += 1
        return record.lsn

    def begin(self, txn_id: int) -> int:
        return self.append(BEGIN, txn_id)

    def commit(self, txn_id: int) -> int:
        return self.append(COMMIT, txn_id)

    def abort(self, txn_id: int) -> int:
        return self.append(ABORT, txn_id)

    def log_put(self, txn_id: int, key: str, before: bytes | None,
                after: bytes) -> int:
        return self.append(PUT, txn_id, key, before, after)

    def log_delete(self, txn_id: int, key: str, before: bytes | None) -> int:
        return self.append(DELETE, txn_id, key, before, None)

    @property
    def next_lsn(self) -> int:
        return self._next_lsn

    # -- reading --------------------------------------------------------
    def read_all(self) -> list[LogRecord]:
        """All intact records; a torn/corrupt tail stops the scan."""
        if not os.path.exists(self.path):
            return []
        records: list[LogRecord] = []
        with open(self.path, "rb") as f:
            while True:
                header = f.read(_FRAME.size)
                if len(header) < _FRAME.size:
                    break
                length, crc = _FRAME.unpack(header)
                payload = f.read(length)
                if len(payload) < length or zlib.crc32(payload) != crc:
                    break
                try:
                    records.append(LogRecord.from_json(payload))
                except (ValueError, KeyError):
                    break
        return records

    # -- checkpoint -----------------------------------------------------
    @property
    def _snapshot_path(self) -> str:
        return self.path + ".checkpoint"

    def _read_snapshot(self) -> dict | None:
        if not os.path.exists(self._snapshot_path):
            return None
        with open(self._snapshot_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def checkpoint(self, state: dict[str, bytes] | None = None) -> int:
        """Snapshot ``state`` (if given), log a checkpoint, truncate the WAL.

        LSNs keep increasing across the truncation: the snapshot records
        the next LSN.  Returns the checkpoint record's LSN.
        """
        lsn = self.append(CHECKPOINT, txn_id=0)
        if state is not None:
            snapshot = {"next_lsn": self._next_lsn,
                        "state": {k: _enc(v) for k, v in state.items()}}
            tmp = self._snapshot_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(snapshot, f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self._snapshot_path)
        self._file.close()
        with open(self.path, "wb"):
            pass
        self._file = open(self.path, "ab")
        return lsn

    # -- recovery -------------------------------------------------------
    def recover(self, initial_state: dict[str, bytes] | None = None
                ) -> dict[str, bytes]:
        state, _ = self.recover_with_report(initial_state)
        return state

    def recover_with_report(self, initial_state=None):
        """Redo all updates, then undo loser (uncommitted) transactions."""
        if initial_state is not None:
            state = dict(initial_state)
        else:
            snapshot = self._read_snapshot()
            state = {k: _dec(v) for k, v in snapshot["state"].items()} \
                if snapshot else {}
        records = self.read_all()
        committed = {r.txn_id for r in records if r.type == COMMIT}
        begun = {r.txn_id for r in records if r.type == BEGIN}
        losers = begun - committed

        redo = undo = 0
        for r in records:                       # redo phase
            if r.type == PUT:
                state[r.key] = r.after
                redo += 1
            elif r.type == DELETE:
                state.pop(r.key, None)
                redo += 1
        for r in reversed(records):             # undo phase
            if r.txn_id in losers and r.type in (PUT, DELETE):
                if r.before is None:
                    state.pop(r.key, None)
                else:
                    state[r.key] = r.before
                undo += 1
        report = {"redo": redo, "undo": undo,
                  "committed": sorted(committed), "losers": sorted(losers),
                  "records": len(records)}
        return state, report

    def close(self) -> None:
        if not self._file.closed:
            self._file.flush()
            self._file.close()

    def __enter__(self) -> "WAL":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
