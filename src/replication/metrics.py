"""Lag and latency statistics for the replication simulation."""
from __future__ import annotations

import math
from dataclasses import dataclass


def percentile(samples: list, pct: float) -> float:
    """Nearest-rank percentile; 0.0 for an empty sample set."""
    if not samples:
        return 0.0
    ordered = sorted(samples)
    rank = max(1, math.ceil(pct / 100.0 * len(ordered)))
    return float(ordered[min(rank, len(ordered)) - 1])


def summarise(samples: list) -> dict:
    """Mean / p50 / p95 / p99 / max summary of a sample list (ticks)."""
    if not samples:
        return {"count": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0,
                "p99": 0.0, "max": 0.0}
    return {
        "count": len(samples),
        "mean": round(sum(samples) / len(samples), 3),
        "p50": percentile(samples, 50),
        "p95": percentile(samples, 95),
        "p99": percentile(samples, 99),
        "max": float(max(samples)),
    }


@dataclass(frozen=True)
class ReplicaLag:
    node_id: int
    alive: bool
    applied_lsn: int
    commit_lsn: int
    lag_entries: int        # primary last LSN - replica applied LSN
    lag_bytes: int          # bytes of log the replica has not applied
    lag_ticks: int          # age of the oldest unapplied entry (0 if none)
    ack_delay_mean: float   # mean primary->replica->primary ack delay
    ack_delay_p95: float

    def as_dict(self) -> dict:
        return {
            "node_id": self.node_id,
            "alive": self.alive,
            "applied_lsn": self.applied_lsn,
            "commit_lsn": self.commit_lsn,
            "lag_entries": self.lag_entries,
            "lag_bytes": self.lag_bytes,
            "lag_ticks": self.lag_ticks,
            "ack_delay_mean": self.ack_delay_mean,
            "ack_delay_p95": self.ack_delay_p95,
        }
