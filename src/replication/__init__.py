"""Deterministic primary/replica replication simulation (stdlib only).

Honest scope: this is a teaching/lab model of log shipping, commit
quorums, term/vote elections, lease fencing and read routing on a
discrete tick clock.  It is not a database: no persistence, no real
networking, no transactions beyond single-key writes.
"""
from .cluster import Cluster
from .model import (LeaseExpiredError, LogEntry, NoPrimaryError, Node,
                    ReadResult, ReplicationError, ReplicationMode, Role,
                    Session, StaleReadError, WriteResult)

__all__ = [
    "Cluster", "LeaseExpiredError", "LogEntry", "NoPrimaryError", "Node",
    "ReadResult", "ReplicationError", "ReplicationMode", "Role",
    "Session", "StaleReadError", "WriteResult",
]
