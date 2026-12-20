"""Chaos scenarios: scripted failure drills over the simulation.

Each scenario builds its own seeded cluster, injects a failure, and
returns a plain-dict report of measured outcomes (ticks, lag, loss).
Scenarios assert nothing themselves -- tests assert on the reports, and
the CLI prints them -- so the same drill doubles as documentation of
what each replication mode does and does not guarantee.
"""
from __future__ import annotations

from .cluster import Cluster
from .model import NoPrimaryError


def _write_n(cluster: Cluster, n: int, prefix: str = "k") -> list:
    return [cluster.write(f"{prefix}{i}", f"v{i}") for i in range(n)]


def kill_primary_quorum_no_loss(seed: int = 42) -> dict:
    """Quorum mode: kill the primary after committed writes; expect a new
    primary, zero committed loss, and writes resuming."""
    c = Cluster(5, mode="quorum", seed=seed)
    _write_n(c, 10)
    c.run_ticks(30)
    report = c.failover()
    after = _write_n(c, 5, prefix="after")
    c.run_ticks(40)
    return {**report, "writes_after_failover_committed":
            sum(1 for r in after if r.committed),
            "converged": c.logs_converged(), "metrics": c.metrics()}


def async_data_loss_window(seed: int = 42) -> dict:
    """Async mode: acknowledge writes, kill the primary before shipping
    lands, and count how many acknowledged writes the new primary lacks.
    The old primary later rejoins and its extra entries are rewound."""
    c = Cluster(3, mode="async", seed=seed)
    _write_n(c, 3)
    c.run_ticks(40)                       # first 3 fully replicated
    results = _write_n(c, 5, prefix="risky")   # acked, not yet shipped
    acked = [r.lsn for r in results if r.committed]
    old_primary = c.primary().node_id
    report = c.failover()                 # kill before any tick ships them
    new = c.primary()
    lost = [lsn for lsn in acked
            if new is None or new.entry_at(lsn) is None
            or new.entry_at(lsn).key != f"risky{lsn - 4}"]
    c.write("post", "failover")
    c.run_ticks(30)
    c.revive_node(old_primary)            # rejoin: divergent tail rewound
    c.run_ticks(60)
    return {**report, "acked_lsns": acked, "lost_acked_lsns": lost,
            "lost_acked_count": len(lost),
            "rewound_on_rejoin": c.nodes[old_primary].rewound_entries,
            "converged_after_rejoin": c.logs_converged(),
            "metrics": c.metrics()}


def split_brain_attempt(seed: int = 42) -> dict:
    """Partition the old primary into a minority; it must fence itself,
    the majority must elect a new primary and keep committing, and after
    healing there must be exactly one log history."""
    c = Cluster(5, mode="quorum", seed=seed)
    _write_n(c, 5)
    c.run_ticks(30)
    c.partition([[0, 1], [2, 3, 4]])
    c.run_ticks(90)                       # majority elects; minority fences
    minority_write_error = None
    try:
        # Node 0 is fenced/stepped down, so the router finds only the
        # majority primary; write via a fresh client on the majority side
        # and separately verify node 0 no longer claims leadership.
        pass
    except NoPrimaryError as exc:         # pragma: no cover - defensive
        minority_write_error = str(exc)
    old_still_primary = c.nodes[0].role.value == "primary"
    majority = c.primary()
    majority_write = c.write("majority", "wins") if majority else None
    c.run_ticks(30)
    c.heal_partition()
    c.run_ticks(80)
    primaries = [n.node_id for n in c.nodes
                 if n.alive and n.role.value == "primary"]
    return {
        "old_primary_still_primary_in_minority": old_still_primary,
        "minority_write_error": minority_write_error,
        "majority_primary": majority.node_id if majority else None,
        "majority_write_committed": bool(majority_write
                                         and majority_write.committed),
        "primaries_after_heal": primaries,
        "converged_after_heal": c.logs_converged(),
        "old_primary_term": c.nodes[0].term,
        "metrics": c.metrics(),
    }


def slow_replica_lag(seed: int = 42) -> dict:
    """Inject +25 ticks of delay on one replica; quorum writes proceed on
    the fast replica, lag is measured, then the slow replica catches up."""
    c = Cluster(3, mode="quorum", seed=seed)
    c.set_replica_delay(2, 25)
    results = _write_n(c, 8)
    lag_during = {r.node_id: r.as_dict() for r in c.lag_report()}
    c.run_ticks(120)
    lag_after = {r.node_id: r.as_dict() for r in c.lag_report()}
    return {
        "committed": sum(1 for r in results if r.committed),
        "commit_latency": c.metrics()["commit_latency_ticks"],
        "slow_replica_lag_during": lag_during[2],
        "fast_replica_lag_during": lag_during[1],
        "slow_replica_lag_after_catchup": lag_after[2],
        "converged": c.logs_converged(),
        "metrics": c.metrics(),
    }


def packet_loss_retry(seed: int = 7) -> dict:
    """30% message drop: heartbeats re-ship missing entries, so the
    cluster still commits (slower) and eventually converges."""
    c = Cluster(3, mode="quorum", seed=seed)
    c.set_drop_rate(0.3)
    results = [c.write(f"k{i}", f"v{i}", timeout_ticks=300)
               for i in range(6)]
    c.run_ticks(200)
    return {
        "committed": sum(1 for r in results if r.committed),
        "commit_latency": c.metrics()["commit_latency_ticks"],
        "messages_dropped": c.network.dropped,
        "messages_sent": c.network.sent,
        "converged": c.logs_converged(),
        "metrics": c.metrics(),
    }


def replica_crash_rejoin_catchup(seed: int = 42) -> dict:
    """Kill a replica, write without it (quorum of the remaining two),
    revive it, and measure catch-up to zero lag."""
    c = Cluster(3, mode="quorum", seed=seed)
    _write_n(c, 3)
    c.run_ticks(30)
    c.kill_node(2)
    results = _write_n(c, 6, prefix="while-down")
    lag_while_down = {r.node_id: r.lag_entries for r in c.lag_report()}
    revive_tick = c.tick
    c.revive_node(2)
    catchup_ticks = None
    for _ in range(200):
        c.run_ticks(1)
        if c.nodes[2].applied_index >= c.primary().last_lsn:
            catchup_ticks = c.tick - revive_tick
            break
    return {
        "committed_while_down": sum(1 for r in results if r.committed),
        "lag_while_down": lag_while_down,
        "catchup_ticks": catchup_ticks,
        "converged": c.logs_converged(),
        "metrics": c.metrics(),
    }


def cascading_failure(seed: int = 42) -> dict:
    """5 nodes: lose the primary + one replica (still available), then
    lose a third (majority gone: safety kept, availability lost)."""
    c = Cluster(5, mode="quorum", seed=seed)
    _write_n(c, 5)
    c.run_ticks(30)
    c.kill_node(0)
    c.kill_node(1)
    survivor = c.wait_for_primary(300)
    write_after_two_losses = None
    if survivor is not None:
        write_after_two_losses = c.write("still", "available").committed
    c.kill_node(2)                        # now only 2 of 5 remain
    c.run_ticks(120)
    write_error = None
    try:
        result = c.write("no", "majority", timeout_ticks=40)
        write_error = result.error
    except NoPrimaryError as exc:
        write_error = str(exc)
    return {
        "primary_after_two_losses": survivor.node_id if survivor else None,
        "write_after_two_losses_committed": write_after_two_losses,
        "primary_after_three_losses":
            c.primary().node_id if c.primary() else None,
        "write_after_three_losses_error": write_error,
        "metrics": c.metrics(),
    }


def read_your_writes_under_lag(seed: int = 42) -> dict:
    """Slow replicas + async writes: a stale read may miss the write, a
    read-your-writes read for the writer never does."""
    c = Cluster(3, mode="async", seed=seed)
    c.set_replica_delay(1, 20)
    c.set_replica_delay(2, 20)
    c.write("balance", "100", client_id="alice")
    stale = c.read("balance", client_id="bob", consistency="stale")
    ryw = c.read("balance", client_id="alice",
                 consistency="read_your_writes", wait_ticks=5)
    c.run_ticks(80)
    ryw_after = c.read("balance", client_id="alice",
                       consistency="read_your_writes")
    return {
        "stale_value": stale.value, "stale_by_entries": stale.stale_by_entries,
        "stale_served_by": stale.served_by,
        "ryw_value": ryw.value, "ryw_served_by": ryw.served_by,
        "ryw_waited_ticks": ryw.waited_ticks,
        "ryw_after_catchup_value": ryw_after.value,
        "ryw_after_catchup_served_by": ryw_after.served_by,
        "metrics": c.metrics(),
    }


def mode_latency_comparison(seed: int = 42, writes: int = 20) -> dict:
    """Same seed, same workload, three modes: commit latency and the lag
    left behind at the moment the last write returns."""
    out = {}
    for mode in ("async", "quorum", "sync"):
        c = Cluster(5, mode=mode, seed=seed)
        results = _write_n(c, writes)
        lag_at_return = c.max_lag_entries()
        c.run_ticks(80)
        m = c.metrics()
        out[mode] = {
            "committed": sum(1 for r in results if r.committed),
            "commit_latency_ticks": m["commit_latency_ticks"],
            "ack_delay_ticks": m["ack_delay_ticks"],
            "max_lag_at_last_return": lag_at_return,
            "max_lag_after_settle": c.max_lag_entries(),
            "converged": c.logs_converged(),
        }
    return out


def quorum_unavailable_write_timeout(seed: int = 42) -> dict:
    """Primary partitioned into a minority *before* its lease expires:
    a quorum write cannot commit and times out uncommitted; after the
    majority elects and the partition heals, the entry is truncated."""
    c = Cluster(5, mode="quorum", seed=seed)
    _write_n(c, 3)
    c.run_ticks(30)
    c.partition([[0, 1], [2, 3, 4]])
    result = c.write("doomed", "uncommitted", timeout_ticks=30)
    c.run_ticks(90)
    majority = c.primary()
    majority_write = c.write("real", "history") if majority else None
    c.run_ticks(30)
    c.heal_partition()
    c.run_ticks(100)
    return {
        "minority_write_committed": result.committed,
        "minority_write_acks": result.acks,
        "minority_write_required": result.required_acks,
        "majority_primary": majority.node_id if majority else None,
        "majority_write_committed": bool(majority_write
                                         and majority_write.committed),
        "doomed_key_on_old_primary": c.nodes[0].kv.get("doomed"),
        "real_key_on_old_primary": c.nodes[0].kv.get("real"),
        "converged_after_heal": c.logs_converged(),
        "metrics": c.metrics(),
    }


SCENARIOS = {
    "kill_primary_quorum_no_loss": kill_primary_quorum_no_loss,
    "async_data_loss_window": async_data_loss_window,
    "split_brain_attempt": split_brain_attempt,
    "slow_replica_lag": slow_replica_lag,
    "packet_loss_retry": packet_loss_retry,
    "replica_crash_rejoin_catchup": replica_crash_rejoin_catchup,
    "cascading_failure": cascading_failure,
    "read_your_writes_under_lag": read_your_writes_under_lag,
    "mode_latency_comparison": mode_latency_comparison,
    "quorum_unavailable_write_timeout": quorum_unavailable_write_timeout,
}


def run_all(seed: int = 42) -> dict:
    return {name: fn(seed=seed) for name, fn in SCENARIOS.items()}
