# Replication simulation (Mega 5/5, DB+OS part 5/8)

A deterministic, pure-stdlib, discrete-tick simulation of primary/replica
replication for study purposes.

**Honest scope:** this is a systems-engineering lab model, not a database.
There is no persistence, no real networking, no multi-key transactions and
no wall clock — time is simulation *ticks*, so every latency/lag number is
in ticks and is reproducible from the seed. It models the mechanisms
faithfully enough to measure their trade-offs: log shipping with
`next_index`/`match_index` backtracking, async/quorum/sync commit rules,
pre-vote + vote elections with the log-freshness restriction, primary
lease fencing, read-your-writes session routing, and rewind of divergent
async entries on rejoin.

## Layout

- `model.py` — `LogEntry`, `Node`, modes/roles, result types, sessions
- `network.py` — seeded delays/jitter, packet drop, partitions, in-flight queue
- `cluster.py` — log shipping, commit advancement, elections, fencing, reads, lag
- `metrics.py` — percentile summaries, per-replica lag records
- `chaos.py` — 10 scripted failure drills returning measured reports
- `__main__.py` — CLI demo printing every scenario's numbers

## Run

```bash
cd ~/workspace/mega5/05_database_os
PYTHONPATH=src python3 -m replication --seed 42
python3 -m unittest tests.test_replication -v
```

## Measured behaviour (seed 42, 5 nodes unless noted)

- Commit latency, 20 writes: async mean 0 ticks, quorum mean 4 ticks,
  sync mean 8 ticks; ack delay mean 6 ticks (p50 4, p95 8).
- Max replica lag at the moment the last write returns: async 20 entries,
  quorum 1, sync 1; all settle to 0 and converge.
- Quorum failover: new primary in 29 ticks, 0 committed entries lost.
- Async failover in the loss window: 5 of 5 acknowledged writes lost,
  then rewound on the old primary's rejoin; logs converge.
- Slow replica (+25 ticks, 3 nodes): lag 4 entries / 144 bytes /
  32 ticks while quorum writes commit in mean 8 ticks on the fast replica;
  catches up to 0.
- Split-brain attempt (partition 2|3): minority primary fences itself,
  majority elects node 2 and commits; one primary and one history after heal.
- Packet loss 30%: 6/6 quorum writes commit (mean latency 5.0 ticks),
  cluster converges via heartbeat re-shipping.
