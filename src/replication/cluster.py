"""Primary/replica cluster: log shipping, elections, fencing, routing.

Design summary
--------------
* Log shipping: the primary appends each write to its WAL and ships
  AppendEntries messages carrying every entry a replica is missing
  (tracked with per-replica ``next_index`` / ``match_index``, Raft-style).
  A ``prev_lsn``/``prev_term`` consistency check makes a divergent replica
  backtrack until the logs agree, then conflicting tail entries are
  truncated (and, if they had been applied, counted as rewound).
* Commit rule depends on the mode: async = primary only, quorum =
  majority, sync = every configured replica.  Commit advances are
  broadcast; replicas apply only committed entries.
* Failover election uses pre-vote + vote rounds.  Pre-vote means a
  partitioned node cannot inflate its term and disrupt a healthy primary
  when the partition heals.  The election restriction (a voter only votes
  for a candidate whose log is at least as fresh as its own) plus the
  majority requirement is what makes split-brain impossible for
  committed data: two disjoint majorities cannot exist.
* Split-brain prevention, second layer: the primary holds a lease.  If it
  cannot reach a quorum for ``lease_ticks`` it steps down and fences
  itself -- further writes raise :class:`LeaseExpiredError`.
* Read-your-writes: each client session remembers its newest written /
  read LSN; the router only serves that client from a node whose applied
  index covers the session floor, waiting (in ticks) or falling back to
  the primary when replicas lag.
"""
from __future__ import annotations

import random

from .metrics import ReplicaLag, summarise
from .model import (LeaseExpiredError, LogEntry, Node, NoPrimaryError,
                    ReadResult, ReplicationMode, Role, Session,
                    StaleReadError, WriteResult)
from .network import Message, Network

HEARTBEAT_INTERVAL = 3
LEASE_TICKS = 12
PREVOTE_STALE_TICKS = 10     # leader missed this long => prevote may pass
MAX_BATCH = 128              # entries per AppendEntries message


class Cluster:
    def __init__(self, n_nodes: int = 3, mode: str | ReplicationMode = "quorum",
                 seed: int = 42, base_delay: int = 2, jitter: int = 2):
        if n_nodes < 1:
            raise ValueError("n_nodes must be >= 1")
        self.mode = ReplicationMode.parse(mode)
        self.seed = seed
        self.rng = random.Random(seed)
        self.nodes = [Node(node_id=i) for i in range(n_nodes)]
        self.nodes[0].role = Role.PRIMARY
        self.network = Network([n.node_id for n in self.nodes], self.rng,
                               base_delay=base_delay, jitter=jitter)
        self.tick = 0
        self.sessions: dict = {}
        self.events: list = []
        # Primary-side replication bookkeeping (reset on each election).
        self.next_index: dict = {}
        self.match_index: dict = {}
        self._reset_leader_state(self.nodes[0])
        # Metrics.
        self.writes_attempted = 0
        self.writes_committed = 0
        self.writes_timed_out = 0
        self.elections_started = 0
        self.elections_won = 0
        self.failovers = 0
        self.commit_latency_samples: list = []
        self.ack_delay_samples: dict = {i: [] for i in range(n_nodes)}
        self._acked_seen: set = set()       # (replica, lsn) first-ack only
        self.max_lag_history: list = []
        self._stale_rr = 0
        self._log_event("cluster_init", n=n_nodes, mode=self.mode.value,
                        seed=seed)

    # ------------------------------------------------------------------
    # basic properties
    # ------------------------------------------------------------------
    @property
    def quorum_size(self) -> int:
        return len(self.nodes) // 2 + 1

    def required_acks(self, mode: ReplicationMode | None = None) -> int:
        mode = mode or self.mode
        if mode is ReplicationMode.ASYNC:
            return 1
        if mode is ReplicationMode.SYNC:
            return len(self.nodes)
        return self.quorum_size

    def primary(self) -> Node | None:
        for node in self.nodes:
            if node.alive and node.role is Role.PRIMARY:
                return node
        return None

    def election_timeout(self, node_id: int) -> int:
        # Staggered deterministically so the lowest-id live replica
        # normally campaigns first and elections converge in one round.
        return 16 + node_id * 4

    def _log_event(self, kind: str, **fields) -> None:
        self.events.append({"tick": self.tick, "kind": kind, **fields})

    def _alive_map(self) -> dict:
        return {n.node_id: n.alive for n in self.nodes}

    def _send(self, kind: str, src: int, dst: int, term: int,
              payload: dict | None = None) -> bool:
        return self.network.send(
            Message(kind=kind, src=src, dst=dst, term=term,
                    payload=payload or {}),
            self.tick, self._alive_map())

    def _reset_leader_state(self, leader: Node) -> None:
        self.next_index = {n.node_id: leader.last_lsn + 1
                           for n in self.nodes if n.node_id != leader.node_id}
        self.match_index = {n.node_id: 0 for n in self.nodes
                            if n.node_id != leader.node_id}
        if hasattr(self, "_acked_seen"):
            self._acked_seen = set()

    # ------------------------------------------------------------------
    # client writes
    # ------------------------------------------------------------------
    def session(self, client_id: str) -> Session:
        if client_id not in self.sessions:
            self.sessions[client_id] = Session(client_id=client_id)
        return self.sessions[client_id]

    def write(self, key: str, value: str, client_id: str = "client-1",
              timeout_ticks: int = 120,
              mode: str | ReplicationMode | None = None) -> WriteResult:
        """Append a write on the primary and commit per the mode's rule.

        Async returns immediately (latency 0).  Quorum/sync step the
        simulation tick by tick until enough replicas ack or the timeout
        expires; a timed-out entry stays in the log *uncommitted* and may
        later commit (if acks arrive) or be truncated by a new primary.
        Raises NoPrimaryError / LeaseExpiredError when fenced or leaderless.
        """
        write_mode = ReplicationMode.parse(mode) if mode else self.mode
        leader = self.primary()
        if leader is None:
            raise NoPrimaryError("no primary: cluster is leaderless")
        if self.tick - leader.last_quorum_contact_tick > LEASE_TICKS \
                and len(self.nodes) > 1:
            raise LeaseExpiredError(
                f"primary {leader.node_id} fenced: lease expired at tick "
                f"{leader.last_quorum_contact_tick + LEASE_TICKS}")
        sess = self.session(client_id)
        sess.write_seq += 1
        entry = LogEntry(lsn=leader.last_lsn + 1, term=leader.term, key=key,
                         value=value, client_id=client_id,
                         seq=sess.write_seq, tick=self.tick)
        leader.log.append(entry)
        self.writes_attempted += 1
        required = self.required_acks(write_mode)
        self._ship_to_all(leader)

        if write_mode is ReplicationMode.ASYNC:
            leader.commit_index = entry.lsn
            leader.apply_committed()
            sess.last_write_lsn = entry.lsn
            self.writes_committed += 1
            self.commit_latency_samples.append(0)
            return WriteResult(True, entry.lsn, leader.term, leader.node_id,
                               write_mode.value, 1, required, 0)

        start = self.tick
        while self.tick - start < timeout_ticks:
            acks = self._ack_count(entry.lsn, leader)
            if acks >= required:
                break
            self.run_ticks(1)
            if not leader.alive or leader.role is not Role.PRIMARY:
                break
        acks = self._ack_count(entry.lsn, leader)
        latency = self.tick - start
        if acks >= required and leader.alive \
                and leader.role is Role.PRIMARY:
            if leader.commit_index < entry.lsn:
                leader.commit_index = entry.lsn
                leader.apply_committed()
                self._ship_to_all(leader)      # broadcast commit advance
            sess.last_write_lsn = entry.lsn
            self.writes_committed += 1
            self.commit_latency_samples.append(latency)
            return WriteResult(True, entry.lsn, leader.term, leader.node_id,
                               write_mode.value, acks, required, latency)
        self.writes_timed_out += 1
        self._log_event("write_timeout", lsn=entry.lsn, acks=acks,
                        required=required, mode=write_mode.value)
        return WriteResult(False, entry.lsn, leader.term, leader.node_id,
                           write_mode.value, acks, required, latency,
                           error="ack timeout: entry left uncommitted")

    def _ack_count(self, lsn: int, leader: Node | None = None) -> int:
        leader = leader or self.primary()
        if leader is None:
            return 0
        count = 1 if leader.last_lsn >= lsn else 0
        count += sum(1 for m in self.match_index.values() if m >= lsn)
        return count

    # ------------------------------------------------------------------
    # log shipping
    # ------------------------------------------------------------------
    def _ship_to_all(self, leader: Node) -> None:
        for node in self.nodes:
            if node.node_id != leader.node_id and node.alive:
                self._ship(leader, node.node_id)

    def _ship(self, leader: Node, replica_id: int) -> None:
        nxt = self.next_index.get(replica_id, leader.last_lsn + 1)
        nxt = max(1, min(nxt, leader.last_lsn + 1))
        prev_lsn = nxt - 1
        prev_entry = leader.entry_at(prev_lsn)
        entries = leader.log[prev_lsn:prev_lsn + MAX_BATCH]
        self._send("append", leader.node_id, replica_id, leader.term, {
            "prev_lsn": prev_lsn,
            "prev_term": prev_entry.term if prev_entry else 0,
            "entries": list(entries),
            "leader_commit": leader.commit_index,
            "leader_last_lsn": leader.last_lsn,
        })

    def _handle_append(self, node: Node, msg: Message) -> None:
        if msg.term < node.term:
            self._send("ack", node.node_id, msg.src, node.term,
                       {"success": False, "ack_lsn": node.last_lsn,
                        "hint": node.last_lsn})
            return
        # A legitimate leader for this term exists: step down, note contact.
        node.term = msg.term
        node.role = Role.REPLICA
        node.election = None
        node.last_heartbeat_tick = self.tick
        p = msg.payload
        prev_lsn, prev_term = p["prev_lsn"], p["prev_term"]
        if prev_lsn > node.last_lsn:
            self._send("ack", node.node_id, msg.src, node.term,
                       {"success": False, "ack_lsn": node.last_lsn,
                        "hint": node.last_lsn})
            return
        if prev_lsn >= 1 and node.log[prev_lsn - 1].term != prev_term:
            self._send("ack", node.node_id, msg.src, node.term,
                       {"success": False, "ack_lsn": prev_lsn - 1,
                        "hint": prev_lsn - 1})
            return
        for entry in p["entries"]:
            existing = node.entry_at(entry.lsn)
            if existing is not None and existing.identity() != entry.identity():
                dropped = node.truncate_from(entry.lsn)
                self._log_event("truncate_divergent", node=node.node_id,
                                from_lsn=entry.lsn, dropped=dropped,
                                rewound=node.rewound_entries)
                existing = None
            if existing is None:
                node.log.append(entry)
        # A newer-term leader with a shorter log forces tail truncation:
        # those extra entries were never quorum-committed (election
        # restriction), so dropping them is the async-loss/rewind path.
        leader_last = p["leader_last_lsn"]
        if node.last_lsn > leader_last and msg.term > \
                node.log[leader_last].term:
            dropped = node.truncate_from(leader_last + 1)
            self._log_event("truncate_tail", node=node.node_id,
                            to_lsn=leader_last, dropped=dropped,
                            rewound=node.rewound_entries)
        new_commit = min(p["leader_commit"], node.last_lsn)
        if new_commit > node.commit_index:
            node.commit_index = new_commit
            node.apply_committed()
        self._send("ack", node.node_id, msg.src, node.term,
                   {"success": True,
                    "ack_lsn": prev_lsn + len(p["entries"]),
                    "hint": node.last_lsn})

    def _handle_ack(self, leader: Node, msg: Message) -> None:
        if msg.term > leader.term:
            self._step_down(leader, msg.term, "higher term in ack")
            return
        if leader.role is not Role.PRIMARY:
            return
        p = msg.payload
        if not p["success"]:
            self.next_index[msg.src] = max(1, p["hint"] + 1)
            self._ship(leader, msg.src)          # backtrack and resend
            return
        ack_lsn = min(p["ack_lsn"], leader.last_lsn)
        previous_match = self.match_index.get(msg.src, 0)
        if ack_lsn > previous_match:
            self.match_index[msg.src] = ack_lsn
            self.next_index[msg.src] = ack_lsn + 1
            for lsn in range(previous_match + 1, ack_lsn + 1):
                if (msg.src, lsn) not in self._acked_seen:
                    self._acked_seen.add((msg.src, lsn))
                    entry = leader.entry_at(lsn)
                    if entry is not None:
                        self.ack_delay_samples[msg.src].append(
                            self.tick - entry.tick)
        self._maybe_advance_commit(leader)

    def _maybe_advance_commit(self, leader: Node) -> None:
        """Advance commit to the highest LSN held by enough nodes.

        This is also how a newly elected primary commits entries from a
        previous term once a quorum confirms holding them.
        """
        if self.mode is ReplicationMode.ASYNC:
            return
        held = sorted([leader.last_lsn] + list(self.match_index.values()),
                      reverse=True)
        required = self.required_acks()
        if len(held) < required:
            return
        candidate = held[required - 1]
        if candidate > leader.commit_index:
            leader.commit_index = candidate
            leader.apply_committed()
            self._log_event("commit_advance", node=leader.node_id,
                            commit=candidate)
            self._ship_to_all(leader)

    # ------------------------------------------------------------------
    # elections / failover / fencing
    # ------------------------------------------------------------------
    def _step_down(self, node: Node, term: int, reason: str) -> None:
        if node.role is Role.PRIMARY:
            self._log_event("step_down", node=node.node_id, reason=reason)
        node.role = Role.REPLICA
        node.term = max(node.term, term)
        node.election = None
        node.last_heartbeat_tick = self.tick

    def _start_prevote(self, node: Node) -> None:
        self.elections_started += 1
        node.role = Role.CANDIDATE
        node.election = {"phase": "prevote", "term": node.term + 1,
                         "votes": {node.node_id}, "started": self.tick}
        node.next_election_tick = self.tick + self.election_timeout(
            node.node_id) + self.rng.randint(0, 10)
        self._log_event("prevote_start", node=node.node_id,
                        proposed_term=node.term + 1)
        if len(node.election["votes"]) >= self.quorum_size:
            self._start_election(node)           # single-node cluster
            return
        for peer in self.nodes:
            if peer.node_id != node.node_id:
                self._send("prevote", node.node_id, peer.node_id,
                           node.term + 1,
                           {"last_term": node.last_log_term,
                            "last_lsn": node.last_lsn})

    def _start_election(self, node: Node) -> None:
        node.term += 1
        node.role = Role.CANDIDATE
        node.voted_for[node.term] = node.node_id
        node.election = {"phase": "vote", "term": node.term,
                         "votes": {node.node_id}, "started": self.tick}
        node.next_election_tick = self.tick + self.election_timeout(
            node.node_id) + self.rng.randint(0, 10)
        self._log_event("election_start", node=node.node_id, term=node.term)
        if len(node.election["votes"]) >= self.quorum_size:
            self._become_primary(node)
            return
        for peer in self.nodes:
            if peer.node_id != node.node_id:
                self._send("vote", node.node_id, peer.node_id, node.term,
                           {"last_term": node.last_log_term,
                            "last_lsn": node.last_lsn})

    def _become_primary(self, node: Node) -> None:
        node.role = Role.PRIMARY
        node.election = None
        node.last_heartbeat_tick = self.tick
        node.last_quorum_contact_tick = self.tick
        self._reset_leader_state(node)
        self.elections_won += 1
        self._log_event("became_primary", node=node.node_id, term=node.term,
                        last_lsn=node.last_lsn, commit=node.commit_index)
        self._ship_to_all(node)                  # assert leadership at once

    def _log_is_fresh_enough(self, node: Node, payload: dict) -> bool:
        return (payload["last_term"], payload["last_lsn"]) \
            >= node.log_freshness()

    def _handle_prevote(self, node: Node, msg: Message) -> None:
        # Grant only if the leader looks dead to us too and the candidate's
        # log is fresh.  Term is NOT changed by a prevote -- that is the
        # whole point: a partitioned node cannot disrupt the cluster.
        leader_dead = node.role is not Role.PRIMARY and \
            self.tick - node.last_heartbeat_tick > PREVOTE_STALE_TICKS
        # A node already campaigning does not prevote for a rival: with
        # deterministic timeouts this breaks split-vote symmetry (the
        # first candidate to campaign wins the round) instead of two
        # candidates repeatedly splitting a bare-majority electorate.
        campaigning = node.election is not None and \
            self.tick - node.election["started"] \
            <= self.election_timeout(node.node_id)
        grant = leader_dead and not campaigning \
            and self._log_is_fresh_enough(node, msg.payload)
        self._send("prevote_reply", node.node_id, msg.src, node.term,
                   {"grant": grant, "proposed_term": msg.term})

    def _handle_vote(self, node: Node, msg: Message) -> None:
        grant = False
        if msg.term >= node.term:
            # Judge "leader alive" against the term we were in *before*
            # stepping down: a higher-term request is itself evidence the
            # old leader is gone, and _step_down refreshes the heartbeat
            # clock, which must not then veto the vote.
            heard_leader_recently = node.role is Role.PRIMARY or (
                msg.term == node.term
                and self.tick - node.last_heartbeat_tick <= PREVOTE_STALE_TICKS
                and node.voted_for.get(msg.term) is None)
            if msg.term > node.term:
                self._step_down(node, msg.term, "higher term in vote request")
            already = node.voted_for.get(msg.term)
            if already in (None, msg.src) \
                    and self._log_is_fresh_enough(node, msg.payload) \
                    and not heard_leader_recently:
                grant = True
                node.voted_for[msg.term] = msg.src
                node.last_heartbeat_tick = self.tick
        self._send("vote_reply", node.node_id, msg.src, node.term,
                   {"grant": grant, "vote_term": msg.term})

    def _handle_election_reply(self, node: Node, msg: Message) -> None:
        if msg.term > node.term and msg.kind == "vote_reply":
            self._step_down(node, msg.term, "higher term in vote reply")
            return
        if node.election is None or not msg.payload.get("grant"):
            return
        phase = "prevote" if msg.kind == "prevote_reply" else "vote"
        if node.election["phase"] != phase:
            return
        node.election["votes"].add(msg.src)
        if len(node.election["votes"]) >= self.quorum_size:
            if phase == "prevote":
                self._start_election(node)
            else:
                self._become_primary(node)

    def _check_lease_and_elections(self) -> None:
        for node in self.nodes:
            if not node.alive:
                continue
            if node.role is Role.PRIMARY:
                reachable = sum(
                    1 for peer in self.nodes
                    if peer.alive and self.network.can_communicate(
                        node.node_id, peer.node_id))
                if reachable >= self.quorum_size:
                    node.last_quorum_contact_tick = self.tick
                elif self.tick - node.last_quorum_contact_tick > LEASE_TICKS:
                    self._step_down(node, node.term,
                                    "lease expired: quorum unreachable")
                    self._log_event("fenced", node=node.node_id)
            elif self.tick - node.last_heartbeat_tick \
                    > self.election_timeout(node.node_id) \
                    and self.tick >= node.next_election_tick:
                self._start_prevote(node)

    # ------------------------------------------------------------------
    # simulation clock
    # ------------------------------------------------------------------
    def run_ticks(self, ticks: int) -> None:
        for _ in range(ticks):
            self.tick += 1
            for msg in self.network.due(self.tick, self._alive_map()):
                node = self.nodes[msg.dst]
                if not node.alive:
                    continue
                if msg.kind == "append":
                    self._handle_append(node, msg)
                elif msg.kind == "ack":
                    self._handle_ack(node, msg)
                elif msg.kind == "prevote":
                    self._handle_prevote(node, msg)
                elif msg.kind == "vote":
                    self._handle_vote(node, msg)
                elif msg.kind in ("prevote_reply", "vote_reply"):
                    self._handle_election_reply(node, msg)
            leader = self.primary()
            if leader is not None and self.tick % HEARTBEAT_INTERVAL == 0:
                self._ship_to_all(leader)        # heartbeat + catch-up
            self._check_lease_and_elections()
            self.max_lag_history.append(self.max_lag_entries())

    def wait_for_primary(self, timeout_ticks: int = 300) -> Node | None:
        start = self.tick
        while self.tick - start < timeout_ticks:
            leader = self.primary()
            if leader is not None and (
                    len(self.nodes) == 1 or self.tick
                    - leader.last_quorum_contact_tick <= LEASE_TICKS):
                # Require the lease to be freshly backed by quorum contact
                # on this very tick, so a just-fenced zombie never counts.
                reachable = sum(
                    1 for peer in self.nodes
                    if peer.alive and self.network.can_communicate(
                        leader.node_id, peer.node_id))
                if reachable >= self.quorum_size:
                    return leader
            self.run_ticks(1)
        return self.primary()

    def failover(self, timeout_ticks: int = 300) -> dict:
        """Kill the current primary and wait for a successor to be elected."""
        old = self.primary()
        if old is None:
            raise NoPrimaryError("failover requested with no primary")
        committed_before = old.commit_index
        log_before = [e.identity() for e in old.log]
        start = self.tick
        self.kill_node(old.node_id)
        self.failovers += 1
        new = self.wait_for_primary(timeout_ticks)
        lost_committed = 0
        if new is not None:
            for lsn in range(1, committed_before + 1):
                entry = new.entry_at(lsn)
                if entry is None or entry.identity() != log_before[lsn - 1]:
                    lost_committed += 1
        report = {
            "old_primary": old.node_id,
            "new_primary": new.node_id if new else None,
            "new_term": new.term if new else None,
            "duration_ticks": self.tick - start,
            "committed_before": committed_before,
            "lost_committed_entries": lost_committed,
        }
        self._log_event("failover", **report)
        return report

    # ------------------------------------------------------------------
    # reads and routing
    # ------------------------------------------------------------------
    def read(self, key: str, client_id: str = "client-1",
             consistency: str = "read_your_writes",
             wait_ticks: int = 60) -> ReadResult:
        """Route a read by consistency level.

        strong            -- primary only (lease-checked).
        read_your_writes  -- any node applied up to the session floor
                             (replicas preferred); waits, then falls back
                             to the primary; never returns stale data.
        stale / eventual  -- round-robin replica, may lag; the result
                             reports exactly how stale it was.
        """
        sess = self.session(client_id)
        leader = self.primary()
        reference_lsn = leader.last_lsn if leader else max(
            (n.last_lsn for n in self.nodes), default=0)

        if consistency == "strong":
            if leader is None:
                raise NoPrimaryError("strong read with no primary")
            if len(self.nodes) > 1 and self.tick \
                    - leader.last_quorum_contact_tick > LEASE_TICKS:
                raise LeaseExpiredError("strong read: primary lease expired")
            sess.last_read_lsn = max(sess.last_read_lsn,
                                     leader.applied_index)
            return ReadResult(leader.kv.get(key), key, leader.node_id,
                              leader.applied_index,
                              reference_lsn - leader.applied_index, 0,
                              consistency)

        if consistency in ("stale", "eventual"):
            alive = [n for n in self.nodes if n.alive]
            if not alive:
                raise NoPrimaryError("stale read: no live nodes")
            replicas = [n for n in alive if n.role is not Role.PRIMARY] \
                or alive
            node = replicas[self._stale_rr % len(replicas)]
            self._stale_rr += 1
            return ReadResult(node.kv.get(key), key, node.node_id,
                              node.applied_index,
                              max(0, reference_lsn - node.applied_index),
                              0, consistency)

        if consistency != "read_your_writes":
            raise ValueError(f"unknown consistency: {consistency!r}")
        floor = sess.freshness_floor
        waited = 0
        while True:
            candidates = [n for n in self.nodes
                          if n.alive and n.applied_index >= floor]
            if candidates:
                # Prefer a replica (offload the primary); among replicas
                # pick the freshest, breaking ties by lowest id.
                replicas = [n for n in candidates
                            if n.role is not Role.PRIMARY]
                pool = replicas or candidates
                node = max(pool, key=lambda n: (n.applied_index,
                                                -n.node_id))
                sess.last_read_lsn = max(sess.last_read_lsn,
                                         node.applied_index)
                return ReadResult(node.kv.get(key), key, node.node_id,
                                  node.applied_index,
                                  max(0, reference_lsn - node.applied_index),
                                  waited, consistency)
            if waited >= wait_ticks:
                raise StaleReadError(
                    f"no node applied up to session floor {floor} "
                    f"after waiting {waited} ticks")
            self.run_ticks(1)
            waited += 1

    # ------------------------------------------------------------------
    # chaos / admin knobs
    # ------------------------------------------------------------------
    def kill_node(self, node_id: int) -> None:
        node = self.nodes[node_id]
        node.alive = False
        node.election = None
        self.network.purge_node(node_id)
        self._log_event("node_killed", node=node_id, role=node.role.value)

    def revive_node(self, node_id: int) -> None:
        node = self.nodes[node_id]
        node.alive = True
        node.role = Role.REPLICA     # a revived ex-primary must re-earn it
        node.election = None
        node.last_heartbeat_tick = self.tick
        node.next_election_tick = self.tick + self.election_timeout(node_id)
        self._log_event("node_revived", node=node_id, term=node.term,
                        last_lsn=node.last_lsn)
        leader = self.primary()
        if leader is not None and leader.node_id != node_id:
            self.next_index[node_id] = leader.last_lsn + 1
            self.match_index[node_id] = 0
            self._ship(leader, node_id)

    def partition(self, groups: list) -> None:
        self.network.partition(groups)
        self._log_event("partition", groups=[sorted(g) for g in groups])

    def heal_partition(self) -> None:
        self.network.heal()
        self._log_event("partition_healed")
        leader = self.primary()
        if leader is not None:
            self._ship_to_all(leader)

    def set_replica_delay(self, node_id: int, extra_ticks: int) -> None:
        self.network.extra_delay[node_id] = extra_ticks
        self._log_event("delay_injected", node=node_id, extra=extra_ticks)

    def set_drop_rate(self, rate: float) -> None:
        if not 0.0 <= rate < 1.0:
            raise ValueError("drop rate must be in [0, 1)")
        self.network.drop_rate = rate
        self._log_event("drop_rate_set", rate=rate)

    # ------------------------------------------------------------------
    # lag measurement and reporting
    # ------------------------------------------------------------------
    def lag_report(self) -> list:
        leader = self.primary()
        reference = leader.last_lsn if leader else max(
            (n.last_lsn for n in self.nodes), default=0)
        reference_log = leader.log if leader else max(
            self.nodes, key=lambda n: n.last_lsn).log
        report = []
        for node in self.nodes:
            if leader is not None and node.node_id == leader.node_id:
                continue
            lag_entries = max(0, reference - node.applied_index)
            lag_bytes = sum(e.size_bytes for e in
                            reference_log[node.applied_index:reference])
            lag_ticks = 0
            if lag_entries and node.applied_index < len(reference_log):
                lag_ticks = self.tick \
                    - reference_log[node.applied_index].tick
            samples = self.ack_delay_samples.get(node.node_id, [])
            stats = summarise(samples)
            report.append(ReplicaLag(
                node_id=node.node_id, alive=node.alive,
                applied_lsn=node.applied_index,
                commit_lsn=node.commit_index,
                lag_entries=lag_entries, lag_bytes=lag_bytes,
                lag_ticks=lag_ticks,
                ack_delay_mean=stats["mean"],
                ack_delay_p95=stats["p95"]))
        return report

    def max_lag_entries(self) -> int:
        leader = self.primary()
        reference = leader.last_lsn if leader else max(
            (n.last_lsn for n in self.nodes), default=0)
        return max((max(0, reference - n.applied_index)
                    for n in self.nodes
                    if n.alive and (leader is None
                                    or n.node_id != leader.node_id)),
                   default=0)

    def logs_converged(self) -> bool:
        alive = [n for n in self.nodes if n.alive]
        if not alive:
            return False
        reference = [e.identity() for e in alive[0].log]
        return all([e.identity() for e in n.log] == reference
                   and n.applied_index == alive[0].applied_index
                   for n in alive)

    def metrics(self) -> dict:
        ack_all = [s for samples in self.ack_delay_samples.values()
                   for s in samples]
        leader = self.primary()
        return {
            "tick": self.tick,
            "mode": self.mode.value,
            "primary": leader.node_id if leader else None,
            "term": leader.term if leader else None,
            "writes_attempted": self.writes_attempted,
            "writes_committed": self.writes_committed,
            "writes_timed_out": self.writes_timed_out,
            "commit_latency_ticks": summarise(self.commit_latency_samples),
            "ack_delay_ticks": summarise(ack_all),
            "elections_started": self.elections_started,
            "elections_won": self.elections_won,
            "failovers": self.failovers,
            "messages_sent": self.network.sent,
            "messages_delivered": self.network.delivered,
            "messages_dropped": self.network.dropped,
            "max_lag_entries_now": self.max_lag_entries(),
            "max_lag_entries_ever": max(self.max_lag_history, default=0),
            "rewound_entries_total": sum(n.rewound_entries
                                         for n in self.nodes),
            "lag": [r.as_dict() for r in self.lag_report()],
        }

    def snapshot(self) -> dict:
        return {
            "tick": self.tick,
            "primary": self.primary().node_id if self.primary() else None,
            "nodes": [{
                "id": n.node_id, "role": n.role.value, "alive": n.alive,
                "term": n.term, "last_lsn": n.last_lsn,
                "commit": n.commit_index, "applied": n.applied_index,
                "kv": dict(n.kv), "rewound": n.rewound_entries,
            } for n in self.nodes],
        }
