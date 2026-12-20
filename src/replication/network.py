"""Deterministic simulated network: delays, drops and partitions.

All randomness flows from one seeded ``random.Random`` owned by the
cluster, and messages are delivered from a heap ordered by
(delivery tick, insertion sequence), so a given seed replays exactly.
"""
from __future__ import annotations

import heapq
import random
from dataclasses import dataclass, field


@dataclass
class Message:
    kind: str               # append | ack | prevote | prevote_reply |
                            # vote | vote_reply
    src: int
    dst: int
    term: int
    payload: dict = field(default_factory=dict)


class Network:
    def __init__(self, node_ids: list, rng: random.Random,
                 base_delay: int = 2, jitter: int = 2):
        self.rng = rng
        self.base_delay = base_delay
        self.jitter = jitter
        self.delays: dict = {}
        for a in node_ids:
            for b in node_ids:
                if a < b:
                    d = base_delay + (rng.randint(0, jitter) if jitter else 0)
                    self.delays[(a, b)] = d
                    self.delays[(b, a)] = d
        self.extra_delay: dict = {i: 0 for i in node_ids}  # slow-replica knob
        self.drop_rate: float = 0.0
        self.partition_groups: list | None = None          # list[set[int]]
        self._queue: list = []                             # heap of tuples
        self._seq = 0
        self.sent = 0
        self.delivered = 0
        self.dropped = 0

    # -- topology ---------------------------------------------------------
    def link_delay(self, src: int, dst: int) -> int:
        if src == dst:
            return 0
        return self.delays.get((src, dst), self.base_delay) \
            + self.extra_delay.get(dst, 0)

    def can_communicate(self, a: int, b: int) -> bool:
        if a == b:
            return True
        if self.partition_groups is None:
            return True
        for group in self.partition_groups:
            if a in group:
                return b in group
        return False

    def partition(self, groups: list) -> None:
        self.partition_groups = [set(g) for g in groups]

    def heal(self) -> None:
        self.partition_groups = None

    # -- transport --------------------------------------------------------
    def send(self, msg: Message, now: int, alive: dict) -> bool:
        """Queue ``msg`` for delivery; returns False if it is dropped."""
        self.sent += 1
        if not alive.get(msg.src, False) or not alive.get(msg.dst, False):
            self.dropped += 1
            return False
        if not self.can_communicate(msg.src, msg.dst):
            self.dropped += 1
            return False
        if self.drop_rate > 0.0 and self.rng.random() < self.drop_rate:
            self.dropped += 1
            return False
        self._seq += 1
        deliver_at = now + self.link_delay(msg.src, msg.dst)
        heapq.heappush(self._queue, (deliver_at, self._seq, msg))
        return True

    def due(self, now: int, alive: dict) -> list:
        """Pop every message deliverable at ``now`` (partition re-checked,
        so a partition imposed mid-flight still cuts in-flight traffic)."""
        out = []
        while self._queue and self._queue[0][0] <= now:
            _, _, msg = heapq.heappop(self._queue)
            if not alive.get(msg.dst, False) \
                    or not self.can_communicate(msg.src, msg.dst):
                self.dropped += 1
                continue
            self.delivered += 1
            out.append(msg)
        return out

    def purge_node(self, node_id: int) -> int:
        """Drop all in-flight messages to/from a crashed node."""
        before = len(self._queue)
        self._queue = [item for item in self._queue
                       if item[2].src != node_id and item[2].dst != node_id]
        heapq.heapify(self._queue)
        purged = before - len(self._queue)
        self.dropped += purged
        return purged

    @property
    def in_flight(self) -> int:
        return len(self._queue)
