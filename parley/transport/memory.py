"""In-process transport with simulated asynchrony, deterministic given a key.

``MemoryNetwork(n_nodes, max_delay, drop_prob, key)`` owns every inbox and a ``clock`` (the
current round, set by the simulator). A message sent by i to j in round r is

    dropped    with probability drop_prob,
    delivered  otherwise, at round r + d with d ~ U{0, ..., max_delay},

where both draws come from ``fold_in(key, i, j, r)`` (so the schedule depends only on the key and
on who sends what when, not on call order). ``drain()`` on node j's ``MemoryTransport`` returns,
once each, the messages whose delivery round is <= clock. ``network.log`` records every send.
"""
from __future__ import annotations

import dataclasses

import jax

from parley.types import Message

__all__ = ["MemoryNetwork", "MemoryTransport", "SendEvent"]


@dataclasses.dataclass(frozen=True)
class SendEvent:
    sender: int
    receiver: int
    round: int
    deliver_round: int | None
    """None if dropped."""


class MemoryNetwork:
    def __init__(self, n_nodes: int, max_delay: int = 0, drop_prob: float = 0.0, key: jax.Array | None = None):
        if max_delay < 0 or not 0.0 <= drop_prob <= 1.0:
            raise ValueError(f"need max_delay >= 0 and drop_prob in [0, 1], got {max_delay}, {drop_prob}")
        self.n_nodes = n_nodes
        self.max_delay = max_delay
        self.drop_prob = drop_prob
        self.key = jax.random.PRNGKey(0) if key is None else key
        self.clock = 0
        self.log: list[SendEvent] = []
        self._inbox: list[list[tuple[int, Message]]] = [[] for _ in range(n_nodes)]

    def schedule(self, sender: int, receiver: int, round: int) -> int | None:
        """Delivery round of a message (sender -> receiver, sent in ``round``), or None if dropped."""
        if self.max_delay == 0 and self.drop_prob == 0.0:
            return round
        k = jax.random.fold_in(jax.random.fold_in(jax.random.fold_in(self.key, sender), receiver), round)
        k_drop, k_delay = jax.random.split(k)
        if self.drop_prob > 0 and float(jax.random.uniform(k_drop)) < self.drop_prob:
            return None
        return round + int(jax.random.randint(k_delay, (), 0, self.max_delay + 1))

    def post(self, sender: int, receiver: int, message: Message) -> None:
        if not 0 <= receiver < self.n_nodes:
            raise ValueError(f"no node {receiver}")
        deliver = self.schedule(sender, receiver, message.round)
        self.log.append(SendEvent(sender, receiver, message.round, deliver))
        if deliver is not None:
            self._inbox[receiver].append((deliver, message))

    def collect(self, receiver: int) -> list[Message]:
        box = self._inbox[receiver]
        ready = [m for d, m in box if d <= self.clock]
        self._inbox[receiver] = [(d, m) for d, m in box if d > self.clock]
        return ready

    def transport(self, node_id: int) -> "MemoryTransport":
        return MemoryTransport(self, node_id)


class MemoryTransport:
    def __init__(self, network: MemoryNetwork, node_id: int):
        self.network, self.node_id = network, node_id

    def send(self, peer_id: int, message: Message) -> None:
        self.network.post(self.node_id, peer_id, message)

    def drain(self) -> list[Message]:
        return self.network.collect(self.node_id)

    def close(self) -> None:
        pass
