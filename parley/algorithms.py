"""Federated algorithms: what a node sends and how it merges what it receives. Pure functions of
(state, messages, context); no I/O. Local training lives in ``trainer.py`` and the round order in
``runtime.py``; both the simulator and the HTTP node call these same functions.

Algorithm interface (``Algorithm`` protocol):

    init_state(params, opt_state) -> NodeState
    outgoing(state, ctx: RoundContext) -> (payload: pytree, kind: "params" | "delta")
    merge(state, messages: list[Message], ctx: RoundContext) -> NodeState

``merge`` must accept 0..k messages, possibly stale (``ctx.round - m.round > 0``), from any
subset of in-neighbours (R6). ``messages`` arrive sorted by (sender, round).

FedAvg (star topology). Server = data-less node; clients hold data.
  * Client outgoing: ``params - anchor`` ("delta", default) or ``params`` ("params").
  * Server merge: convert each message to a delta against the server's params
    (params messages: ``p_i - server_params``), aggregate with ``aggregator(deltas, weights)``
    (weights = senders' ``n_samples`` if ``weighted``), then treat ``-aggregate`` as a
    pseudo-gradient for the outer optax optimiser (R5), whose state is ``state.outer_opt_state``.
    With ``optax.sgd(1.0)`` (the default) this is exactly plain FedAvg:
    server_params + sum_i w_i (p_i - server_params) = sum_i w_i p_i for normalised weights.
  * Server outgoing: its params ("params").
  * Client merge: adopt the newest "params" message (highest round; ties -> lowest sender);
    with no message, keep its own params. The client's inner optimiser state is kept across
    rounds (DiLoCo) unless ``inner_init`` is set, in which case it is reset to
    ``inner_init(new_params)`` whenever the client adopts server params.
  * Staleness (R5/R6): before aggregation each update is multiplied by ``staleness(s)``,
    s = ctx.round - m.round (``parley.outer.make_staleness``; default constant 1 = no change).
"""
from __future__ import annotations

import dataclasses
from typing import Callable, Mapping, Protocol, Sequence

import jax
import jax.numpy as jnp
import optax

from parley.aggregators import Aggregator, aggregate_with_state, weighted_mean
from parley.outer import constant, outer_apply
from parley.types import Message, MessageKind, NodeState, PyTree

__all__ = ["RoundContext", "Algorithm", "FedAvg", "tree_sub", "tree_add"]


def tree_sub(a: PyTree, b: PyTree) -> PyTree:
    return jax.tree.map(jnp.subtract, a, b)


def tree_add(a: PyTree, b: PyTree) -> PyTree:
    return jax.tree.map(jnp.add, a, b)


@dataclasses.dataclass(frozen=True)
class RoundContext:
    """What a node knows about itself and its neighbourhood in a round (static, not a pytree)."""

    node_id: int
    round: int
    has_data: bool
    n_samples: int
    in_neighbours: tuple[int, ...]
    out_neighbours: tuple[int, ...]
    mixing_weights: Mapping[int, float]
    """Row ``node_id`` of the topology's mixing matrix over {self} + in-neighbours (gossip hook, R3).
    Empty if the topology is not symmetric."""


class Algorithm(Protocol):
    def init_state(self, params: PyTree, opt_state: PyTree) -> NodeState: ...

    def outgoing(self, state: NodeState, ctx: RoundContext) -> tuple[PyTree, MessageKind]: ...

    def merge(self, state: NodeState, messages: Sequence[Message], ctx: RoundContext) -> NodeState: ...


def _sgd1() -> optax.GradientTransformation:
    return optax.sgd(1.0)


@dataclasses.dataclass(frozen=True, eq=False)
class FedAvg:
    aggregator: Aggregator = weighted_mean
    """Called as ``aggregator(deltas, weights)``; swap for a robust one (R4)."""
    outer_optimizer: optax.GradientTransformation = dataclasses.field(default_factory=_sgd1)
    """Applied by the server to the pseudo-gradient ``-aggregate(deltas)`` (R5)."""
    client_message: MessageKind = "delta"
    weighted: bool = True
    """Weight each update by the sender's ``n_samples``."""
    staleness: Callable[[int], float] = constant
    """Server multiplies an update of staleness s by ``staleness(s)`` before aggregating (R5)."""
    inner_init: Callable[[PyTree], PyTree] | None = None
    """None: clients keep their inner optimiser state across rounds. Else: reset to
    ``inner_init(params)`` whenever a client adopts the server's params."""

    def __post_init__(self):
        if self.client_message not in ("delta", "params"):
            raise ValueError(f"client_message must be 'delta' or 'params', got {self.client_message!r}")

    def init_state(self, params: PyTree, opt_state: PyTree) -> NodeState:
        return NodeState(
            params=params,
            opt_state=opt_state,
            outer_opt_state=self.outer_optimizer.init(params),
            anchor=params,
        )

    def outgoing(self, state: NodeState, ctx: RoundContext) -> tuple[PyTree, MessageKind]:
        if not ctx.has_data:
            return state.params, "params"
        if self.client_message == "delta":
            return tree_sub(state.params, state.anchor), "delta"
        return state.params, "params"

    def merge(self, state: NodeState, messages: Sequence[Message], ctx: RoundContext) -> NodeState:
        if ctx.has_data:
            return self._client_merge(state, messages)
        return self._server_merge(state, messages, ctx)

    def _client_merge(self, state: NodeState, messages: Sequence[Message]) -> NodeState:
        params_msgs = [m for m in messages if m.kind == "params"]
        if not params_msgs:
            return state
        newest = max(params_msgs, key=lambda m: (m.round, -m.sender))
        if self.inner_init is not None:
            return state.replace(params=newest.payload, opt_state=self.inner_init(newest.payload))
        return state.replace(params=newest.payload)

    def _server_merge(self, state: NodeState, messages: Sequence[Message], ctx: RoundContext) -> NodeState:
        if not messages:
            return state
        deltas = [
            m.payload if m.kind == "delta" else tree_sub(m.payload, state.params) for m in messages
        ]
        factors = [self.staleness(ctx.round - m.round) for m in messages]
        if any(f != 1.0 for f in factors):
            deltas = [jax.tree.map(lambda x, f=f: x * jnp.asarray(f, x.dtype), d) for d, f in zip(deltas, factors)]
        weights = jnp.asarray([m.n_samples for m in messages], jnp.float32) if self.weighted else None
        aggregate, extras = aggregate_with_state(self.aggregator, deltas, weights, state.extras)  # R4: stateful rules
        pseudo_grad = jax.tree.map(jnp.negative, aggregate)
        params, outer = outer_apply(self.outer_optimizer, state.params, pseudo_grad, state.outer_opt_state)
        return state.replace(params=params, outer_opt_state=outer, extras=extras)
