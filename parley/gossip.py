"""Gossip learning: decentralised SGD (D-PSGD, Lian et al. 2017, arXiv:1705.09056), no server.

Every node holds data. Round r of node i (the order is ``runtime.py``'s, for data-holding nodes):

    local_phase:  x_i^{r+1/2} = K local optimiser steps from x_i^r
    outgoing:     send x_i^{r+1/2} ("params") to every out-neighbour
    merge:        x_i^{r+1}   = sum_j W_ij x_j^{r+1/2}            (j over {i} + in-neighbours)

with ``W`` the Metropolis-Hastings matrix of the graph (``ctx.mixing_weights``, row i). ``W`` is
symmetric and doubly stochastic, so with no local steps the network average is preserved exactly
and the disagreement ``x - mean(x)`` contracts by the second-largest eigenvalue modulus of ``W``
each round. On a complete graph ``W = 11^T / n`` and one round is exact (unweighted) averaging.

Interface (the ``Algorithm`` protocol of ``algorithms.py``):

    Gossip().init_state(params, opt_state) -> NodeState
    Gossip().outgoing(state, ctx) -> (state.params, "params")
    Gossip().merge(state, messages, ctx) -> NodeState
    consensus_distance(params_list) -> float       (1/n) sum_i ||x_i - mean_j x_j||^2

Design decisions
----------------
* **Missing messages: their weight goes to self** (not renormalisation over what arrived):

      x_i <- x_i + sum_{j received} W_ij (x_j - x_i).

  Each delivered message moves i towards j by ``W_ij (x_j - x_i)``. Because ``W`` is symmetric,
  the two directions of an edge cancel in the network sum, so the average is preserved exactly
  whenever drops are *symmetric* (both directions of an edge delivered or both lost). A one-way
  delivery j -> i (i -> j lost) shifts the average by exactly ``W_ij (x_j - x_i) / n``; nothing
  else moves it. Renormalising (``x_i <- sum_{j in {i}+received} W_ij x_j / sum W_ij``) shifts the
  average even under symmetric drops, because the effective matrix is no longer column-stochastic.
  Both rules keep every update a convex combination (so values stay in the hull of the inputs) and
  make a consensus a fixed point. Tested in ``tests/numerical/test_gossip_mixing.py``.
* **Stale and duplicate messages**: of several messages from the same sender in one merge, only
  the newest (highest ``round``) is mixed; older ones are superseded. A stale message (sent in an
  earlier round) is mixed with the full weight ``W_ij``, as in bounded-staleness async gossip; it
  does not preserve the average (the sender has moved on), but the update is still convex, so the
  nodes still reach a consensus (tested with simulated delays).
* **Inner optimiser state** (``NodeState.opt_state``: momentum, Adam moments) is local, is neither
  sent nor mixed, and persists across rounds: the next round's local steps continue from it at the
  mixed parameters (as per-node momentum buffers in D-PSGD implementations do). The same holds for
  FedAvg clients here. ``outer_opt_state`` is unused (None).
* **Deltas are not supported.** A delta ``x_j^{r+1/2} - x_j^r`` is only useful to a receiver that
  knows ``x_j^r``, which in gossip it does not (each node's round start is its own mixture).
  Mixing deltas against the receiver's own anchor (``x_i + sum_j W_ij delta_j``) has no consensus
  term at all, and replica schemes (CHOCO-style ``x_hat_j += delta``) desynchronise for good under
  a single dropped message. So gossip always sends "params", ``algorithm.client_message`` is
  ignored, and ``privacy.enabled`` (which needs deltas) is refused at build time.
* Star is refused (``runtime.build_algorithm``): the star's node 0 is a data-less server that
  merges before it sends, so the round is not D-PSGD; use ``fedavg`` there, or ``complete`` for
  all-to-all gossip.
"""
from __future__ import annotations

import dataclasses
from typing import Sequence

import jax
import numpy as np

from parley.algorithms import RoundContext
from parley.types import Message, MessageKind, NodeState, PyTree

__all__ = ["Gossip", "consensus_distance", "mix"]


def mix(self_weight: float, own: PyTree, weights: Sequence[float], others: Sequence[PyTree]) -> PyTree:
    """``self_weight * own + sum_k weights[k] * others[k]``, leaf by leaf.

    Uses plain arithmetic operators, so numpy float64 leaves stay float64 (tests) and jax float32
    leaves stay float32 (python float weights are weakly typed)."""

    def leaf(a, *bs):
        out = self_weight * a
        for w, b in zip(weights, bs):
            out = out + w * b
        return out

    return jax.tree.map(leaf, own, *others)


def consensus_distance(params: Sequence[PyTree]) -> float:
    """Mean squared distance of the nodes' parameters to their average:
    ``(1/n) sum_i ||x_i - xbar||^2`` (all leaves flattened together), in float64."""
    flat = np.stack([np.concatenate([np.ravel(np.asarray(x, np.float64)) for x in jax.tree.leaves(p)])
                     for p in params])
    return float(np.mean(np.sum((flat - flat.mean(axis=0)) ** 2, axis=1)))


@dataclasses.dataclass(frozen=True, eq=False)
class Gossip:
    """D-PSGD with Metropolis-Hastings weights; missing weight goes to self (module docstring)."""

    def init_state(self, params: PyTree, opt_state: PyTree) -> NodeState:
        return NodeState(params=params, opt_state=opt_state, outer_opt_state=None, anchor=params)

    def outgoing(self, state: NodeState, ctx: RoundContext) -> tuple[PyTree, MessageKind]:
        return state.params, "params"

    def merge(self, state: NodeState, messages: Sequence[Message], ctx: RoundContext) -> NodeState:
        w = ctx.mixing_weights
        if not w:
            raise ValueError(
                f"gossip node {ctx.node_id} has no mixing weights: the topology must be symmetric"
            )
        newest: dict[int, Message] = {}
        for m in messages:
            if m.kind != "params":
                raise ValueError(f"gossip mixes 'params' messages, got {m.kind!r} from node {m.sender}")
            if m.sender == ctx.node_id or m.sender not in w:
                raise ValueError(f"node {ctx.node_id} got a message from {m.sender}, not an in-neighbour")
            if m.sender not in newest or m.round > newest[m.sender].round:
                newest[m.sender] = m
        if not newest:
            return state
        senders = sorted(newest)
        weights = [float(w[j]) for j in senders]
        self_weight = 1.0 - sum(weights)  # = W_ii + weights of the neighbours that did not arrive
        params = mix(self_weight, state.params, weights, [newest[j].payload for j in senders])
        return state.replace(params=params)
