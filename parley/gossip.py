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

ClippedGossip (Byzantine-robust gossip; ``algorithm.gossip_rule=clipped``)
--------------------------------------------------------------------------
He, Karimireddy & Jaggi 2022, "Byzantine-robust decentralized learning via ClippedGossip"
(arXiv:2202.01545), Sec. 4.1 / Alg. 1. The merge becomes

    x_i <- x_i + sum_{j received} W_ij clip(x_j - x_i, tau_i),   clip(z, t) = z * min(1, t / |z|)

with ``x`` the half-step (after-local-steps) params, the clipping centre the node's OWN half-step
params, and ``|.|`` the global L2 norm over the whole flattened pytree. Missing neighbours keep
their weight on self, as in ``Gossip``. Implementation: with ``s_j = min(1, tau_i / |x_j - x_i|)``
the update is ``mix(1 - sum_j W_ij s_j, x_i, [W_ij s_j], [x_j])``, the same arithmetic as
``Gossip`` with weights ``W_ij s_j``; so with ``tau = inf`` (every ``s_j = 1``) it IS the
``Gossip`` merge, bit for bit (tested).

Properties (tested in ``tests/numerical/test_clipped_gossip.py``):
* each merge moves ``x_i`` by at most ``tau_i * sum_{j received} W_ij`` (triangle inequality),
  whatever the neighbours send: f Byzantine neighbours with arbitrarily large params move an honest
  node by at most ``tau_i * delta_i`` per round beyond what honest neighbours do, where
  ``delta_i = sum_{j Byzantine} W_ij``;
* the network mean is preserved exactly (no local steps, symmetric delivery) when every node uses
  the SAME tau (``tau_rule=fixed``): ``clip`` is odd, so ``W_ij clip(x_j - x_i) + W_ji clip(x_i -
  x_j) = 0`` for symmetric W. With per-node radii (``tau_rule=adaptive``) the mean moves by
  exactly ``(1/n) sum_{i<j} W_ij (s_ij - s_ji) (x_j - x_i)``, ``s_ij`` the scale node i applied to j.

Clipping radius ``tau_i`` (``algorithm.aggregator_kwargs``):
* ``tau_rule=fixed`` (default): ``tau_i = tau`` for every node and round; ``tau`` is required
  (``inf`` allowed: plain gossip).
* ``tau_rule=adaptive``: the paper's practical rule (Remark 5, App. D.5): sort {self} + received
  neighbours by distance ``|x_j - x_i|`` (self is at 0), take the largest prefix ``S_i`` with
  ``sum_{j in S_i} W_ij <= 1 - delta``, and set ``tau_i = sqrt(sum_{j in S_i} W_ij |x_j - x_i|^2)``.
  ``delta`` (kwarg, default 0) is an upper bound on any honest node's Byzantine weight (the paper's
  delta_max). Recomputed every merge from the messages that arrived; ``tau`` is ignored.
  It is a weighted RMS distance to the closest ``1 - delta`` of the neighbourhood, so with
  ``delta = 0`` the farthest neighbour is still clipped unless all are equidistant.
  Self counts towards the budget. Checked against the arXiv PDF (2202.01545v2, App. D.5) on
  2026-12-08: Eq. 10's radius matches exactly; the extracted text sorts "for all j in N_i" and the
  paper defines N_i without self (N-bar_i := N_i + {i}), but whether D.5 carries the bar is not
  recoverable from the text. Excluding self would let ALL neighbours, Byzantine ones included, fit
  the budget whenever W_ii >= delta, removing the protection the rule exists for (see
  ``test_adaptive_tau_self_weight_must_count``), so we include it. The paper also writes S_i as an
  argmin of ``sum_{j in S} |x_i - x_j|^2`` under the budget; read literally that is the empty set,
  so we follow its prose, "the workers that have the smallest distances" (a sorted prefix).
"""
from __future__ import annotations

import dataclasses
from typing import Sequence

import jax
import numpy as np

from parley.algorithms import RoundContext
from parley.types import Message, MessageKind, NodeState, PyTree

__all__ = ["Gossip", "ClippedGossip", "TAU_RULES", "consensus_distance", "mix", "global_norm"]

TAU_RULES = ("fixed", "adaptive")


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


def global_norm(tree: PyTree) -> float:
    """L2 norm of all leaves flattened together, in float64."""
    return float(np.sqrt(sum(np.sum(np.square(np.asarray(x, np.float64))) for x in jax.tree.leaves(tree))))


def _newest_by_sender(messages: Sequence[Message], ctx: RoundContext) -> dict[int, Message]:
    """Validate ``messages`` and keep the newest (highest round) one per sender."""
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
    return newest


@dataclasses.dataclass(frozen=True, eq=False)
class Gossip:
    """D-PSGD with Metropolis-Hastings weights; missing weight goes to self (module docstring)."""

    def init_state(self, params: PyTree, opt_state: PyTree) -> NodeState:
        return NodeState(params=params, opt_state=opt_state, outer_opt_state=None, anchor=params)

    def outgoing(self, state: NodeState, ctx: RoundContext) -> tuple[PyTree, MessageKind]:
        return state.params, "params"

    def merge(self, state: NodeState, messages: Sequence[Message], ctx: RoundContext) -> NodeState:
        w = ctx.mixing_weights
        newest = _newest_by_sender(messages, ctx)
        if not newest:
            return state
        senders = sorted(newest)
        weights = [float(w[j]) for j in senders]
        self_weight = 1.0 - sum(weights)  # = W_ii + weights of the neighbours that did not arrive
        params = mix(self_weight, state.params, weights, [newest[j].payload for j in senders])
        return state.replace(params=params)


def adaptive_tau(self_weight: float, weights: Sequence[float], dists: Sequence[float], delta: float) -> float:
    """The paper's practical radius (Remark 5): over {self (distance 0, weight ``self_weight`` =
    W_ii)} + neighbours sorted by distance, the largest prefix S with sum_{S} W <= 1 - delta;
    returns sqrt(sum_{j in S} W_j d_j^2)."""
    budget = 1.0 - delta + 1e-12
    total, acc = self_weight, 0.0
    for d, wj in sorted(zip(dists, weights)):
        if total + wj > budget:
            break
        total += wj
        acc += wj * d * d
    return float(np.sqrt(acc))


@dataclasses.dataclass(frozen=True, eq=False)
class ClippedGossip:
    """ClippedGossip (He, Karimireddy & Jaggi 2022): ``x_i += sum_j W_ij clip(x_j - x_i, tau_i)``,
    global-L2 clipping centred at the node's own params; missing weight stays on self (module
    docstring). ``tau_rule``: ``fixed`` (``tau``, may be inf) | ``adaptive`` (``delta``)."""

    tau: float | None = None
    tau_rule: str = "fixed"
    delta: float = 0.0

    def __post_init__(self):
        if self.tau is not None:
            object.__setattr__(self, "tau", float(self.tau))  # "inf" from a CLI override
        object.__setattr__(self, "delta", float(self.delta))
        if self.tau_rule not in TAU_RULES:
            raise ValueError(f"tau_rule must be one of {TAU_RULES}, got {self.tau_rule!r}")
        if self.tau_rule == "fixed" and (self.tau is None or not float(self.tau) > 0):
            raise ValueError(f"ClippedGossip with tau_rule=fixed needs tau > 0 (inf allowed), got {self.tau}")
        if not 0.0 <= float(self.delta) < 1.0:
            raise ValueError(f"delta (Byzantine weight bound) must be in [0, 1), got {self.delta}")

    def init_state(self, params: PyTree, opt_state: PyTree) -> NodeState:
        return NodeState(params=params, opt_state=opt_state, outer_opt_state=None, anchor=params)

    def outgoing(self, state: NodeState, ctx: RoundContext) -> tuple[PyTree, MessageKind]:
        return state.params, "params"

    def radius(self, self_weight: float, weights: Sequence[float], dists: Sequence[float]) -> float:
        if self.tau_rule == "fixed":
            return float(self.tau)
        return adaptive_tau(self_weight, weights, dists, float(self.delta))

    def scales(self, state: NodeState, payloads: Sequence[PyTree], weights: Sequence[float],
               w_self: float) -> tuple[list[float], float]:
        """Per-neighbour clipping factors ``s_j = min(1, tau_i / |x_j - x_i|)`` and ``tau_i``."""
        own = state.params
        dists = [global_norm(jax.tree.map(lambda a, b: np.asarray(b, np.float64) - np.asarray(a, np.float64),
                                          own, p)) for p in payloads]
        tau = self.radius(w_self, weights, dists)
        return [1.0 if d <= tau else tau / d for d in dists], tau

    def merge(self, state: NodeState, messages: Sequence[Message], ctx: RoundContext) -> NodeState:
        w = ctx.mixing_weights
        newest = _newest_by_sender(messages, ctx)
        if not newest:
            return state
        senders = sorted(newest)
        weights = [float(w[j]) for j in senders]
        payloads = [newest[j].payload for j in senders]
        s, _ = self.scales(state, payloads, weights, float(w[ctx.node_id]))
        eff = [wj * sj for wj, sj in zip(weights, s)]
        params = mix(1.0 - sum(eff), state.params, eff, payloads)
        return state.replace(params=params)
