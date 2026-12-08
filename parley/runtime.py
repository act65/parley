"""One node's round protocol, shared by the in-process simulator (``simulate.py``) and the HTTP
node (``node.py``), so both run the *same* code and differ only in how messages travel.

A round r for node i (R1):
    data-holding node ("sends first"):   local_phase(r) -> outgoing(r) -> send -> receive -> merge(r)
    data-less node (e.g. star server):   receive -> merge(r) -> outgoing(r) -> send
so in a star, the clients' round-r updates reach the server in round r and the server's
round-r aggregate reaches the clients in round r. In a graph where every node holds data
(gossip), every node sends, then merges what its neighbours sent that round.

Outgoing pipeline of node i in round r (``outgoing``):
    payload, kind = algorithm.outgoing(state, ctx)
    if privacy.enabled and node has data:  payload = gaussian_mechanism(k_noise(i, r), payload, C, sigma)
    if i is Byzantine:                     payload = attack(k_attack(i, r), payload, AttackContext)
                                           n_samples = attack.report_n_samples or the true count
    Message(payload, sender=i, round=r, n_samples, kind)   -- the SAME message goes to every out-neighbour

Randomness: all keys derive from ``cfg.seed``: initial params are shared by every node
(``init_key(seed)``); each node's batch stream, noise and attack keys are
``fold_in(fold_in(PRNGKey(seed), node_id), stream)`` (then ``fold_in(.., round)``).
"""
from __future__ import annotations

import dataclasses
import logging
from typing import Any, Sequence

import jax
import numpy as np

from parley.aggregators import make_aggregator
from parley.algorithms import Algorithm, FedAvg, RoundContext
from parley.attacks import Attack, AttackContext, make_attack, reported_n_samples
from parley.config import RunConfig
from parley.data import FederatedDataset, batches, make_dataset
from parley.models import Model, make_model
from parley.outer import INNER_STATE_POLICIES, make_staleness, optimizer_from_config
from parley.privacy import gaussian_mechanism
from parley.topology import Topology, make_topology
from parley.trainer import Trainer
from parley.types import Message, NodeState, PyTree

__all__ = [
    "RunSpec",
    "NodeRuntime",
    "build_spec",
    "build_algorithm",
    "dataset_meta",
    "init_key",
    "node_key",
    "STREAM_DATA",
    "STREAM_NOISE",
    "STREAM_ATTACK",
]

log = logging.getLogger(__name__)

STREAM_DATA, STREAM_NOISE, STREAM_ATTACK = 0, 1, 2


def init_key(seed: int) -> jax.Array:
    """Key for the initial parameters, shared by every node."""
    return jax.random.fold_in(jax.random.PRNGKey(seed), 2**30)


def node_key(seed: int, node_id: int, stream: int) -> jax.Array:
    return jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(seed), node_id), stream)


def dataset_meta(data_cfg: dict, n_silos: int) -> tuple[tuple[int, ...], int, str]:
    """(input_shape, n_outputs, task) WITHOUT loading data when the dataset class declares them
    as class attributes (FEMNIST does), so a data-less server needs no data on disk."""
    if data_cfg["name"] == "femnist":
        from parley.data.femnist import FemnistDataset

        return tuple(FemnistDataset.input_shape), FemnistDataset.n_outputs, FemnistDataset.task
    ds = make_dataset(data_cfg, n_silos)
    return tuple(ds.input_shape), ds.n_outputs, ds.task


def build_algorithm(cfg: RunConfig) -> Algorithm:
    a = cfg.algorithm
    if a.name == "gossip":
        return _build_gossip(cfg)
    if a.name != "fedavg":
        raise ValueError(f"unknown algorithm {a.name!r}; expected fedavg or gossip")
    if cfg.topology.name != "star":
        raise ValueError("fedavg needs topology.name=star (node 0 is the server)")
    if a.inner_state not in INNER_STATE_POLICIES:
        raise ValueError(f"algorithm.inner_state must be one of {INNER_STATE_POLICIES}, got {a.inner_state!r}")
    st = a.staleness
    return FedAvg(
        aggregator=make_aggregator(a.aggregator, **a.aggregator_kwargs),
        outer_optimizer=optimizer_from_config(a.outer_optimizer),
        client_message=a.client_message,
        weighted=a.weighted,
        staleness=make_staleness(st.name, st.a, st.b),
        inner_init=optimizer_from_config(cfg.trainer).init if a.inner_state == "reset" else None,
    )


def _build_gossip(cfg: RunConfig) -> Algorithm:
    """Gossip (``gossip.py``): every node holds data and mixes params with MH weights. Ignores
    ``algorithm.client_message`` / aggregator (always sends params). ``algorithm.gossip_rule``:
    ``mix`` (D-PSGD) | ``clipped`` (ClippedGossip; ``algorithm.aggregator_kwargs`` = tau, tau_rule,
    delta). A non-default
    ``algorithm.outer_optimizer`` is applied per node after mixing, via ``outer.NodeOuterStep``
    (pseudo-gradient = anchor - mixed params; decentralised outer momentum)."""
    from parley.gossip import ClippedGossip, Gossip
    from parley.outer import NodeOuterStep

    if cfg.topology.name == "star":
        raise ValueError(
            "gossip needs every node to hold data, but topology.name=star makes node 0 a data-less "
            "server; use algorithm.name=fedavg for star, or topology.name=complete for all-to-all gossip"
        )
    if cfg.privacy.enabled:
        raise ValueError("privacy.enabled needs delta messages; gossip sends params (see parley/gossip.py)")
    a = cfg.algorithm
    if a.gossip_rule == "mix":
        base = Gossip()
    elif a.gossip_rule == "clipped":  # ClippedGossip: tau, tau_rule, delta from aggregator_kwargs
        base = ClippedGossip(**a.aggregator_kwargs)
    else:
        raise ValueError(f"algorithm.gossip_rule must be mix or clipped, got {a.gossip_rule!r}")
    o = a.outer_optimizer
    if o.name == "sgd" and o.learning_rate == 1.0 and not o.momentum:
        return base  # outer sgd(1.0) is the identity on the mixed params
    return NodeOuterStep(base, optimizer_from_config(o))


@dataclasses.dataclass(frozen=True, eq=False)
class RunSpec:
    """Everything shared by all nodes of a run. Built once per process."""

    cfg: RunConfig
    topology: Topology
    model: Model
    trainer: Trainer
    algorithm: Algorithm
    attack: Attack
    init_params: PyTree
    mixing: np.ndarray | None
    """Metropolis-Hastings matrix if the topology is symmetric, else None."""


def build_spec(cfg: RunConfig, n_nodes: int | None = None) -> RunSpec:
    n = n_nodes if n_nodes is not None else cfg.topology.n_nodes
    t = cfg.topology
    topology = make_topology(t.name, n, degree=t.degree, seed=t.seed)
    if cfg.privacy.enabled and cfg.algorithm.client_message != "delta":
        raise ValueError("privacy.enabled requires algorithm.client_message=delta (see privacy.py)")
    input_shape, n_outputs, task = dataset_meta(dict(cfg.data), len(topology.data_nodes()))
    model = make_model(dict(cfg.model), input_shape, n_outputs, task)
    trainer = Trainer(model, optimizer_from_config(cfg.trainer))
    return RunSpec(
        cfg=cfg,
        topology=topology,
        model=model,
        trainer=trainer,
        algorithm=build_algorithm(cfg),
        attack=make_attack(cfg.attack.name, **cfg.attack.kwargs),
        init_params=model.init(init_key(cfg.seed)),
        mixing=topology.mixing_weights() if topology.is_symmetric() else None,
    )


class NodeRuntime:
    """Mutable holder of one node's ``NodeState`` and data stream; the logic is in the pure
    functions it calls (algorithm, trainer, privacy, attack)."""

    def __init__(self, spec: RunSpec, node_id: int, dataset: FederatedDataset | None):
        cfg, topo = spec.cfg, spec.topology
        self.spec, self.node_id = spec, node_id
        self.has_data = topo.has_data(node_id)
        self.sends_first = self.has_data
        self.in_neighbours = tuple(topo.in_neighbours(node_id))
        self.out_neighbours = tuple(topo.out_neighbours(node_id))
        self.byzantine = node_id in cfg.attack.byzantine
        self.silo = None
        self.n_samples = 0
        if self.has_data:
            if dataset is None:
                raise ValueError(f"node {node_id} holds data but no dataset was given")
            if dataset.n_silos != len(topo.data_nodes()):
                raise ValueError(
                    f"dataset has {dataset.n_silos} silos, topology has {len(topo.data_nodes())} data nodes"
                )
            self.silo = dataset.silo(topo.silo_index(node_id))
            self.n_samples = self.silo.n_train
            self._batches = batches(
                node_key(cfg.seed, node_id, STREAM_DATA), self.silo.x_train, self.silo.y_train, cfg.batch_size
            )
        self.central = dataset.central_test() if dataset is not None and not self.has_data else None
        if spec.mixing is not None:
            row = {j: float(spec.mixing[node_id, j]) for j in (node_id, *self.in_neighbours)}
        else:
            row = {}
        self._mixing_row = row
        params = spec.init_params
        self.state: NodeState = spec.algorithm.init_state(params, spec.trainer.init_opt_state(params))

    def context(self, r: int) -> RoundContext:
        return RoundContext(
            node_id=self.node_id,
            round=r,
            has_data=self.has_data,
            n_samples=self.n_samples,
            in_neighbours=self.in_neighbours,
            out_neighbours=self.out_neighbours,
            mixing_weights=self._mixing_row,
        )

    def local_phase(self, r: int) -> dict[str, float]:
        """``local_steps`` optimiser steps from the current params; sets ``anchor`` first."""
        if not self.has_data:
            return {}
        k = self.spec.cfg.local_steps
        xs, ys = zip(*(next(self._batches) for _ in range(k)))
        s = self.state
        params, opt_state, losses = self.spec.trainer.local_update(
            s.params, s.opt_state, np.stack(xs), np.stack(ys)
        )
        self.state = s.replace(params=params, opt_state=opt_state, anchor=s.params)
        return {"train_loss": float(np.mean(losses))}

    def outgoing(self, r: int, honest: tuple[PyTree, ...] | None = None) -> Message:
        """``honest``: the honest data nodes' payloads of round r, for omniscient attacks (R4,
        simulator only; see ``attacks.py``). Ignored by honest nodes."""
        spec, cfg = self.spec, self.spec.cfg
        n_samples = float(self.n_samples)
        payload, kind = spec.algorithm.outgoing(self.state, self.context(r))
        if cfg.privacy.enabled and self.has_data:
            if kind != "delta":
                raise ValueError("privacy needs delta messages")
            key = jax.random.fold_in(node_key(cfg.seed, self.node_id, STREAM_NOISE), r)
            payload = gaussian_mechanism(key, payload, cfg.privacy.clip_norm, cfg.privacy.noise_multiplier)
        if self.byzantine:
            key = jax.random.fold_in(node_key(cfg.seed, self.node_id, STREAM_ATTACK), r)
            ctx = AttackContext(self.node_id, r, kind, self.n_samples, self.out_neighbours,
                                honest=honest, n_byzantine=len(cfg.attack.byzantine),
                                anchor=self.state.anchor)
            payload = spec.attack(key, payload, ctx)
            n_samples = reported_n_samples(spec.attack, ctx)  # an attack may lie about its weight
        return Message(payload=payload, sender=self.node_id, round=r, n_samples=n_samples, kind=kind)

    def merge(self, r: int, messages: Sequence[Message]) -> dict[str, Any]:
        messages = sorted(messages, key=lambda m: (m.sender, m.round))
        self.state = self.spec.algorithm.merge(self.state, messages, self.context(r))
        return {
            "n_received": len(messages),
            "senders": [m.sender for m in messages],
            "max_staleness": max((r - m.round for m in messages), default=0),
        }

    def evaluate(self) -> dict[str, float]:
        """Data nodes: metrics on their own held-out split (``local_*``). Data-less nodes with a
        dataset: metrics on the pooled held-out set (``central_*``)."""
        trainer, params = self.spec.trainer, self.state.params
        out: dict[str, float] = {}
        if self.silo is not None:
            out.update({f"local_{k}": v for k, v in trainer.evaluate(params, self.silo.x_test, self.silo.y_test).items()})
        if self.central is not None:
            out.update({f"central_{k}": v for k, v in trainer.evaluate(params, *self.central).items()})
        return out
