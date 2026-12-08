"""In-process simulation of N nodes over ``MemoryNetwork``. Deterministic given the config seed.

    simulate(runtimes, n_rounds, network, eval_every=1) -> SimulationResult
    run(cfg: RunConfig, dataset=None) -> SimulationResult      builds everything from config

Each round r: the network clock is set to r; every data-holding node runs ``local_phase`` and
sends; every data-less node drains, merges and sends; every data-holding node drains and merges
(the order of ``runtime.py``). With ``max_delay=0, drop_prob=0`` this is synchronous and gives
the same parameters as the HTTP nodes; otherwise messages arrive late (stale) or never (R6).

``SimulationResult.history[r][i]`` is node i's metrics dict for round r (train loss, messages
received, staleness, and evaluation metrics on evaluation rounds).
"""
from __future__ import annotations

import dataclasses
from typing import Any, Sequence

import jax

from deai.config import RunConfig
from deai.data import FederatedDataset, make_dataset
from deai.runtime import NodeRuntime, RunSpec, build_spec
from deai.transport.memory import MemoryNetwork
from deai.types import NodeState

__all__ = ["SimulationResult", "simulate", "run", "build_runtimes", "delivery_key"]


@dataclasses.dataclass
class SimulationResult:
    states: list[NodeState]
    history: list[list[dict[str, Any]]]
    network: MemoryNetwork
    runtimes: list[NodeRuntime]


def delivery_key(seed: int) -> jax.Array:
    return jax.random.fold_in(jax.random.PRNGKey(seed), 2**30 + 1)


def build_runtimes(spec: RunSpec, dataset: FederatedDataset | None = None) -> list[NodeRuntime]:
    if dataset is None:
        dataset = make_dataset(dict(spec.cfg.data), len(spec.topology.data_nodes()))
    return [NodeRuntime(spec, i, dataset) for i in range(spec.topology.n_nodes)]


def simulate(
    runtimes: Sequence[NodeRuntime], n_rounds: int, network: MemoryNetwork, eval_every: int = 1
) -> SimulationResult:
    transports = [network.transport(rt.node_id) for rt in runtimes]
    first = [rt for rt in runtimes if rt.sends_first]
    later = [rt for rt in runtimes if not rt.sends_first]
    history: list[list[dict[str, Any]]] = []

    def send(rt: NodeRuntime, r: int) -> None:
        msg = rt.outgoing(r)
        for j in rt.out_neighbours:
            transports[rt.node_id].send(j, msg)

    for r in range(n_rounds):
        network.clock = r
        row: list[dict[str, Any]] = [{"round": r} for _ in runtimes]
        for rt in first:
            row[rt.node_id].update(rt.local_phase(r))
            send(rt, r)
        for rt in later:
            row[rt.node_id].update(rt.merge(r, transports[rt.node_id].drain()))
            send(rt, r)
        for rt in first:
            row[rt.node_id].update(rt.merge(r, transports[rt.node_id].drain()))
        if (r + 1) % eval_every == 0 or r == n_rounds - 1:
            for rt in runtimes:
                row[rt.node_id].update(rt.evaluate())
        history.append(row)
    return SimulationResult([rt.state for rt in runtimes], history, network, list(runtimes))


def run(cfg: RunConfig, dataset: FederatedDataset | None = None) -> SimulationResult:
    spec = build_spec(cfg)
    runtimes = build_runtimes(spec, dataset)
    d = cfg.delivery
    network = MemoryNetwork(spec.topology.n_nodes, d.max_delay, d.drop_prob, delivery_key(cfg.seed))
    return simulate(runtimes, cfg.n_rounds, network, cfg.eval_every)
