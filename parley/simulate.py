"""In-process simulation of N nodes over ``MemoryNetwork``. Deterministic given the config seed.

    simulate(runtimes, n_rounds, network, eval_every=1) -> SimulationResult
    run(cfg: RunConfig, dataset=None) -> SimulationResult      builds everything from config
    python -m parley.simulate <hydra overrides>                  writes <results_dir>/simulation.json

Each round r: the network clock is set to r; every data-holding node runs ``local_phase`` and
sends; every data-less node drains, merges and sends; every data-holding node drains and merges
(the order of ``runtime.py``). With ``max_delay=0, drop_prob=0`` this is synchronous and gives
the same parameters as the HTTP nodes (omniscient attacks, R4: Byzantine data nodes send after
the honest ones and receive their payloads; ``attacks.py``); otherwise messages arrive late (stale) or never (R6).

``SimulationResult.history[r][i]`` is node i's metrics dict for round r (train loss, messages
received, staleness, and evaluation metrics on evaluation rounds).
"""
from __future__ import annotations

import dataclasses
from typing import Any, Sequence

import jax

from parley.attacks import is_omniscient
from parley.config import RunConfig
from parley.data import FederatedDataset, make_dataset
from parley.runtime import NodeRuntime, RunSpec, build_spec
from parley.transport.memory import MemoryNetwork
from parley.types import Message, NodeState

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

    # Omniscient attacks (R4): Byzantine data nodes send after the honest ones and see their payloads.
    omniscient = bool(runtimes) and is_omniscient(runtimes[0].spec.attack)

    def send(rt: NodeRuntime, r: int, honest=None) -> Message:
        msg = rt.outgoing(r, honest)
        for j in rt.out_neighbours:
            transports[rt.node_id].send(j, msg)
        return msg

    for r in range(n_rounds):
        network.clock = r
        row: list[dict[str, Any]] = [{"round": r} for _ in runtimes]
        honest = []
        for rt in first:
            row[rt.node_id].update(rt.local_phase(r))
            if not (omniscient and rt.byzantine):
                msg = send(rt, r)
                if not rt.byzantine:
                    honest.append(msg.payload)
        if omniscient:
            for rt in first:
                if rt.byzantine:
                    send(rt, r, tuple(honest))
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


def main() -> None:
    import json
    import logging
    from pathlib import Path

    import hydra
    from omegaconf import DictConfig, OmegaConf

    from parley.provenance import run_provenance

    @hydra.main(version_base="1.3", config_path="../configs", config_name="config")
    def _main(dcfg: DictConfig) -> None:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)
        cfg = RunConfig.from_mapping(OmegaConf.to_container(dcfg, resolve=True))
        res = run(cfg)
        for r, row in enumerate(res.history):
            logging.info("round %d: %s", r, {k: round(v, 5) for k, v in row[0].items() if isinstance(v, float)})
        out = Path(cfg.results_dir)
        out.mkdir(parents=True, exist_ok=True)
        path = out / "simulation.json"
        path.write_text(json.dumps({"history": res.history, "config": cfg.to_dict(),
                                    "provenance": run_provenance()}, indent=1))
        logging.info("wrote %s", path)

    _main()


if __name__ == "__main__":
    main()
