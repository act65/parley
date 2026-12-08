"""One node as its own process, talking HTTP to its peers.

CLI contract (deploy/ and scripts/ depend on it):

    python -m parley.node node.id=<int> 'node.addresses=[host:port,...]' topology.name=<star|ring|complete> \
        [n_rounds=<n>] [results_dir=<dir>] [data=<synthetic|femnist|...>] [<other hydra overrides>]

* ``node.addresses`` lists ALL nodes in id order; the node takes its port from its own entry,
  binds ``node.bind_host`` (default 0.0.0.0), and computes its neighbours from the topology.
  In a star, node 0 is the data-less server; it does not need the dataset on disk (it then skips
  central evaluation and says so in its result file).
* Sync rounds (see ``runtime.py`` for the order). A node waits up to ``node.round_timeout`` s for
  its in-neighbours' messages of the round; peers that miss it are logged, marked dead and not
  waited for again (but are re-admitted if they send). Messages of older rounds are dropped.
* Sends retry with backoff for ``node.send_deadline`` s, so peers may start minutes apart.
* After ``n_rounds`` it flushes sends (at most ``node.flush_timeout`` s), writes
  ``<results_dir>/node-<id>.json`` (per-round metrics, config, transport stats, privacy spent,
  ``run_provenance()``) and ``node-<id>.params.msgpack`` (final params), and exits 0.
"""
from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

from parley.config import RunConfig
from parley.data import make_dataset
from parley.privacy import epsilon
from parley.provenance import run_provenance
from parley.runtime import NodeRuntime, build_spec
from parley.transport.http import HttpTransport
from parley.transport.wire import encode
from parley.types import Message

__all__ = ["RoundCollector", "run_node", "main"]

log = logging.getLogger("parley.node")


class RoundCollector:
    """Waits for one message per expected in-neighbour for a given round (sync rounds)."""

    def __init__(self, transport: HttpTransport, expected: set[int], timeout: float, poll: float = 0.01):
        self.transport, self.expected, self.timeout, self.poll = transport, set(expected), timeout, poll
        self.pending: list[Message] = []
        self.dead: set[int] = set()
        self.n_stale = 0
        self.n_duplicates = 0

    def collect(self, r: int) -> tuple[list[Message], list[int]]:
        wait_for = self.expected - self.dead
        deadline = time.monotonic() + self.timeout
        while True:
            self.pending.extend(self.transport.drain())
            have = {m.sender for m in self.pending if m.round == r}
            if wait_for <= have or time.monotonic() >= deadline:
                break
            time.sleep(self.poll)
        current, seen, keep = [], set(), []
        for m in self.pending:
            if m.round == r:
                if m.sender in seen:
                    self.n_duplicates += 1
                else:
                    seen.add(m.sender)
                    current.append(m)
            elif m.round > r:
                keep.append(m)
            else:
                self.n_stale += 1
        self.pending = keep
        missing = sorted(self.expected - seen)
        newly_dead = set(missing) - self.dead
        if newly_dead:
            log.warning("round %d: no message from %s; not waiting for them again", r, sorted(newly_dead))
        self.dead = (self.dead | set(missing)) - seen
        return current, missing


def _role(rt: NodeRuntime) -> str:
    if not rt.has_data:
        return "server"
    return "client" if rt.spec.topology.name == "star" else "peer"


def run_node(cfg: RunConfig) -> dict[str, Any]:
    nc = cfg.node
    addresses = list(nc.addresses)
    if len(addresses) < 2:
        raise ValueError("node.addresses must list all nodes (at least 2) as host:port")
    if not 0 <= nc.id < len(addresses):
        raise ValueError(f"node.id={nc.id} out of range for {len(addresses)} addresses")
    spec = build_spec(cfg, n_nodes=len(addresses))
    topo, i = spec.topology, nc.id
    n_silos = len(topo.data_nodes())
    central_eval = "enabled"
    if topo.has_data(i):
        dataset = make_dataset(dict(cfg.data), n_silos)
    else:
        try:
            dataset = make_dataset(dict(cfg.data), n_silos)
        except Exception as e:  # the server needs data only for central evaluation
            dataset, central_eval = None, f"skipped: {type(e).__name__}: {e}"
            log.warning("node %d: no dataset (%s); central evaluation skipped", i, e)
    rt = NodeRuntime(spec, i, dataset)
    role = _role(rt)
    log.info("node %d (%s) of %d, topology=%s, in=%s out=%s", i, role, len(addresses), topo.name,
             list(rt.in_neighbours), list(rt.out_neighbours))

    transport = HttpTransport(
        i, addresses, spec.init_params,
        bind_host=nc.bind_host, allowed_senders=rt.in_neighbours,
        request_timeout=nc.request_timeout, send_deadline=nc.send_deadline, max_backoff=nc.max_backoff,
    ).start()
    collector = RoundCollector(transport, set(rt.in_neighbours), nc.round_timeout)

    def broadcast(msg: Message) -> None:
        body = encode(msg)
        for j in rt.out_neighbours:
            transport.send_bytes(j, body)

    rounds: list[dict[str, Any]] = []
    t0 = time.time()
    try:
        for r in range(cfg.n_rounds):
            row: dict[str, Any] = {"round": r}
            if rt.sends_first:
                row.update(rt.local_phase(r))
                broadcast(rt.outgoing(r))
                msgs, missing = collector.collect(r)
                row.update(rt.merge(r, msgs))
            else:
                msgs, missing = collector.collect(r)
                row.update(rt.merge(r, msgs))
                broadcast(rt.outgoing(r))
            row["missing"] = missing
            if (r + 1) % cfg.eval_every == 0 or r == cfg.n_rounds - 1:
                row.update(rt.evaluate())
            row["elapsed_s"] = round(time.time() - t0, 3)
            rounds.append(row)
            log.info("node %d round %d: %s", i, r,
                     {k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()})
        flushed = transport.flush(nc.flush_timeout)
        if not flushed:
            log.warning("node %d: some sends still pending after %.0f s", i, nc.flush_timeout)
        time.sleep(nc.linger)
    finally:
        transport.close()

    privacy = None
    if cfg.privacy.enabled and rt.has_data:
        eps, alpha = epsilon(cfg.privacy.noise_multiplier, cfg.n_rounds, cfg.privacy.delta)
        privacy = {"epsilon": eps, "delta": cfg.privacy.delta, "alpha": alpha, "releases": cfg.n_rounds,
                   "adjacency": "any change to this node's dataset (sensitivity 2C); see parley/privacy.py"}
    result = {
        "node_id": i,
        "role": role,
        "n_nodes": len(addresses),
        "n_samples": rt.n_samples,
        "central_eval": central_eval if not rt.has_data else "n/a",
        "rounds": rounds,
        "transport": dict(transport.stats, stale_dropped=collector.n_stale, duplicates=collector.n_duplicates),
        "privacy": privacy,
        "config": cfg.to_dict(),
        "provenance": run_provenance(),
    }
    out = Path(cfg.results_dir)
    out.mkdir(parents=True, exist_ok=True)
    from flax import serialization

    (out / f"node-{i}.params.msgpack").write_bytes(serialization.msgpack_serialize(
        serialization.to_state_dict(rt.state.params)))
    (out / f"node-{i}.json").write_text(json.dumps(result, indent=1))
    log.info("node %d done in %.1f s; wrote %s", i, time.time() - t0, out / f"node-{i}.json")
    return result


def main() -> None:
    import hydra
    from omegaconf import DictConfig, OmegaConf

    @hydra.main(version_base="1.3", config_path="../configs", config_name="config")
    def _main(dcfg: DictConfig) -> None:
        cfg = RunConfig.from_mapping(OmegaConf.to_container(dcfg, resolve=True))
        logging.basicConfig(level=logging.INFO, format=f"%(asctime)s node{cfg.node.id} %(levelname)s %(message)s",
                            force=True)
        run_node(cfg)

    _main()


if __name__ == "__main__":
    sys.exit(main())
