"""Gossip (D-PSGD) vs star FedAvg on FEMNIST, in the in-process simulator.

Claim under test: with no server, gossip on a sparse graph (ring, random-regular) reaches pooled
held-out accuracy close to star FedAvg and far above training alone, at a consensus distance that
falls with the graph's spectral gap (complete < random-regular < ring), and with a per-round
message count set by the graph (star 2n, ring 2n, random-regular d n, complete n(n-1)).

Arms (same seeds, same writers, same silos, same model init and hyper-parameters in every arm):
    star      FedAvg, 1 data-less server + n clients (weighted by n_samples; library default)
    complete  gossip on the complete graph of n nodes (= unweighted averaging every round)
    rr        gossip on a random d-regular graph (topology seed = run seed)
    ring      gossip on a ring
    none      control: gossip on a ring with every message dropped (each node trains alone)

Metrics per evaluation round, over the n data-holding nodes: accuracy of each node's model on the
POOLED held-out set (all writers' test splits; mean / min / max over nodes), consensus distance
(1/n) sum_i ||x_i - xbar||^2 over parameters, and messages / bytes sent and delivered per round
(bytes = msgpack wire size, ``parley.transport.wire.encode``, times messages).

    python experiments/gossip/run.py                       # small default budget (~minutes)
    python experiments/gossip/run.py --tag main --writers 96 --rounds 20 --eval-every 4 --seeds 0 1 2

Writes ``results/<tag>/<arm>_seed<seed>.json`` (rows, config, wall time, ``run_provenance()``).
Needs the FEMNIST cache (``scripts/get_femnist.py``; ``FEMNIST_DIR``).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import jax
import numpy as np

from parley.config import RunConfig
from parley.data.femnist import FemnistDataset
from parley.gossip import consensus_distance
from parley.provenance import run_provenance
from parley.runtime import NodeRuntime, build_spec
from parley.simulate import delivery_key, simulate
from parley.transport.memory import MemoryNetwork
from parley.transport.wire import encode
from parley.types import Message

HERE = Path(__file__).resolve().parent
ARMS = ("star", "complete", "rr", "ring", "none")


class Tracked(NodeRuntime):
    """A NodeRuntime whose evaluation is on the pooled held-out set, and which keeps a copy of its
    params at every evaluation round (for the consensus distance)."""

    pooled: tuple[np.ndarray, np.ndarray]

    def evaluate(self) -> dict[str, float]:
        self.snapshots.append(jax.device_get(self.state.params))
        m = self.spec.trainer.evaluate(self.state.params, *self.pooled)
        return {f"pooled_{k}": v for k, v in m.items()}


def arm_config(arm: str, args, seed: int) -> dict:
    n = args.n_nodes
    topo = {"star": {"name": "star", "n_nodes": n + 1},
            "complete": {"name": "complete", "n_nodes": n},
            "rr": {"name": "random_regular", "n_nodes": n, "degree": args.degree, "seed": seed},
            "ring": {"name": "ring", "n_nodes": n},
            "none": {"name": "ring", "n_nodes": n}}[arm]
    return {
        "seed": seed, "n_rounds": args.rounds, "local_steps": args.local_steps, "batch_size": args.batch_size,
        "eval_every": args.eval_every, "results_dir": str(HERE / "results"),
        "data": {"name": "femnist", "max_writers": args.writers, "seed": seed},
        "model": {"name": "cnn", "depth": 2, "width": args.width},
        "trainer": {"name": "sgd", "learning_rate": args.lr},
        "topology": topo,
        "algorithm": {"name": "fedavg" if arm == "star" else "gossip"},
        "delivery": {"drop_prob": 1.0 if arm == "none" else 0.0},
    }


def run_arm(arm: str, args, seed: int, dataset: FemnistDataset) -> dict:
    cfg = RunConfig.from_mapping(arm_config(arm, args, seed))
    spec = build_spec(cfg)
    pooled = dataset.central_test()
    rts = []
    for i in range(spec.topology.n_nodes):
        rt = Tracked(spec, i, dataset)
        rt.pooled, rt.snapshots = pooled, []
        rts.append(rt)
    net = MemoryNetwork(spec.topology.n_nodes, cfg.delivery.max_delay, cfg.delivery.drop_prob, delivery_key(seed))
    t0 = time.time()
    res = simulate(rts, cfg.n_rounds, net, cfg.eval_every)
    wall = time.time() - t0

    msg_bytes = len(encode(Message(spec.init_params, 0, 0, 1.0, "params")))
    data_nodes = spec.topology.data_nodes()
    rows = []
    for k, r in enumerate(r for r in range(cfg.n_rounds) if "pooled_accuracy" in res.history[r][data_nodes[0]]):
        acc = np.array([res.history[r][i]["pooled_accuracy"] for i in data_nodes])
        loss = np.array([res.history[r][i]["pooled_loss"] for i in data_nodes])
        sent = [e for e in net.log if e.round == r]
        delivered = sum(e.deliver_round is not None for e in sent)
        rows.append({
            "round": r + 1,  # rounds completed
            "acc_mean": float(acc.mean()), "acc_min": float(acc.min()), "acc_max": float(acc.max()),
            "loss_mean": float(loss.mean()),
            "consensus": consensus_distance([rts[i].snapshots[k] for i in data_nodes]),
            "messages_sent": len(sent), "messages_delivered": delivered,
            "bytes_sent": len(sent) * msg_bytes, "bytes_delivered": delivered * msg_bytes,
        })
    train_loss = [float(np.mean([res.history[r][i]["train_loss"] for i in data_nodes])) for r in range(cfg.n_rounds)]
    return {"arm": arm, "seed": seed, "rows": rows, "train_loss": train_loss, "message_bytes": msg_bytes,
            "n_data_nodes": len(data_nodes), "n_train": [rts[i].n_samples for i in data_nodes],
            "n_pooled_test": int(len(pooled[1])), "wall_s": round(wall, 1), "config": cfg.to_dict(),
            "provenance": run_provenance()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tag", default="small")
    p.add_argument("--arms", nargs="+", default=list(ARMS), choices=ARMS)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    p.add_argument("--n-nodes", type=int, default=8)
    p.add_argument("--writers", type=int, default=64, help="FEMNIST writers kept (split over n nodes)")
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--local-steps", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--width", type=int, default=16)
    p.add_argument("--degree", type=int, default=4)
    p.add_argument("--eval-every", type=int, default=2)
    args = p.parse_args()
    out = HERE / "results" / args.tag
    out.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        dataset = FemnistDataset(n_silos=args.n_nodes, max_writers=args.writers, seed=seed)
        for arm in args.arms:
            r = run_arm(arm, args, seed, dataset)
            r["args"] = vars(args)
            (out / f"{arm}_seed{seed}.json").write_text(json.dumps(r, indent=1))
            last = r["rows"][-1]
            print(f"seed {seed} {arm:8s} acc {last['acc_mean']:.3f} [{last['acc_min']:.3f}, {last['acc_max']:.3f}] "
                  f"consensus {last['consensus']:.3g} msgs/round {last['messages_sent']} "
                  f"MB/round {last['bytes_sent'] / 1e6:.2f} ({r['wall_s']} s)", flush=True)


if __name__ == "__main__":
    main()
