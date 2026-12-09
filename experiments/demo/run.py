"""The headline experiment: four claims about parley on FEMNIST, one panel each.

    1. why federate      pooled held-out accuracy vs round: star FedAvg, local-only (each client
                         alone; mean and worst client), centralised (all data pooled, same model,
                         same total gradient steps)
    2. no server         accuracy vs cumulative bytes sent: star FedAvg vs gossip on ring,
                         random-regular and complete graphs
    3. robustness        final accuracy vs number of Byzantine nodes f under the ``sign_flip`` attack
                         (sends -10 x its update): FedAvg mean, FedAvg trimmed mean, plain gossip,
                         ClippedGossip
    4. infrequent comms  final accuracy vs local steps per round K at a fixed budget of local steps
                         per client: FedAvg, DiLoCo (outer Nesterov), FedAdam, each with its outer
                         learning rate tuned over a 5-point grid on a separate tuning seed

Everything runs in the in-process simulator (``parley.simulate.simulate``), synchronous rounds.
Every arm uses the same FEMNIST writer subsample and split (data seed 0), the same CNN, the same
inner optimiser (SGD, fixed lr, batch 32) and the same run seeds; a seed sets the initial
parameters (shared by all nodes), each node's batch order and the random-regular graph.
Details and the reasons for each choice: README.md in this directory.

    uv run python experiments/demo/run.py --scale small      # smoke run, a few minutes
    uv run python experiments/demo/run.py --scale full       # the published figure (bigbox)
    uv run python experiments/demo/run.py --scale full --list    # the job list, nothing run

One JSON per (arm, seed) in ``results/<scale>/`` (rows per evaluation round, config, wall time,
``run_provenance()``). Existing files are skipped, so a run resumes where it stopped; a missing
arm (e.g. ClippedGossip before the library has it) is skipped with a message and runs on the
next invocation once the library supports it. Set ``PARLEY_GIT_COMMIT`` when the code was copied
without ``.git`` (``vm-run``). Needs the FEMNIST cache: ``scripts/get_femnist.py``, ``FEMNIST_DIR``.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import dataclasses
import json
import multiprocessing as mp
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
DATA_SEED = 0          # writer subsample + per-writer train/test split: fixed for every run
TUNE_SEED = 100        # panel-4 tuning and the ClippedGossip radius pilot; never an eval seed


@dataclasses.dataclass(frozen=True)
class Scale:
    writers: int          # FEMNIST writers kept (>= 10 samples each), grouped into n_nodes silos
    n_nodes: int          # data-holding nodes (star adds a data-less server)
    width: int            # CNN channels (depth 2)
    local_steps: int      # K for panels 1-3
    rounds: int           # R for panels 1-3; panel 4 keeps the budget T = K * R steps per client
    n_evals: int          # evaluation points per curve
    seeds: tuple[int, ...]
    byzantine: tuple[int, ...]       # panel 3: f values (f = 0 included)
    outer_ks: tuple[int, ...]        # panel 4: K values (each divides T)
    lr: float = 0.05                 # inner SGD learning rate, every arm
    batch_size: int = 32
    degree: int = 4                  # random-regular degree
    grid: tuple[int, ...] = (0, 1, 2, 3, 4)   # indices into each GRID row used at this scale


SCALES = {
    # smoke test: same pipeline, every panel, tiny budget; numbers are not meaningful
    "small": Scale(writers=60, n_nodes=10, width=8, local_steps=5, rounds=16, n_evals=4,
                   seeds=(0, 1, 2), byzantine=(0, 2), outer_ks=(2, 20), grid=(1, 3), lr=0.1),
    # the published figure. Budget (2026-12-08): ~1.25 h on a 22-vCPU VM, hence width 8 (3.8x
    # cheaper per step than width 16 when 22 runs share the machine) and 3 seeds; inner lr 0.1 and
    # R = 300 from the pilot in results/pilot-lr*/ (README, "Pilot")
    "full": Scale(writers=200, n_nodes=10, width=8, local_steps=10, rounds=300, n_evals=30,
                  seeds=(0, 1, 2), byzantine=(0, 1, 2, 3), outer_ks=(1, 10, 50), lr=0.1),
}

# Panel 4: one knob per arm (the outer learning rate), 5 values each. Centres from
# experiments/outer (best lr there: FedAvg 1-8, DiLoCo 0.7-1.5, FedAdam 0.03-0.1, several at a
# grid edge), so each grid spans a factor of 16-100 around those values.
GRID = {
    "fedavg": (0.5, 1.0, 2.0, 4.0, 8.0),
    "diloco": (0.1, 0.3, 0.7, 1.5, 3.0),
    "fedadam": (0.003, 0.01, 0.03, 0.1, 0.3),
}
ATTACK = ("sign_flip", {"scale": 10.0})  # sends -10 x its update; README: why not scaling or scale 1
TRIM = 3                                  # trimmed mean drops 3 per side = the largest f in "full"


def outer_optimizer(arm: str, lr: float) -> dict:
    if arm == "fedavg":
        return {"name": "sgd", "learning_rate": lr}
    if arm == "diloco":
        return {"name": "sgd", "learning_rate": lr, "momentum": 0.9, "nesterov": True}
    if arm == "fedadam":
        return {"name": "fedadam", "learning_rate": lr}
    raise ValueError(arm)


# --------------------------------------------------------------------------- arms


def base(sc: Scale, seed: int, local_steps: int | None = None, rounds: int | None = None) -> dict:
    K = local_steps or sc.local_steps
    R = rounds or sc.rounds
    return {
        "seed": seed, "n_rounds": R, "local_steps": K, "batch_size": sc.batch_size,
        "eval_every": max(1, R // sc.n_evals),
        "data": {"name": "femnist", "max_writers": sc.writers, "seed": DATA_SEED, "test_fraction": 0.2,
                 "min_samples_per_writer": 10},
        "model": {"name": "cnn", "depth": 2, "width": sc.width},
        "trainer": {"name": "sgd", "learning_rate": sc.lr},
    }


def star(sc: Scale, d: dict, **algo) -> dict:
    return {**d, "topology": {"name": "star", "n_nodes": sc.n_nodes + 1}, "algorithm": algo}


def gossip(sc: Scale, d: dict, graph: str, seed: int, **algo) -> dict:
    topo = {"name": graph, "n_nodes": sc.n_nodes}
    if graph == "random_regular":
        topo.update(degree=sc.degree, seed=seed)
    return {**d, "topology": topo, "algorithm": {"name": "gossip", **algo}}


def attacked(cfg: dict, f: int, first_data_node: int) -> dict:
    """The first f data silos are Byzantine (star: clients 1..f; gossip: nodes 0..f-1). Gossip
    sends params, so its attack acts on the local update (``relative_to_anchor``: sends
    anchor - 10 (x - anchor)), the analogue of FedAvg's attacked delta."""
    if f == 0:
        return cfg
    name, kw = ATTACK
    if cfg["algorithm"].get("name") == "gossip":
        kw = {**kw, "relative_to_anchor": True}
    return {**cfg, "attack": {"name": name, "byzantine": list(range(first_data_node, first_data_node + f)),
                              "kwargs": kw}}


@dataclasses.dataclass(frozen=True)
class Job:
    arm: str              # result-file stem; unique per configuration
    seed: int
    cfg: dict | None      # None: not yet resolvable (depends on other results)
    panels: tuple[int, ...]
    meta: dict
    central: bool = False         # one client holding the pooled data (panel 1 control)
    record_distance: bool = False  # log honest neighbour distances (ClippedGossip radius pilot)


def static_jobs(sc: Scale) -> list[Job]:
    """Jobs that need no other result."""
    jobs = []
    K, R, n = sc.local_steps, sc.rounds, sc.n_nodes
    for s in sc.seeds:
        b = base(sc, s)
        jobs += [
            Job("fedavg", s, star(sc, b), (1, 2, 3), {"family": "fedavg", "f": 0}),
            Job("local", s, {**gossip(sc, b, "ring", s), "delivery": {"drop_prob": 1.0}}, (1,), {}),
            # all data in one silo, n*K steps per round: same total gradient steps (and samples) per round
            Job("central", s, {**base(sc, s, local_steps=n * K), "topology": {"name": "star", "n_nodes": 2},
                                "algorithm": {}}, (1,), {}, central=True),
            Job("gossip_ring", s, gossip(sc, b, "ring", s), (2,), {}),
            Job("gossip_rr", s, gossip(sc, b, "random_regular", s), (2,), {}),
            Job("gossip_complete", s, gossip(sc, b, "complete", s), (2, 3), {"family": "gossip", "f": 0},
                record_distance=True),
        ]
        for f in sc.byzantine:
            if f > 0:
                jobs.append(Job(f"byz_mean_f{f}", s, attacked(star(sc, b), f, 1), (3,), {"family": "fedavg", "f": f}))
                jobs.append(Job(f"byz_gossip_f{f}", s, attacked(gossip(sc, b, "complete", s), f, 0), (3,),
                                {"family": "gossip", "f": f}))
            jobs.append(Job(f"byz_trimmed_f{f}", s,
                            attacked(star(sc, b, aggregator="trimmed_mean", aggregator_kwargs={"trim": TRIM}), f, 1),
                            (3,), {"family": "trimmed", "f": f}))
    # ClippedGossip radius pilot: plain gossip, no attack, on the tuning seed
    jobs.append(Job("gossip_complete", TUNE_SEED, gossip(sc, base(sc, TUNE_SEED), "complete", TUNE_SEED), (),
                    {"pilot": "clip_radius"}, record_distance=True))
    T = K * R
    for arm, lrs in GRID.items():
        for k in sc.outer_ks:
            for i in sc.grid:
                lr = lrs[i]
                cfg = star(sc, base(sc, TUNE_SEED, local_steps=k, rounds=T // k),
                           outer_optimizer=outer_optimizer(arm, lr))
                jobs.append(Job(f"outer_{arm}_K{k}_lr{lr:g}", TUNE_SEED, cfg, (), {"family": arm, "K": k, "lr": lr,
                                                                                    "phase": "tune"}))
    return jobs


def result_path(out: Path, arm: str, seed: int) -> Path:
    return out / f"{arm}__s{seed}.json"


def load_result(out: Path, arm: str, seed: int) -> dict | None:
    p = result_path(out, arm, seed)
    return json.loads(p.read_text()) if p.exists() else None


def best_lr(sc: Scale, out: Path, arm: str, k: int) -> tuple[float | None, dict]:
    """Best outer lr for (arm, K) by final accuracy on the tuning seed; None until all are done."""
    scores = {}
    for i in sc.grid:
        lr = GRID[arm][i]
        r = load_result(out, f"outer_{arm}_K{k}_lr{lr:g}", TUNE_SEED)
        if r is None:
            return None, scores
        scores[lr] = r["rows"][-1]["acc_mean"]
    return max(scores, key=lambda lr: (scores[lr], -lr)), scores


def clip_radius(out: Path) -> float | None:
    """ClippedGossip radius tau: the median honest neighbour distance ||x_j - x_i|| (before mixing)
    in plain gossip on the complete graph, no attack, tuning seed, over the second half of training.
    One rule, no grid: the same treatment as the trimmed mean's fixed trim (no tuning on attacks)."""
    r = load_result(out, "gossip_complete", TUNE_SEED)
    if r is None:
        return None
    d = [row["neighbour_distance"] for row in r["rows"]]
    d = sorted(d[len(d) // 2:])
    return float(d[len(d) // 2])


def dependent_jobs(sc: Scale, out: Path) -> tuple[list[Job], list[str]]:
    """Jobs that need tuning results; returns (resolvable jobs, notes on what is still waiting)."""
    jobs, waiting = [], []
    K, R = sc.local_steps, sc.rounds
    T = K * R
    for arm in GRID:
        for k in sc.outer_ks:
            lr, _ = best_lr(sc, out, arm, k)
            if lr is None:
                waiting.append(f"outer_{arm}_K{k}: tuning")
                continue
            for s in sc.seeds:
                cfg = star(sc, base(sc, s, local_steps=k, rounds=T // k), outer_optimizer=outer_optimizer(arm, lr))
                jobs.append(Job(f"outer_{arm}_K{k}_lr{lr:g}", s, cfg, (4,), {"family": arm, "K": k, "lr": lr,
                                                                              "phase": "eval"}))
    tau = clip_radius(out)
    if tau is None:
        waiting.append("clipped gossip: radius pilot")
    else:
        for s in sc.seeds:
            b = base(sc, s)
            for f in sc.byzantine:
                cfg = attacked(gossip(sc, b, "complete", s, gossip_rule="clipped", aggregator_kwargs={"tau": tau}), f, 0)
                jobs.append(Job(f"byz_clipped_f{f}", s, cfg, (3,), {"family": "clipped", "f": f, "tau": tau}))
    return jobs, waiting


def unavailable(cfg: dict) -> str | None:
    """Why this parley cannot run ``cfg`` (unknown config key / algorithm), else None."""
    from parley.config import RunConfig
    from parley.runtime import build_algorithm

    try:
        build_algorithm(RunConfig.from_mapping(cfg))
    except (ValueError, TypeError, KeyError) as e:
        return str(e)
    return None


# --------------------------------------------------------------------------- one run (worker)

_DATA: dict = {}


def _dataset(cfg, n_silos: int):
    from parley.data.femnist import FemnistDataset

    d = dict(cfg.data)
    key = (n_silos, d["max_writers"], d["seed"])
    if key not in _DATA:
        _DATA[key] = FemnistDataset(n_silos=n_silos, max_writers=d["max_writers"], seed=d["seed"],
                                    test_fraction=d["test_fraction"],
                                    min_samples_per_writer=d["min_samples_per_writer"])
    return _DATA[key]


def run_job(job: Job, out_dir: str) -> str:
    import jax
    import jax.numpy as jnp
    import numpy as np

    from parley.config import RunConfig
    from parley.provenance import run_provenance
    from parley.runtime import NodeRuntime, build_spec
    from parley.simulate import delivery_key, simulate
    from parley.transport.memory import MemoryNetwork
    from parley.transport.wire import encode
    from parley.types import Message

    path = result_path(Path(out_dir), job.arm, job.seed)
    if path.exists():
        return f"skip {path.name} (exists)"
    cfg = RunConfig.from_mapping(job.cfg)
    spec = build_spec(cfg)
    topo = spec.topology
    data_nodes = topo.data_nodes()
    dataset = _dataset(cfg, len(data_nodes))
    pooled = dataset.central_test()
    has_server = len(data_nodes) < topo.n_nodes
    byz = set(cfg.attack.byzantine)
    honest = [i for i in data_nodes if i not in byz]
    R = cfg.n_rounds
    eval_rounds = {r for r in range(R) if (r + 1) % cfg.eval_every == 0 or r == R - 1}

    def sqdist(a, b) -> float:
        return float(sum(jnp.sum((x - y) ** 2) for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b))))

    class Tracked(NodeRuntime):
        """Evaluates on the POOLED held-out set only: the server in a star (its clients hold the
        same params after the broadcast), every honest node otherwise."""

        dist: list[float]

        def evaluate(self):
            evaluates = (not self.has_data) if has_server else (self.node_id in honest)
            if not evaluates:
                return {}
            m = self.spec.trainer.evaluate(self.state.params, *pooled)
            p = self.state.params
            finite = bool(all(np.all(np.isfinite(np.asarray(x))) for x in jax.tree.leaves(p)))
            return {"pooled_accuracy": m["accuracy"], "pooled_loss": m["loss"], "finite": finite}

        def merge(self, r, messages):
            if job.record_distance and r in eval_rounds and self.node_id in honest:
                own = self.state.params
                self.dist += [np.sqrt(sqdist(m.payload, own)) for m in messages if m.sender in honest]
            return super().merge(r, messages)

    rts = []
    for i in range(topo.n_nodes):
        rt = Tracked(spec, i, dataset)
        rt.dist = []
        rts.append(rt)
    net = MemoryNetwork(topo.n_nodes, cfg.delivery.max_delay, cfg.delivery.drop_prob, delivery_key(cfg.seed))
    t0, c0 = time.time(), time.process_time()
    res = simulate(rts, R, net, cfg.eval_every)
    wall, cpu = time.time() - t0, time.process_time() - c0

    # bytes: msgpack wire size of one message (parley.transport.wire.encode; a delta and a params
    # message have the same size) x messages sent, counted from the simulator's network log
    msg_bytes = len(encode(Message(spec.init_params, 0, 0, 1.0, "params")))
    sent = Counter(e.round for e in net.log)
    delivered = Counter(e.round for e in net.log if e.deliver_round is not None)
    evaluators = [0] if has_server else honest
    rows, cum_sent = [], 0
    for r in range(R):
        cum_sent += sent[r]
        if r not in eval_rounds:
            continue
        acc = np.array([res.history[r][i]["pooled_accuracy"] for i in evaluators])
        loss = np.array([res.history[r][i]["pooled_loss"] for i in evaluators])
        rows.append({
            "round": r + 1, "steps_per_client": (r + 1) * cfg.local_steps,
            "acc_mean": float(acc.mean()), "acc_min": float(acc.min()), "acc_max": float(acc.max()),
            "loss_mean": float(np.mean(loss)),
            "finite": all(res.history[r][i]["finite"] for i in evaluators),
            "messages_sent_cum": cum_sent, "bytes_sent_cum": cum_sent * msg_bytes,
            "messages_delivered_round": delivered[r],
        })
    if job.record_distance:
        # per eval round: median over honest (receiver, sender) pairs of ||x_j - x_i|| before mixing
        by_eval = []
        for rt in rts:
            if rt.node_id in honest:
                n_per = len(rt.dist) // len(eval_rounds)
                by_eval.append(np.reshape(rt.dist, (len(eval_rounds), n_per)))
        stacked = np.concatenate(by_eval, axis=1)
        for row, d in zip(rows, stacked):
            row["neighbour_distance"] = float(np.median(d))
    n_params = sum(int(np.size(x)) for x in jax.tree.leaves(spec.init_params))
    result = {
        "arm": job.arm, "seed": job.seed, "panels": list(job.panels), "meta": job.meta,
        "central": job.central, "rows": rows,
        "message_bytes": msg_bytes, "n_params": n_params,
        "n_data_nodes": len(data_nodes), "honest_nodes": honest,
        "n_train": [rts[i].n_samples for i in data_nodes], "n_pooled_test": int(len(pooled[1])),
        "train_loss": [float(np.mean([res.history[r][i]["train_loss"] for i in data_nodes])) for r in range(R)],
        "wall_s": round(wall, 1), "cpu_s": round(cpu, 1), "config": cfg.to_dict(), "provenance": run_provenance(),
    }
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=1))
    tmp.rename(path)
    last = rows[-1]
    return (f"{path.name}: acc {last['acc_mean']:.3f} [min {last['acc_min']:.3f}] "
            f"({result['wall_s']} s)")


# --------------------------------------------------------------------------- driver


def _worker_init(counter, pin: bool) -> None:
    """Pin each worker to its own core (Linux): XLA's CPU backend starts thread pools sized to
    the machine whatever the flags say, so unpinned workers oversubscribe the cores."""
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    if pin and hasattr(os, "sched_setaffinity"):
        cores = sorted(os.sched_getaffinity(0))
        with counter.get_lock():
            i = counter.value
            counter.value += 1
        os.sched_setaffinity(0, {cores[i % len(cores)]})


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scale", default="small", choices=list(SCALES))
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--only", nargs="*", default=None, help="run only arms whose name starts with one of these")
    p.add_argument("--list", action="store_true", help="print the static job list and exit")
    p.add_argument("--tag", default=None, help="results subdirectory (default: the scale name)")
    p.add_argument("--seeds", type=int, nargs="+", default=None, help="override the scale's seeds (pilots)")
    p.add_argument("--rounds", type=int, default=None, help="override the scale's rounds (pilots)")
    p.add_argument("--lr", type=float, default=None, help="override the inner learning rate (pilots)")
    args = p.parse_args(argv)

    # one thread per process: the pool parallelises over runs, so processes must not share cores
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
    sc = SCALES[args.scale]
    overrides = {k: v for k, v in [("seeds", tuple(args.seeds or ())), ("rounds", args.rounds), ("lr", args.lr)] if v}
    if overrides and args.tag is None:
        p.error("--seeds/--rounds/--lr change the experiment: give a --tag for the results")
    sc = dataclasses.replace(sc, **overrides)
    out = HERE / "results" / (args.tag or args.scale)
    out.mkdir(parents=True, exist_ok=True)
    keep = (lambda j: True) if not args.only else (lambda j: any(j.arm.startswith(o) for o in args.only))

    if args.list:
        for j in static_jobs(sc):
            print(j.arm, j.seed, json.dumps(j.cfg, sort_keys=True))
        return

    skipped: dict[str, str] = {}

    def todo(jobs):
        ok = []
        for j in jobs:
            if not keep(j) or result_path(out, j.arm, j.seed).exists():
                continue
            family = re.sub(r"_f\d+$", "", j.arm)
            if family in skipped:
                continue
            why = unavailable(j.cfg)
            if why is not None:
                skipped[family] = why
                print(f"SKIP {family}: this parley cannot run it ({why}). Existing results are kept; "
                      f"rerun the same command once the library supports it.", flush=True)
                continue
            ok.append(j)
        return ok

    t0 = time.time()
    submitted: set[tuple[str, int]] = set()
    n_done = 0
    ctx = mp.get_context("spawn")
    pin = args.workers <= len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else False
    counter = ctx.Value("i", 0)
    with cf.ProcessPoolExecutor(args.workers, mp_context=ctx, initializer=_worker_init,
                                initargs=(counter, pin)) as ex:
        running: dict[cf.Future, Job] = {}

        def submit_ready() -> list[str]:
            dyn, waiting = dependent_jobs(sc, out)
            # tuning and long jobs first so that dependent jobs can start early
            ready = todo(static_jobs(sc)) + todo(dyn)
            ready.sort(key=lambda j: (j.seed != TUNE_SEED, -j.cfg["n_rounds"] * j.cfg["local_steps"]))
            for j in ready:
                if (j.arm, j.seed) not in submitted:
                    submitted.add((j.arm, j.seed))
                    running[ex.submit(run_job, j, str(out))] = j
            return waiting

        waiting = submit_ready()
        print(f"scale {args.scale}: {len(running)} runs submitted to {args.workers} workers -> {out}", flush=True)
        while running:
            done, _ = cf.wait(running, return_when=cf.FIRST_COMPLETED)
            for fut in done:
                j = running.pop(fut)
                n_done += 1
                try:
                    msg = fut.result()
                except Exception as e:  # keep the other runs going; report at the end
                    msg = f"FAILED {j.arm} seed {j.seed}: {type(e).__name__}: {e}"
                print(f"[{n_done} done, {len(running)} running, {time.time() - t0:.0f} s] {msg}", flush=True)
            waiting = submit_ready()
    for w in waiting:
        print(f"still waiting: {w}", flush=True)
    for fam, why in skipped.items():
        print(f"SKIPPED {fam}: {why}", flush=True)
    print(f"total wall {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    sys.path.insert(0, str(HERE.parents[1]))
    main()
