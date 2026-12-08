"""Robust aggregation under Byzantine attacks on FEMNIST (R4).

Claim under test: with up to f = 3 of 10 clients Byzantine, robust aggregators keep the pooled
held-out accuracy of star FedAvg near its no-attack value, where plain (weighted) FedAvg does
not - and which rule fails under which attack (e.g. ALIE / IPM against Krum and the median).

Grid: every aggregator x every attack x n_byzantine in {1, 2, 3}, plus a no-attack run per
aggregator (n_byzantine = 0), each for the same seeds. Byzantine nodes are clients 1..n_byzantine.
One JSON per cell in results/<tag>/ (skipped if present, so a run can resume), each with the
config, the per-eval-round pooled accuracy and a run_provenance() stamp.

    uv run python experiments/robust/run.py                 # default budget (see README)
    uv run python experiments/robust/run.py --pilot         # honest delta norms (sets tau) + timing
    uv run python experiments/robust/plot.py                # figure + summary from results/<tag>/

Needs the FEMNIST cache ($FEMNIST_DIR, scripts/get_femnist.py). Writes only inside this directory.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import dataclasses
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

N_CLIENTS = 10
F_MAX = 3

AGGREGATORS = {
    # name: (registry name, kwargs). Krum / trimmed mean are configured for the largest f tested.
    "mean": ("weighted_mean", {}),  # plain FedAvg (weights = reported n_samples)
    "median": ("median", {}),
    "trimmed_mean": ("trimmed_mean", {"trim": F_MAX}),
    "krum": ("krum", {"f": F_MAX}),
    "multi_krum": ("krum", {"f": F_MAX, "m": N_CLIENTS - 2 * F_MAX}),
    "geometric_median": ("geometric_median", {}),
    "centered_clipping": ("centered_clipping", {"tau": 0.3, "n_iter": 3}),  # tau ~ honest |delta| (--pilot)
}

ATTACKS = {
    "sign_flip": ("sign_flip", {"scale": 1.0}),
    "scaling": ("scaling", {"factor": float(N_CLIENTS)}),  # boost by n ("model replacement" scale)
    "gaussian": ("gaussian", {"std": 0.1}),
    "alie": ("alie", {}),  # Baruch et al. z_max from (n, f): 0, 0.25, 0.52 for f = 1, 2, 3
    "ipm": ("ipm", {"eps": 0.1}),
    "sign_flip_lie": ("sign_flip", {"scale": 1.0, "report_n_samples": 1e6}),
}


def base_config(seed: int, rounds: int) -> dict:
    return {
        "seed": seed,
        "n_rounds": rounds,
        "local_steps": 10,
        "batch_size": 32,
        "eval_every": 5,
        "data": {"name": "femnist", "max_writers": 200, "seed": seed, "test_fraction": 0.2,
                 "min_samples_per_writer": 10},
        "model": {"name": "mlp", "depth": 2, "width": 128},
        "trainer": {"name": "sgd", "learning_rate": 0.05},
        "topology": {"name": "star", "n_nodes": N_CLIENTS + 1},
    }


def cells(seeds, n_byz, aggregators, attacks):
    for seed in seeds:
        for agg in aggregators:
            yield seed, agg, "none", 0
            for atk in attacks:
                for f in n_byz:
                    yield seed, agg, atk, f


_DATASETS: dict = {}
_SPECS: dict = {}


def run_cell(seed: int, agg: str, atk: str, f: int, rounds: int, out_dir: str) -> str:
    import numpy as np
    import jax

    from parley.config import RunConfig
    from parley.data import make_dataset
    from parley.provenance import run_provenance
    from parley.attacks import make_attack
    from parley.runtime import build_algorithm, build_spec
    from parley.simulate import build_runtimes, simulate
    from parley.transport.memory import MemoryNetwork

    path = Path(out_dir) / f"{agg}__{atk}__f{f}__s{seed}.json"
    if path.exists():
        return f"skip {path.name}"
    d = base_config(seed, rounds)
    a_name, a_kw = AGGREGATORS[agg]
    d["algorithm"] = {"aggregator": a_name, "aggregator_kwargs": a_kw}
    if atk != "none":
        t_name, t_kw = ATTACKS[atk]
        d["attack"] = {"name": t_name, "byzantine": list(range(1, f + 1)), "kwargs": t_kw}
    cfg = RunConfig.from_mapping(d)
    if seed not in _DATASETS:
        _DATASETS[seed] = make_dataset(dict(cfg.data), N_CLIENTS)
        _SPECS[seed] = build_spec(RunConfig.from_mapping(base_config(seed, rounds)))
    t0 = time.time()
    # Same as parley.simulate.run(cfg, dataset), but reusing this seed's model, trainer (so its jit
    # cache) and initial params; only the config, aggregator and attack differ between cells.
    spec = dataclasses.replace(_SPECS[seed], cfg=cfg, algorithm=build_algorithm(cfg),
                               attack=make_attack(cfg.attack.name, **cfg.attack.kwargs))
    res = simulate(build_runtimes(spec, _DATASETS[seed]), cfg.n_rounds, MemoryNetwork(spec.topology.n_nodes),
                   cfg.eval_every)
    server = res.states[0].params
    finite = bool(all(np.all(np.isfinite(np.asarray(x))) for x in jax.tree.leaves(server)))
    curve = [{"round": row[0]["round"], "accuracy": row[0]["central_accuracy"], "loss": row[0]["central_loss"]}
             for row in res.history if "central_accuracy" in row[0]]
    out = {
        "aggregator": agg, "attack": atk, "n_byzantine": f, "seed": seed,
        "final_accuracy": curve[-1]["accuracy"], "finite_params": finite, "curve": curve,
        "wall_s": round(time.time() - t0, 2), "config": cfg.to_dict(), "provenance": run_provenance(),
    }
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=1))
    tmp.rename(path)
    return f"{path.name}: acc {out['final_accuracy']:.3f} ({out['wall_s']} s)"


def pilot(rounds: int) -> None:
    """Honest client-delta norms per round (to choose the clipping radius tau) and a timing."""
    import numpy as np
    import jax

    from parley.config import RunConfig
    from parley.simulate import build_runtimes, simulate
    from parley.runtime import build_spec
    from parley.transport.memory import MemoryNetwork

    cfg = RunConfig.from_mapping(base_config(0, rounds))
    spec = build_spec(cfg)
    net = MemoryNetwork(spec.topology.n_nodes)
    norms, post = {}, net.post

    def spy(s, r, m):
        if m.kind == "delta":
            norms.setdefault(m.round, {})[s] = float(np.sqrt(sum(np.sum(np.asarray(x) ** 2) for x in jax.tree.leaves(m.payload))))
        post(s, r, m)

    net.post = spy
    t0 = time.time()
    res = simulate(build_runtimes(spec), cfg.n_rounds, net, cfg.eval_every)
    print(f"{rounds} rounds in {time.time() - t0:.1f} s; final pooled accuracy {res.history[-1][0]['central_accuracy']:.3f}")
    for r in sorted(norms):
        v = np.array(list(norms[r].values()))
        print(f"round {r}: client |delta| median {np.median(v):.3f} min {v.min():.3f} max {v.max():.3f}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--n-byzantine", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--aggregators", nargs="+", default=list(AGGREGATORS), choices=list(AGGREGATORS))
    p.add_argument("--attacks", nargs="+", default=list(ATTACKS), choices=list(ATTACKS))
    p.add_argument("--rounds", type=int, default=20)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--tag", default="femnist")
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    if not os.environ.get("FEMNIST_DIR"):
        print("warning: FEMNIST_DIR not set; using ./data/femnist", file=sys.stderr)
    if args.pilot:
        pilot(args.rounds)
        return
    out = HERE / "results" / args.tag
    out.mkdir(parents=True, exist_ok=True)
    todo = list(cells(args.seeds, args.n_byzantine, args.aggregators, args.attacks))
    print(f"{len(todo)} cells -> {out}", flush=True)
    t0 = time.time()
    # seed-major order and one process per worker: each worker loads each seed's data once
    with cf.ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as ex:
        futs = [ex.submit(run_cell, *c, args.rounds, str(out)) for c in todo]
        for i, fut in enumerate(cf.as_completed(futs)):
            print(f"[{i + 1}/{len(todo)} {time.time() - t0:.0f} s] {fut.result()}", flush=True)


if __name__ == "__main__":
    main()
