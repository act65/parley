"""Byzantine-robust gossip on FEMNIST: plain gossip vs ClippedGossip vs star FedAvg + median.

Claim under test: on a sparse graph with no server, f in {0, 1, 2} Byzantine nodes wreck plain
gossip (D-PSGD) but not ClippedGossip, whose honest nodes stay near their no-attack accuracy,
comparable to a star with a robust (median) server; with no attack, clipping costs little.

Arms (same seeds, same writers, same silos, same model init and hyper-parameters):
    gossip        D-PSGD on a random 4-regular graph of 12 nodes (``gossip_rule=mix``)
    clipped       ClippedGossip, fixed tau (``gossip_rule=clipped``, ``aggregator_kwargs.tau``)
    clipped_ad    ClippedGossip, the paper's adaptive tau (``tau_rule=adaptive``, ``delta`` = the
                  largest Byzantine weight of any honest node, delta_max, from the graph)
    star_median   star FedAvg, 12 clients + 1 data-less server, coordinate-wise median of deltas
Byzantine nodes: gossip nodes BYZ[:f] (fixed graph, topology seed 0); star clients BYZ[:f] + 1.
Attacks act on the node's local update in both protocols (gossip: ``relative_to_anchor``, so the
Byzantine node sends anchor + attack(x - anchor); star: the delta):
    sign_flip     scale 10    sends anchor - 10 (x - anchor)  /  -10 delta
    gaussian      std 1       sends anchor + N(0, I)          /  N(0, I)   (|noise| ~ 350 >> |update|)
Metric: pooled held-out accuracy (all writers' test splits) after the last round; gossip: mean and
min over the HONEST nodes' models; star: the server's model.

    FEMNIST_DIR=... uv run python experiments/robust_gossip/run.py --pilot    # neighbour distances -> tau
    FEMNIST_DIR=... uv run python experiments/robust_gossip/run.py            # grid; resumes
    uv run python experiments/robust_gossip/run.py --summarize                # SUMMARY.md from results/

One JSON per cell in ``results/<tag>/`` (config, accuracies, wall time, ``run_provenance()``).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
N = 12
DEGREE = 4
BYZ = [0, 5]  # gossip ids; f takes the first f
TAU = 0.3  # --pilot (seed 0): honest neighbour distances 0.23-0.45, median ~0.31 in every round
ARMS = ("gossip", "clipped", "clipped_ad", "star_median")
ATTACKS = {"sign_flip": ("sign_flip", {"scale": 10.0}), "gaussian": ("gaussian", {"std": 1.0})}


def delta_max(f: int) -> float:
    """Largest total MH weight an honest node puts on the f Byzantine nodes."""
    from parley.topology import make_topology

    topo = make_topology("random_regular", N, degree=DEGREE, seed=0)
    w = topo.mixing_weights()
    byz = BYZ[:f]
    return float(max(sum(w[i, j] for j in byz) for i in range(N) if i not in byz)) if f else 0.0


def config(arm: str, atk: str, f: int, seed: int, rounds: int) -> dict:
    star = arm == "star_median"
    d = {
        "seed": seed, "n_rounds": rounds, "local_steps": 10, "batch_size": 32, "eval_every": rounds,
        "data": {"name": "femnist", "max_writers": 200, "seed": seed, "test_fraction": 0.2,
                 "min_samples_per_writer": 10},
        "model": {"name": "mlp", "depth": 2, "width": 128},
        "trainer": {"name": "sgd", "learning_rate": 0.05},
        "topology": ({"name": "star", "n_nodes": N + 1} if star else
                     {"name": "random_regular", "n_nodes": N, "degree": DEGREE, "seed": 0}),
    }
    if star:
        d["algorithm"] = {"name": "fedavg", "aggregator": "median"}
    elif arm == "gossip":
        d["algorithm"] = {"name": "gossip", "gossip_rule": "mix"}
    elif arm == "clipped":
        d["algorithm"] = {"name": "gossip", "gossip_rule": "clipped", "aggregator_kwargs": {"tau": TAU}}
    else:
        d["algorithm"] = {"name": "gossip", "gossip_rule": "clipped",
                          "aggregator_kwargs": {"tau_rule": "adaptive", "delta": delta_max(f)}}
    if atk != "none" and f:
        name, kw = ATTACKS[atk]
        kw = dict(kw) if star else {**kw, "relative_to_anchor": True}
        d["attack"] = {"name": name, "byzantine": [b + 1 for b in BYZ[:f]] if star else BYZ[:f], "kwargs": kw}
    return d


def cells(seeds, fs, arms, attacks):
    for seed in seeds:
        for arm in arms:
            yield seed, arm, "none", 0
            for atk in attacks:
                for f in fs:
                    if f:
                        yield seed, arm, atk, f


_DATA: dict = {}


def _dataset(seed: int, n_silos: int):
    from parley.data.femnist import FemnistDataset

    if (seed, n_silos) not in _DATA:
        _DATA[(seed, n_silos)] = FemnistDataset(n_silos=n_silos, max_writers=200, seed=seed, test_fraction=0.2,
                                                min_samples_per_writer=10)
    return _DATA[(seed, n_silos)]


def run_cell(seed: int, arm: str, atk: str, f: int, rounds: int, out_dir: str) -> str:
    import jax
    import numpy as np

    from parley.config import RunConfig
    from parley.provenance import run_provenance
    from parley.simulate import run

    path = Path(out_dir) / f"{arm}__{atk}__f{f}__s{seed}.json"
    if path.exists():
        return f"skip {path.name}"
    cfg = RunConfig.from_mapping(config(arm, atk, f, seed, rounds))
    ds = _dataset(seed, N)
    t0 = time.time()
    res = run(cfg, ds)
    x, y = ds.central_test()
    trainer = res.runtimes[0].spec.trainer
    if arm == "star_median":
        evaluated = [0]
    else:
        evaluated = [i for i in range(N) if i not in cfg.attack.byzantine]
    acc = []
    for i in evaluated:
        p = res.states[i].params
        if all(np.all(np.isfinite(np.asarray(v))) for v in jax.tree.leaves(p)):
            acc.append(trainer.evaluate(p, x, y)["accuracy"])
        else:
            acc.append(0.0)  # diverged (nan/inf): scored as no better than nothing
    out = {
        "arm": arm, "attack": atk, "n_byzantine": f, "seed": seed, "acc_mean": float(np.mean(acc)),
        "acc_min": float(np.min(acc)), "acc_nodes": acc, "evaluated_nodes": evaluated,
        "wall_s": round(time.time() - t0, 1), "config": cfg.to_dict(), "provenance": run_provenance(),
    }
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=1))
    tmp.rename(path)
    return f"{path.name}: acc {out['acc_mean']:.3f} (min {out['acc_min']:.3f}) {out['wall_s']} s"


def pilot(rounds: int) -> None:
    """Distances |x_j - x_i| between honest neighbours' params at merge time, per round, in plain
    gossip without attack (to choose the fixed tau), and a timing."""
    import numpy as np

    from parley.config import RunConfig
    from parley.gossip import global_norm
    from parley.runtime import build_spec
    from parley.simulate import build_runtimes, delivery_key, simulate
    from parley.transport.memory import MemoryNetwork
    import jax

    cfg = RunConfig.from_mapping(config("gossip", "none", 0, 0, rounds))
    spec = build_spec(cfg)
    rts = build_runtimes(spec, _dataset(0, N))
    dists: dict[int, list[float]] = {}
    for rt in rts:
        merge = rt.merge

        def spy(r, msgs, rt=rt, merge=merge):
            for m in msgs:
                dists.setdefault(r, []).append(global_norm(jax.tree.map(lambda a, b: np.asarray(a) - np.asarray(b),
                                                                       m.payload, rt.state.params)))
            return merge(r, msgs)

        rt.merge = spy
    t0 = time.time()
    simulate(rts, cfg.n_rounds, MemoryNetwork(N, 0, 0.0, delivery_key(0)), cfg.eval_every)
    print(f"{rounds} rounds in {time.time() - t0:.1f} s")
    for r in sorted(dists):
        v = np.array(dists[r])
        print(f"round {r}: neighbour distance median {np.median(v):.3f} min {v.min():.3f} max {v.max():.3f}")
    print("delta_max(f):", {f: round(delta_max(f), 3) for f in (0, 1, 2)})


def summarize(tag: str) -> None:
    import numpy as np

    rows = [json.loads(p.read_text()) for p in sorted((HERE / "results" / tag).glob("*.json"))]
    groups: dict = {}
    for r in rows:
        groups.setdefault((r["attack"], r["n_byzantine"], r["arm"]), []).append(r)
    seeds = sorted({r["seed"] for r in rows})
    commits = sorted({r["provenance"].get("git_commit") or r["provenance"].get("commit", "?") for r in rows})
    lines = [f"# Robust gossip on FEMNIST: final pooled accuracy (tag {tag})", "",
             f"{len(rows)} runs; seeds {seeds}; commit(s) {commits}. Cell: mean over seeds of the honest-node "
             "mean accuracy [min, max over seeds]; in brackets after it, the worst honest node (mean over seeds). "
             "Star: the server's model.", "",
             "| attack | f | " + " | ".join(ARMS) + " |", "|---|---|" + "---|" * len(ARMS)]
    summary = []
    for atk, f in sorted({(a, f) for a, f, _ in groups}, key=lambda t: (t[0] != "none", t[0], t[1])):
        cells_ = []
        for arm in ARMS:
            g = groups.get((atk, f, arm), [])
            if not g:
                cells_.append("-")
                continue
            m = np.array([r["acc_mean"] for r in g])
            worst = np.mean([r["acc_min"] for r in g])
            cells_.append(f"{m.mean():.3f} [{m.min():.3f}, {m.max():.3f}] ({worst:.3f})")
            summary.append({"attack": atk, "f": f, "arm": arm, "acc_mean": float(m.mean()), "acc_min_seed": float(m.min()),
                            "acc_max_seed": float(m.max()), "worst_node": float(worst), "n_seeds": len(g)})
        lines.append(f"| {atk} | {f} | " + " | ".join(cells_) + " |")
    (HERE / "results" / tag / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    (HERE / "results" / tag / "summary.json").write_text(json.dumps(summary, indent=1))
    print("\n".join(lines))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--n-byzantine", type=int, nargs="+", default=[1, 2])
    p.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    p.add_argument("--attacks", nargs="+", default=list(ATTACKS), choices=list(ATTACKS))
    p.add_argument("--rounds", type=int, default=20)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--tag", default="femnist")
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--summarize", action="store_true")
    args = p.parse_args()
    if args.summarize:
        summarize(args.tag)
        return
    if not os.environ.get("FEMNIST_DIR"):
        print("warning: FEMNIST_DIR not set; using ./data/femnist", file=sys.stderr)
    if args.pilot:
        pilot(args.rounds)
        return
    out = HERE / "results" / args.tag
    out.mkdir(parents=True, exist_ok=True)
    todo = list(cells(args.seeds, args.n_byzantine, args.arms, args.attacks))
    print(f"{len(todo)} cells -> {out}", flush=True)
    t0 = time.time()
    with cf.ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as ex:
        futs = [ex.submit(run_cell, *c, args.rounds, str(out)) for c in todo]
        for i, fut in enumerate(cf.as_completed(futs)):
            print(f"[{i + 1}/{len(todo)} {time.time() - t0:.0f} s] {fut.result()}", flush=True)
    summarize(args.tag)


if __name__ == "__main__":
    main()
