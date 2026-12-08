"""Outer optimisers on FEMNIST as the communication interval varies (R5).

Claim under test: with infrequent communication (many local steps K per round), an outer
optimiser designed for it (DiLoCo: outer Nesterov; FedAdam) reaches a higher pooled held-out
accuracy than plain FedAvg for the same number of rounds and the same total local steps.
Failure: FedAvg ties or beats them at K = 10 and 50 after equal tuning.

Setup (star, simulator): 3 clients built from a deterministic 60-writer FEMNIST subsample
(data seed 0), CNN depth 2 width 16, inner SGD lr 0.05, batch 32. Every run has the same total
local steps per client T (default 200), so K = 1, 10, 50 give R = T / K rounds.

Arms (inner optimiser identical; each arm tunes ONE knob, its outer learning rate, over 5 values):
    fedavg     outer SGD, no momentum          lr in {0.5, 1, 2, 4, 8}        (1 = textbook FedAvg)
    diloco     outer SGD, Nesterov momentum 0.9 lr in {0.1, 0.3, 0.7, 1.5, 3} (0.7 = DiLoCo's value)
    fedadam    Reddi et al. 2021, b1 0.9 b2 0.99 tau 1e-3   lr in {0.003, 0.01, 0.03, 0.1, 0.3}
The grid was first 3 values per arm; every arm's best sat at the top edge on the tuning seed
(2026-12-08), so two larger values were added to EVERY arm before any eval run.
Phase "tune": every (arm, K, lr) on tuning seed 100. Phase "eval": the best lr per (arm, K) by
final pooled accuracy on the tuning seed, run on seeds 0, 1, 2 (same seeds for every arm).
Phase "async" (optional): K = 10, max_delay 3, FedAvg with constant vs polynomial (a = 0.5)
staleness weighting, seeds 0, 1, 2.

    python experiments/outer/run.py [--phase tune|eval|async|all] [--total-steps 200] [--workers 3]

Writes results/<phase>_<seed>_<arm>_K<K>_lr<lr>.json (pooled accuracy per eval round, config,
run_provenance()); existing files are skipped, so the run can be resumed. FEMNIST cache from
scripts/get_femnist.py; set FEMNIST_DIR.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

KS = (1, 10, 50)
GRID = {
    "fedavg": (0.5, 1.0, 2.0, 4.0, 8.0),
    "diloco": (0.1, 0.3, 0.7, 1.5, 3.0),
    "fedadam": (0.003, 0.01, 0.03, 0.1, 0.3),
}
TUNE_SEED, EVAL_SEEDS = 100, (0, 1, 2)
N_EVALS = 10


def outer_cfg(arm: str, lr: float) -> dict:
    if arm == "fedavg":
        return {"name": "sgd", "learning_rate": lr}
    if arm == "diloco":
        return {"name": "sgd", "learning_rate": lr, "momentum": 0.9, "nesterov": True}
    if arm == "fedadam":
        return {"name": "fedadam", "learning_rate": lr}
    raise ValueError(arm)


def make_config(arm: str, K: int, lr: float, seed: int, total_steps: int, staleness: str = "constant",
                max_delay: int = 0) -> dict:
    R = total_steps // K
    return {
        "seed": seed,
        "n_rounds": R,
        "local_steps": K,
        "batch_size": 32,
        "eval_every": max(1, R // N_EVALS),
        "data": {"name": "femnist", "max_writers": 60, "seed": 0, "test_fraction": 0.2,
                 "min_samples_per_writer": 10, "n_silos": None, "data_dir": None},
        "model": {"name": "cnn", "depth": 2, "width": 16},
        "trainer": {"name": "sgd", "learning_rate": 0.05},
        "topology": {"name": "star", "n_nodes": 4},
        "algorithm": {"outer_optimizer": outer_cfg(arm, lr), "staleness": {"name": staleness, "a": 0.5}},
        "delivery": {"max_delay": max_delay},
    }


def out_path(phase: str, seed: int, arm: str, K: int, lr: float) -> Path:
    return RESULTS / f"{phase}_{seed}_{arm}_K{K}_lr{lr:g}.json"


def run_one(job: tuple) -> str:
    phase, arm, K, lr, seed, total_steps, staleness, max_delay = job
    path = out_path(phase, seed, arm, K, lr)
    if path.exists():
        return f"skip {path.name}"
    from parley.config import RunConfig
    from parley.provenance import run_provenance
    from parley.simulate import run

    d = make_config(arm, K, lr, seed, total_steps, staleness, max_delay)
    cfg = RunConfig.from_mapping(d)
    t0 = time.time()
    res = run(cfg)
    rows = [{"round": r, "local_steps": (r + 1) * K, "accuracy": row[0]["central_accuracy"],
             "loss": row[0].get("central_loss"), "max_staleness": row[0]["max_staleness"]}
            for r, row in enumerate(res.history) if "central_accuracy" in row[0]]
    out = {"phase": phase, "arm": arm, "K": K, "lr": lr, "seed": seed, "staleness": staleness,
           "max_delay": max_delay, "total_steps": total_steps, "wall_s": time.time() - t0,
           "rows": rows, "config": cfg.to_dict(), "provenance": run_provenance()}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=1))
    tmp.rename(path)
    return f"{path.name}: acc {rows[-1]['accuracy']:.3f} ({out['wall_s']:.0f} s)"


def best_lrs(total_steps: int | None = None) -> dict[tuple[str, int], float]:
    best = {}
    for arm, lrs in GRID.items():
        for K in KS:
            scores = {}
            for lr in lrs:
                p = out_path("tune", TUNE_SEED, arm, K, lr)
                if p.exists():
                    scores[lr] = json.loads(p.read_text())["rows"][-1]["accuracy"]
            if len(scores) != len(lrs):
                raise RuntimeError(f"tuning incomplete for {arm} K={K}: {scores}")
            best[(arm, K)] = max(scores, key=lambda lr: (scores[lr], -abs(lr)))
    return best


def jobs(phase: str, total_steps: int) -> list[tuple]:
    if phase == "tune":
        return [("tune", a, K, lr, TUNE_SEED, total_steps, "constant", 0) for a in GRID for K in KS for lr in GRID[a]]
    if phase == "eval":
        b = best_lrs(total_steps)
        return [("eval", a, K, b[(a, K)], s, total_steps, "constant", 0) for a in GRID for K in KS for s in EVAL_SEEDS]
    if phase == "async":
        return [(f"async-{st}", "fedavg", 10, 1.0, s, total_steps, st, 3)
                for st in ("constant", "polynomial") for s in EVAL_SEEDS]
    raise ValueError(phase)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all", choices=["tune", "eval", "async", "all"])
    ap.add_argument("--total-steps", type=int, default=200)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args(argv)
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    RESULTS.mkdir(parents=True, exist_ok=True)
    phases = ["tune", "eval", "async"] if args.phase == "all" else [args.phase]
    ctx = mp.get_context("spawn")
    for phase in phases:
        js = jobs(phase, args.total_steps)
        print(f"phase {phase}: {len(js)} runs", flush=True)
        with ctx.Pool(args.workers) as pool:
            for msg in pool.imap_unordered(run_one, js):
                print(msg, flush=True)


if __name__ == "__main__":
    sys.path.insert(0, str(HERE.parents[1]))
    main()
