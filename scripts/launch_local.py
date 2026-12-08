"""Run a federated job as N local processes over HTTP (localhost).

    python scripts/launch_local.py --n-nodes 4 -- topology.name=star n_rounds=20 data=synthetic

Everything after ``--`` is passed to every node as Hydra overrides. Each node writes
``<results_dir>/node-<id>.json`` and a log ``node-<id>.log``. Exits non-zero if any node failed.
"""
from __future__ import annotations

import argparse
import sys

from parley.launch import launch_local


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if "--" in argv:
        k = argv.index("--")
        argv, overrides = argv[:k], argv[k + 1 :]
    else:
        overrides = []
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-nodes", type=int, default=4)
    p.add_argument("--base-port", type=int, default=None, help="default: any free ports")
    p.add_argument("--results-dir", default="results/local")
    p.add_argument("--timeout", type=float, default=1800.0)
    args = p.parse_args(argv)
    codes = launch_local(args.n_nodes, overrides, args.results_dir, args.base_port, timeout=args.timeout)
    for i, c in enumerate(codes):
        print(f"node {i}: exit {c}  log {args.results_dir}/node-{i}.log")
    return 0 if all(c == 0 for c in codes) else 1


if __name__ == "__main__":
    sys.exit(main())
