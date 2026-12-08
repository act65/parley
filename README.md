# parley

Federated and decentralised learning in JAX, where nodes talk over plain HTTP. The same algorithm
code runs in-process (a deterministic simulator for experiments and tests) and as one process per
node (locally, in docker compose, or on GCP).

Status: under active refactoring (December 2026). This is the developer section; a full README
comes later.

## Install and test

```bash
uv sync --extra dev                       # Python 3.11+, locked deps (uv.lock)
uv run pytest -q -m "not expensive"       # ~2 min on a loaded 8-core VM; see TESTING.md
```

## Run

```bash
# in-process simulator (star FedAvg, 1 server + 3 clients, synthetic data) -> results/simulation.json
uv run python -m parley.simulate n_rounds=20

# the same job as 4 local processes over HTTP -> results/local/node-<id>.json
uv run python scripts/launch_local.py --n-nodes 4 --results-dir results/local -- n_rounds=20

# the same job as 4 docker containers -> results/docker/node-<id>.json   (or: make demo-docker)
mkdir -p results/docker data && docker compose -f deploy/docker/compose.yaml up --build
```

One node by hand (this is the interface the docker and GCP deployments use):

```bash
python -m parley.node node.id=1 'node.addresses=[10.0.0.10:5000,10.0.0.11:5000,10.0.0.12:5000]' \
    topology.name=star n_rounds=20 results_dir=results/ data=synthetic
```

`node.addresses` lists all nodes in id order; in a star, node 0 is the data-less server. Every
node writes `node-<id>.json` (per-round metrics, config, `run_provenance()`) and exits 0.
Options live in `configs/config.yaml` (typed and documented in `parley/config.py`); any key can be
overridden on the command line, e.g. `privacy.enabled=true`, `local_steps=10`, `data=femnist model=cnn`.

### Gossip (no server)

`algorithm.name=gossip` runs decentralised SGD (D-PSGD): every node holds data, trains locally,
sends its parameters to its graph neighbours and averages what it receives with
Metropolis-Hastings weights. Topologies: `ring`, `complete`, `random_regular` (`topology.degree`);
`star` is refused (it has a data-less server; use FedAvg there). Details and design decisions
(missing messages, optimiser state, why no deltas) are in `parley/gossip.py`.

```bash
uv run python -m parley.simulate algorithm.name=gossip topology.name=ring topology.n_nodes=8 n_rounds=20
uv run python -m parley.simulate algorithm.name=gossip topology.name=random_regular topology.degree=3 \
    topology.n_nodes=8 delivery.drop_prob=0.2 delivery.max_delay=2        # simulated asynchrony
uv run python scripts/launch_local.py --n-nodes 4 --results-dir results/gossip -- \
    algorithm.name=gossip topology.name=ring n_rounds=20                   # 4 HTTP processes
```

The comparison with star FedAvg on FEMNIST (accuracy, consensus distance, bytes per round) is in
`experiments/gossip/`.

FEMNIST: `python scripts/get_femnist.py` (see `parley/data/README.md`), then `data=femnist model=cnn`.
For docker, the repo's `data/` directory is mounted read-only; set `DATA=femnist MODEL=cnn`.

## Layout

See `CLAUDE.md` for the architecture, the public interfaces and the list of fixed defects of the
2025 prototype; `TESTING.md` for the test suite.
