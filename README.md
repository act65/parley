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

FEMNIST: `python scripts/get_femnist.py` (see `parley/data/README.md`), then `data=femnist model=cnn`.
For docker, the repo's `data/` directory is mounted read-only; set `DATA=femnist MODEL=cnn`.

## Byzantine robustness (aggregators and attacks)

Robust server-side aggregation for star FedAvg, and attacks to test it against, all set from config:

```bash
# 10 clients, clients 1-3 send sign-flipped updates; the server takes the coordinate-wise median
uv run python -m parley.simulate topology.n_nodes=11 algorithm.aggregator=median \
    attack.name=sign_flip 'attack.byzantine=[1,2,3]'
```

Aggregators (`algorithm.aggregator`, options in `algorithm.aggregator_kwargs`): `weighted_mean`
(default, plain FedAvg), `mean`, `median`, `trimmed_mean` (`trim`), `krum` (`f`, `m` for Multi-Krum),
`geometric_median` (smoothed Weiszfeld), `centered_clipping` (`tau`, `n_iter`; keeps the previous
aggregate as its centre). Attacks (`attack.name`, `attack.kwargs`): `sign_flip`, `scaling`,
`gaussian`, `alie`, `ipm`; any of them can also lie about the sample count with
`attack.kwargs.report_n_samples=1e6`, which hijacks `weighted_mean`. Robust aggregators ignore
the reported counts. `alie` and `ipm` see the honest updates of the round, so they run in the
simulator only. Details and breakdown points: `parley/aggregators.py`, `parley/attacks.py`;
experiment and figure: `experiments/robust/`.

## Layout

See `CLAUDE.md` for the architecture, the public interfaces and the list of fixed defects of the
2025 prototype; `TESTING.md` for the test suite.
