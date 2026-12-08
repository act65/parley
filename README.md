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
docker compose up --build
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

## Outer optimisers and stale messages (R5)

For infrequent communication (many `local_steps` per round) the server can treat the averaged
client update as a pseudo-gradient for an optimiser of its own (`parley/outer.py`):

```bash
# DiLoCo: inner AdamW, outer Nesterov momentum
uv run python -m parley.simulate local_steps=50 trainer.name=adamw trainer.learning_rate=1e-3 \
    algorithm.outer_optimizer.learning_rate=0.7 algorithm.outer_optimizer.momentum=0.9 \
    algorithm.outer_optimizer.nesterov=true
# FedAdam / FedYogi (Reddi et al. 2021): algorithm.outer_optimizer.name=fedadam learning_rate=0.01
# asynchronous delivery with stale updates down-weighted by (1 + s)^-0.5:
uv run python -m parley.simulate delivery.max_delay=3 algorithm.staleness.name=polynomial
```

The default (outer SGD, lr 1, constant staleness weight) is plain FedAvg. Clients keep their
inner optimiser state across rounds (`algorithm.inner_state=keep`, as in DiLoCo; `reset` re-inits
it each round). Results on FEMNIST: `experiments/outer/`.
## Byzantine robustness (aggregators and attacks)

Robust server-side aggregation for star FedAvg, and attacks to test it against, all set from config:

```bash
# 10 clients, clients 1-3 send sign-flipped updates; the server takes the coordinate-wise median
uv run python -m parley.simulate topology.n_nodes=11 algorithm.aggregator=median \
    attack.name=sign_flip 'attack.byzantine=[1,2,3]'
```

Aggregators (`algorithm.aggregator`, options in `algorithm.aggregator_kwargs`): `weighted_mean`
(default, plain FedAvg), `mean`, `median`, `trimmed_mean` (`trim`), `krum` (`f`, `m` for Multi-Krum),
`geometric_median` (Weiszfeld with the Vardi-Zhang step), `centered_clipping` (`tau`, `n_iter`; keeps the previous
aggregate as its centre). Attacks (`attack.name`, `attack.kwargs`): `sign_flip`, `scaling`,
`gaussian`, `alie`, `ipm`; any of them can also lie about the sample count with
`attack.kwargs.report_n_samples=1e6`, which hijacks `weighted_mean`. Robust aggregators ignore
the reported counts. `alie` and `ipm` see the honest updates of the round, so they run in the
simulator only. `krum` and `trimmed_mean` fall back to the median (with a logged warning) when
too few updates arrive, e.g. under `delivery.drop_prob`. Details and breakdown points:
`parley/aggregators.py`, `parley/attacks.py`; experiment and figure: `experiments/robust/`.

Without a server, `algorithm.gossip_rule=clipped` makes gossip Byzantine-robust (ClippedGossip,
He, Karimireddy & Jaggi 2022): each node clips every neighbour's difference `x_j - x_i` to norm
`tau` before mixing, so one round moves it by at most `tau` whatever its neighbours send. Set
`algorithm.aggregator_kwargs.tau=1.0`, or `algorithm.aggregator_kwargs.tau_rule=adaptive` (with `delta`, a
bound on the Byzantine mixing weight) for the paper's adaptive radius. For gossip, add
`attack.kwargs.relative_to_anchor=true` to attack a node's local update instead of its params.
Experiment: `experiments/robust_gossip/`.

```bash
uv run python -m parley.simulate algorithm.name=gossip algorithm.gossip_rule=clipped \
    algorithm.aggregator_kwargs.tau=1.0 topology.name=random_regular topology.n_nodes=12 topology.degree=4 \
    attack.name=scaling attack.kwargs.factor=1e6 'attack.byzantine=[0]'
```

## Layout

See `CLAUDE.md` for the architecture, the public interfaces and the list of fixed defects of the
2025 prototype; `TESTING.md` for the test suite.
