# parley

Federated and decentralised learning in JAX, where nodes talk over plain HTTP.

The same algorithm code runs in two places:
- **in-process**, in a deterministic simulator, for experiments and tests;
- **as one process per node**, which exchange msgpack messages over HTTP. These can run on your machine, in docker compose, or on GCP via Terraform.

On top of plain federated averaging (FedAvg), parley has three extensions:
- **Gossip**: decentralised SGD with no server, on any symmetric graph.
- **Byzantine robustness**: robust aggregators, ClippedGossip, and the attacks to test them against.
- **Outer optimisers**: DiLoCo-style Nesterov momentum and FedAdam/FedYogi, for training with infrequent communication.

![headline figure](experiments/demo/results/full/headline.png)

*FEMNIST, 200 writers split across 10 nodes, small CNN (25k parameters), in-process simulator.
Lines are the median over 3 seeds; bands show the min–max. All numbers are in
[`SUMMARY.md`](experiments/demo/results/full/SUMMARY.md), and the setup is in
[`experiments/demo/`](experiments/demo/README.md).*

1. **Why federate.**
   - FedAvg reaches 0.778, against 0.653 for a node training alone (0.625 for the worst node) and 0.782 with all the data pooled.
   - FedAvg beats training alone on every seed, by 0.11–0.12.
2. **No server.**
   - Gossip on a complete graph (0.781) or a random 4-regular graph (0.776) ties with FedAvg.
   - On a ring it is about 0.01 behind, but it sends the same bytes per round as the star.
3. **Robustness.** Three of the ten nodes send their update sign-flipped and scaled by 10.
   - Plain FedAvg and plain gossip both collapse to about 0.05 accuracy.
   - A trimmed-mean server holds 0.70 and ClippedGossip holds 0.71.
   - With no attack, ClippedGossip costs nothing.
4. **Infrequent communication.** With a fixed budget of 3000 local steps and the outer learning rate tuned per arm:
   - DiLoCo and FedAdam beat FedAvg by 0.01–0.02 at 1, 10 and 50 local steps per round.
   - The gap is small: 1–2 of 3 seeds better per comparison, the rest ties within 0.01.

These are small-scale results: a model narrower than the usual LEAF CNN and 3 seeds. The FedAvg and ring-gossip curves were still rising slightly at round 300.

## Quickstart

With docker only, four containers run 20 rounds of FedAvg over HTTP on synthetic data:

```bash
git clone https://github.com/act65/parley.git && cd parley
docker compose up --build             # 1 server + 3 clients; results in results/docker/node-<id>.json
```

Each container is limited to 1 CPU and 1 GB. With Python 3.11+ and [uv](https://docs.astral.sh/uv/):

```bash
uv sync --extra dev
uv run pytest -q -m "not expensive"           # the test suite, a few minutes; see TESTING.md
uv run python -m parley.simulate n_rounds=20  # the same job in-process -> results/simulation.json
uv run python scripts/launch_local.py --n-nodes 4 --results-dir results/local -- n_rounds=20  # 4 local HTTP processes
```

## What's in it

| | |
|---|---|
| Algorithms | FedAvg (star); gossip / D-PSGD with Metropolis–Hastings weights; ClippedGossip |
| Aggregators | weighted mean, mean, median, trimmed mean, Krum / Multi-Krum, geometric median (RFA), centred clipping |
| Attacks | sign flip, scaling, Gaussian, ALIE, IPM, lying about the sample count |
| Outer optimisers | SGD / Nesterov (DiLoCo), FedAdam, FedYogi, Adam(W); staleness weighting for late messages |
| Topologies | star, ring, complete, random regular |
| Privacy | clip-then-noise Gaussian mechanism with an RDP accountant (node-level) |
| Network | simulated delays and drops (in-process); HTTP with retries, timeouts and dead-peer handling |
| Data | FEMNIST (LEAF) with a checked download; synthetic non-iid tasks |

Every option is a key in `configs/config.yaml`, typed in `parley/config.py`; unknown keys raise. Any key can be overridden on the command line.

## Design

Each algorithm is three pure functions: `init_state`, `outgoing(state, ctx)` and `merge(state, messages, ctx)`. One node's round protocol is `NodeRuntime` in `parley/runtime.py`. The simulator and the HTTP node both drive it, so they differ only in how messages move, and a test checks that both give the same parameters.

Messages are msgpack, decoded against a template the receiver holds. Pickle is never used on network input.

The tests are written to catch wrong numbers, not only crashes. Algorithms are checked against hand-written oracles, aggregators against their breakdown points, privacy against its accounting, and the HTTP path against the simulator. Each claim and the mutation that the test catches is listed in [`TESTING.md`](TESTING.md). [`CLAUDE.md`](CLAUDE.md) documents the architecture and every public interface.

```
parley/
  algorithms.py  FedAvg          gossip.py      Gossip, ClippedGossip
  aggregators.py robust rules    attacks.py     attacks
  outer.py       outer optimisers, staleness    privacy.py  Gaussian mechanism + accountant
  topology.py    graphs, mixing weights         runtime.py  one node's round protocol
  simulate.py    in-process runs                node.py     one node over HTTP
  transport/     memory (simulated delay/drop), http, wire (msgpack)
  data/, models/, trainer.py
experiments/     demo (the figure), gossip, robust, robust_gossip, outer
deploy/          docker (compose), gcp (Terraform)
```

## Usage

### One node by hand

The docker and GCP deployments use this interface:

```bash
python -m parley.node node.id=1 'node.addresses=[10.0.0.10:5000,10.0.0.11:5000,10.0.0.12:5000]' \
    topology.name=star n_rounds=20 results_dir=results/ data=synthetic
```

- `node.addresses` lists all nodes in id order.
- In a star, node 0 is the server and holds no data.
- Every node writes `node-<id>.json` (per-round metrics, config, provenance stamp) and exits 0.
- Rounds are synchronous. A node waits `node.round_timeout` seconds for its neighbours, then stops waiting for any that are missing.

### FEMNIST

```bash
python scripts/get_femnist.py           # -> data/femnist/ (or $FEMNIST_DIR); checks size and sha256
uv run python -m parley.simulate data=femnist model=cnn
```

For docker, `data/` is mounted read-only; set `DATA=femnist MODEL=cnn`.

### Gossip (no server)

`algorithm.name=gossip` runs decentralised SGD (D-PSGD).
- Every node trains locally, sends its parameters to its graph neighbours, and averages what it receives with Metropolis–Hastings weights.
- Topologies: `ring`, `complete`, `random_regular` (set `topology.degree`).
- `star` is refused because its server holds no data.
- Design decisions (missing messages, optimiser state, why gossip sends parameters and not deltas) are in `parley/gossip.py`.

```bash
uv run python -m parley.simulate algorithm.name=gossip topology.name=ring topology.n_nodes=8 n_rounds=20
uv run python -m parley.simulate algorithm.name=gossip topology.name=random_regular topology.degree=3 \
    topology.n_nodes=8 delivery.drop_prob=0.2 delivery.max_delay=2        # simulated asynchrony
uv run python scripts/launch_local.py --n-nodes 4 --results-dir results/gossip -- \
    algorithm.name=gossip topology.name=ring n_rounds=20                   # 4 HTTP processes
```

### Byzantine robustness

Server-side robust aggregation:

```bash
# 10 clients; clients 1-3 send sign-flipped updates; the server takes the coordinate-wise median
uv run python -m parley.simulate topology.n_nodes=11 algorithm.aggregator=median \
    attack.name=sign_flip 'attack.byzantine=[1,2,3]'
```

Aggregators:
- Set with `algorithm.aggregator`; options go in `algorithm.aggregator_kwargs`.
- Robust aggregators ignore the reported sample counts, because a Byzantine node can lie about them (`attack.kwargs.report_n_samples=1e6` hijacks `weighted_mean`).
- `krum` and `trimmed_mean` fall back to the median, with a logged warning, when too few updates arrive.

Attacks:
- `alie` and `ipm` see the honest updates of the round, so they run in the simulator only.

Without a server, `algorithm.gossip_rule=clipped` runs ClippedGossip (He, Karimireddy & Jaggi 2022).
- Each node clips every neighbour's difference `x_j - x_i` to norm `tau` before mixing, so one round moves it by at most `tau`, whatever its neighbours send.
- Set `tau` directly, or use `tau_rule=adaptive` for the paper's adaptive radius.
- For gossip, `attack.kwargs.relative_to_anchor=true` attacks a node's local update instead of its parameters.

```bash
uv run python -m parley.simulate algorithm.name=gossip algorithm.gossip_rule=clipped \
    algorithm.aggregator_kwargs.tau=1.0 topology.name=random_regular topology.n_nodes=12 topology.degree=4 \
    attack.name=scaling attack.kwargs.factor=1e6 'attack.byzantine=[0]'
```

### Outer optimisers and stale messages

With many local steps per round, the server can treat the averaged client update as a pseudo-gradient for an optimiser of its own:

```bash
# DiLoCo: outer Nesterov momentum (usually with an inner AdamW)
uv run python -m parley.simulate local_steps=50 trainer.name=adamw trainer.learning_rate=1e-3 \
    algorithm.outer_optimizer.learning_rate=0.7 algorithm.outer_optimizer.momentum=0.9 \
    algorithm.outer_optimizer.nesterov=true
# FedAdam / FedYogi (Reddi et al. 2021, Alg. 2):
#   algorithm.outer_optimizer.name=fedadam algorithm.outer_optimizer.learning_rate=0.01
# asynchronous delivery, stale updates down-weighted by (1 + s)^-0.5:
uv run python -m parley.simulate delivery.max_delay=3 algorithm.staleness.name=polynomial
```

The default (outer SGD with learning rate 1, no staleness weighting) is plain FedAvg. With gossip, a non-default outer optimiser takes a step at every node.

### Differential privacy

`privacy.enabled=true privacy.clip_norm=1.0 privacy.noise_multiplier=1.0` clips each client update and adds Gaussian noise before it leaves the node. Each node records ε in its HTTP result file (`node-<id>.json`).
- The guarantee is node-level and covers only the update contents.
- It does not cover sample counts or timing.
- It applies to FedAvg deltas only.

Read the docstring in `parley/privacy.py` before quoting a number.

## Reproducing the figure

```bash
python scripts/get_femnist.py
make demo-figure SCALE=small   # every panel at toy scale, a few minutes; the numbers mean nothing
make demo-figure SCALE=full    # the figure above
```

- The full run is 133 single-core runs, about 26 CPU-hours (81 minutes on a 22-vCPU machine).
- `run.py` skips runs whose result files exist, so with the committed results `make demo-figure` only redraws.
- Older, smaller experiments, one per extension, are in `experiments/{gossip,robust,robust_gossip,outer}/`.

## Cloud (optional)

`deploy/gcp/` holds Terraform for N spot VMs on one private network. The VMs have no external IPs, connect over IAP SSH, upload results to a GCS bucket, and power themselves off. See `deploy/gcp/README.md` for cost and `terraform destroy`. The docker path above is the main way to reproduce results.

## Limitations

- HTTP rounds are synchronous. Real asynchrony (merging whatever has arrived) exists only in the simulator.
- Omniscient attacks (ALIE, IPM) need the honest nodes' updates, so they run in the simulator only.
- The per-receiver attacks from the ClippedGossip paper are not built.
- Differential privacy and gossip don't combine: gossip sends parameters, and the mechanism needs deltas.
- CPU only, one model per process, no model parallelism. Models are small CNNs and MLPs.

## References

- FEMNIST: Caldas et al., *LEAF: A Benchmark for Federated Settings*, [arXiv:1812.01097](https://arxiv.org/abs/1812.01097). This repo uses the Flower copy ([`flwrlabs/femnist`](https://huggingface.co/datasets/flwrlabs/femnist); Beutel et al., [arXiv:2007.14390](https://arxiv.org/abs/2007.14390)).
- FedAvg: McMahan et al., *Communication-Efficient Learning of Deep Networks from Decentralized Data*, [arXiv:1602.05629](https://arxiv.org/abs/1602.05629).
- D-PSGD: Lian et al., *Can Decentralized Algorithms Outperform Centralized Algorithms?*, [arXiv:1705.09056](https://arxiv.org/abs/1705.09056).
- ClippedGossip: He, Karimireddy & Jaggi, *Byzantine-Robust Decentralized Learning via ClippedGossip*, [arXiv:2202.01545](https://arxiv.org/abs/2202.01545).
- Aggregators:
  - Krum: Blanchard et al. 2017.
  - Trimmed mean and median: Yin et al. 2018.
  - RFA: Pillutla et al. 2022.
  - Centred clipping: Karimireddy, He & Jaggi 2021.
- Attacks: ALIE, Baruch et al. 2019; IPM, Xie et al. 2020.
- Outer optimisers:
  - DiLoCo: Douillard et al., [arXiv:2311.08105](https://arxiv.org/abs/2311.08105).
  - FedAdam / FedYogi: Reddi et al., *Adaptive Federated Optimization*, [arXiv:2003.00295](https://arxiv.org/abs/2003.00295).
  - Staleness: Xie et al., FedAsync, [arXiv:1903.03934](https://arxiv.org/abs/1903.03934).

## License

MIT. FEMNIST is distributed under its own terms (BSD-2-Clause on the Flower copy).
