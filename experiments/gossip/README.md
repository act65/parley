# Gossip vs star FedAvg on FEMNIST

Started 2026-12-08. Serves the R3 claim in `CLAUDE.md`: decentralised learning with no server
(`parley/gossip.py`, D-PSGD with Metropolis-Hastings weights) works on FEMNIST, and what it costs
in accuracy, agreement between nodes and communication compared with a central server.

## What is tested

Claim: on a sparse graph (ring, random-regular) gossip reaches pooled held-out accuracy close to
star FedAvg and clearly above training alone; the nodes' disagreement (consensus distance) is
ordered by the graph's spectral gap (complete < random-regular < ring); messages per round are
set by the graph: star 2n, ring 2n, random-regular d n, complete n(n-1).

What would count as failure: a gossip arm no better than the no-communication control, or a
consensus distance that does not fall with the spectral gap, or (control) the no-communication
arm matching FedAvg (then the run is too short or the task too easy to tell anything apart).

## Arms

Same seeds in every arm; for a seed, every arm sees the same writers, the same silos (writers
grouped into n silos), the same initial model and the same hyper-parameters.

| arm | algorithm | graph | notes |
|---|---|---|---|
| star | FedAvg (library default: weighted by n_samples, delta messages) | 1 data-less server + n clients | consensus distance is 0 after each round (clients adopt the server model) |
| complete | gossip | complete, n nodes | MH weights = 1/n: exact unweighted averaging each round |
| rr | gossip | random d-regular (topology seed = run seed) | |
| ring | gossip | ring | slowest mixing |
| none | gossip on a ring with `delivery.drop_prob=1` | - | control: every node trains alone |

Metrics (over the n data-holding nodes, at evaluation rounds): accuracy of each node's model on
the pooled held-out set (all writers' test splits): mean, min and max over nodes; consensus
distance `(1/n) sum_i ||x_i - xbar||^2` over parameters; messages and bytes sent and delivered per
round (bytes = msgpack wire size of one message times the message count).

## How

```bash
FEMNIST_DIR=... uv run python experiments/gossip/run.py                 # small default budget
uv run --with matplotlib python experiments/gossip/plot.py --tag small  # figure + SUMMARY.md
```

Results: `results/<tag>/<arm>_seed<seed>.json` (rows per evaluation round, config, wall time,
`run_provenance()`), `results/<tag>/SUMMARY.md`, `results/<tag>/gossip_femnist.png`.

## Caveats

- FedAvg weights clients by sample count, gossip (MH) weights nodes equally; with writers grouped
  into near-equal silos the difference is small, but it is a difference.
- One learning rate for every arm, not tuned per arm (equal tuning effort: none).
- In-process simulator, synchronous rounds; wall time is compute, not network.
- Bytes are payload bytes on the wire format, without HTTP overhead.
