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
PARLEY_GIT_COMMIT=<commit> FEMNIST_DIR=... uv run python experiments/gossip/run.py   # small default budget
uv run --with matplotlib python experiments/gossip/plot.py --tag small  # figure + SUMMARY.md
```

(`PARLEY_GIT_COMMIT` matters on devbox: `vm-run` syncs without `.git`, so the provenance stamp
cannot read the commit itself.)

Results: `results/<tag>/<arm>_seed<seed>.json` (rows per evaluation round, config, wall time,
`run_provenance()`), `results/<tag>/SUMMARY.md`, `results/<tag>/gossip_femnist.png`.

## Caveats

- FedAvg weights clients by sample count, gossip (MH) weights nodes equally; with writers grouped
  into near-equal silos the difference is small, but it is a difference.
- One learning rate for every arm, not tuned per arm (equal tuning effort: none).
- In-process simulator, synchronous rounds; wall time is compute, not network.
- Bytes are payload bytes on the wire format, without HTTP overhead.

## Results: `results/main/` (2026-12-08, devbox)

`run.py --tag main --writers 96 --rounds 20 --eval-every 4 --seeds 0 1 2` (n = 8 nodes, 5 local
SGD steps of lr 0.1, batch 32, CNN width 16, random-regular degree 4). Run from commit `e3ae38d`
(the stamps say `commit: None`: synced without `.git`, before `PARLEY_GIT_COMMIT` was set).
17 min wall on devbox at load average 17-62 on 8 cores (each arm 35 s when the machine was
quieter, up to 190 s at the peak); an idle 8-core machine should take about 10 min.
Table: `results/main/SUMMARY.md`; figure: `results/main/gossip_femnist.png`.

Final round, median [min, max] over 3 seeds:

| arm | pooled acc | worst node | acc - star, paired | consensus distance | MB sent / round |
|---|---|---|---|---|---|
| star FedAvg | 0.240 [0.192, 0.263] | 0.240 | 0 | 0 | 3.3 (16 msgs) |
| gossip complete | 0.261 [0.250, 0.286] | 0.261 | +0.046 [-0.002, +0.058] | 7e-14 | 11.5 (56) |
| gossip random-regular (d=4) | 0.255 [0.252, 0.278] | 0.215 | +0.038 [-0.008, +0.060] | 6.3e-3 | 6.6 (32) |
| gossip ring | 0.242 [0.196, 0.261] | 0.188 | +0.004 [-0.021, +0.021] | 3.0e-2 | 3.3 (16) |
| no communication | 0.193 [0.119, 0.195] | 0.083 | -0.068 [-0.073, -0.047] | 1.6 | 3.3 sent, 0 delivered |

Reading:
- Every communicating arm beats the no-communication control on every seed (paired), and the
  control's worst node is far worse (0.05-0.10): the run is long enough to separate them.
- Gossip vs star FedAvg is a **tie** at this budget: the paired differences straddle zero for every
  gossip arm (3 seeds). Do not read "complete beats star" into +0.046; the arms also differ in
  weighting (FedAvg by sample count, MH equally) and in batch streams (node ids differ).
- Consensus distance is ordered complete (round-off) < random-regular < ring < none on every seed,
  as the spectral gap predicts; it plateaus (local steps keep pulling nodes apart), and the ring's
  disagreement shows as a worse worst node (0.188 vs 0.240).
- Bytes: ring = star (2n messages), random-regular d n, complete n(n-1); a message is 205 kB.
- Under-trained: accuracy is still rising at round 20 (FEMNIST CNNs reach 0.7-0.8). The ranking at
  convergence is not established by this run.
