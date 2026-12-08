# Byzantine-robust gossip (ClippedGossip) on FEMNIST

Question: without a server, does ClippedGossip (He, Karimireddy & Jaggi 2022; `parley/gossip.py`)
keep honest nodes learning when f in {0, 1, 2} of 12 nodes are Byzantine, where plain gossip
(D-PSGD) breaks? How close does it come to a star with a robust server (FedAvg + median)?

## Setup

- FEMNIST, 200 writers grouped into 12 silos (`max_writers=200`, test fraction 0.2), the same
  silos for every arm; MLP 784-128-128-62; local SGD lr 0.05, 10 steps of batch 32 per round;
  20 rounds; seeds 0, 1, 2 (data split and model init follow the seed).
- Gossip arms: random 4-regular graph of 12 nodes (topology seed 0, fixed), MH weights (1/5 each).
  Byzantine nodes 0 (f = 1) and 0, 5 (f = 2); node 5's and node 0's neighbourhoods overlap, so
  one honest node puts weight 0.4 on Byzantines (delta_max).
- Star arm: 12 clients + data-less server, coordinate-wise median of deltas; Byzantine clients 1 (and 6).
- Arms: `gossip` (`gossip_rule=mix`), `clipped` (`gossip_rule=clipped`, `tau=0.3`), `clipped_ad`
  (`tau_rule=adaptive`, `delta` = delta_max from the graph: 0, 0.2, 0.4), `star_median`.
- tau = 0.3 from `run.py --pilot`: honest neighbour distances |x_j - x_i| at merge time are
  0.23-0.45 (median ~0.31) in every round of plain gossip without attack (seed 0). Not tuned further.
- Attacks act on the local update in both protocols (gossip: `attack.kwargs.relative_to_anchor=true`):
  `sign_flip` scale 10 (sends anchor - 10 (x - anchor), resp. -10 delta) and `gaussian` std 1
  (anchor + N(0, I), resp. N(0, I); norm ~350 vs an honest update ~0.3).
- Metric: accuracy on the pooled held-out set after round 20: gossip, mean over the HONEST nodes'
  models (and the worst honest node); star, the server's model. A model with nan/inf scores 0
  (did not happen in this grid).

```bash
export FEMNIST_DIR=$HOME/data/femnist
uv run python experiments/robust_gossip/run.py --pilot      # neighbour distances, delta_max
uv run python experiments/robust_gossip/run.py              # 60 runs, resumes; writes SUMMARY.md
uv run python experiments/robust_gossip/run.py --summarize
```

## Results

Run 2026-12-08 on devbox at commit 62965e2 (60 runs, 4 workers, 800 s wall at load ~50). The
provenance stamps say `commit: null` (the code was copied without `.git` and the run was not
given `PARLEY_GIT_COMMIT`); the code was that of 62965e2. Table: `results/femnist/SUMMARY.md`.

Mean over 3 seeds of the honest-node mean accuracy, [min, max] over seeds, (worst honest node):

| attack | f | gossip | clipped (tau 0.3) | clipped_ad | star + median |
|---|---|---|---|---|---|
| none | 0 | 0.188 [0.163, 0.215] (0.099) | 0.188 [0.163, 0.212] (0.103) | 0.190 [0.162, 0.220] (0.106) | 0.208 [0.186, 0.242] |
| gaussian | 1 | 0.034 [0.026, 0.041] (0.014) | 0.171 [0.146, 0.194] (0.102) | 0.164 [0.140, 0.196] (0.098) | 0.209 [0.180, 0.249] |
| gaussian | 2 | 0.029 [0.023, 0.032] (0.006) | 0.156 [0.125, 0.184] (0.082) | 0.139 [0.115, 0.181] (0.064) | 0.195 [0.172, 0.228] |
| sign_flip | 1 | 0.081 [0.067, 0.088] (0.048) | 0.153 [0.133, 0.169] (0.096) | 0.152 [0.133, 0.175] (0.098) | 0.192 [0.149, 0.224] |
| sign_flip | 2 | 0.034 [0.033, 0.036] (0.005) | 0.131 [0.117, 0.152] (0.075) | 0.129 [0.109, 0.157] (0.067) | 0.153 [0.108, 0.186] |

Paired per seed (same data, init, graph):

- No attack: clipping costs nothing measurable: clipped - gossip = +0.002, -0.002, 0.000;
  adaptive - gossip = +0.003, +0.005, -0.001.
- Under attack plain gossip collapses to 0.03-0.08 (chance is 1/62 = 0.016; the worst honest node
  reaches 0.005). ClippedGossip beats it in every one of the 12 attacked (attack, f, seed) cells,
  by +0.05 to +0.17 (fixed tau) and +0.05 to +0.17 (adaptive).
- But ClippedGossip does not hold its no-attack accuracy (0.188): with fixed tau it loses
  0.017-0.035 at f = 1 and 0.032-0.057 at f = 2 (seed means). Each round a Byzantine neighbour still pulls a node by up to
  W tau = 0.06 in a bad direction, about one fifth of an honest neighbour distance.
- Fixed vs adaptive tau: a tie (paired differences -0.008 to +0.039; adaptive is lower in the
  f = 2 gaussian cell on all seeds, by 0.003-0.039).
- Star + median is higher than ClippedGossip in 11 of 12 attacked cells (by 0.012-0.068; once
  lower, sign flip f = 2 seed 1, where the median itself drops to 0.108). The star also has
  0.02 more accuracy without attack: with 20 rounds and degree 4, gossip has not reached
  consensus (worst honest node ~0.10 vs mean ~0.19).

## Caveats

- 3 seeds, 20 rounds, one graph; differences of a few points between the clipped arms and the
  star are within the seed range. The ordering gossip << clipped < star holds on every seed.
- tau was set from a pilot of the no-attack run, not tuned per attack; the adaptive rule was
  given the true delta_max of the graph, which a deployment would have to bound.
- Attacks are non-omniscient update attacks. ALIE / IPM run in gossip (network-wide honest
  statistics, simulator only) but are not in this grid; the paper's dissensus attack (a
  different message per receiver) is not built.
- Byzantine nodes are not evaluated; their neighbours are. A node with both Byzantine nodes as
  neighbours (weight 0.4) is the worst case in the f = 2 cells.
