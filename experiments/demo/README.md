# Headline experiment: parley on FEMNIST

Started 2026-12-08. Produces the figure for the repository README, the blog post and the CV
entry (`CLAUDE.md`, Goal 2: "one command runs the FEMNIST demo and regenerates the headline
figure"). It combines the three extensions (gossip R3, robust aggregation R4, outer optimisers R5)
into one figure with four claims, run at a budget where the curves have flattened (the earlier
experiments in `experiments/{gossip,robust,outer}` were all under-trained).

![headline figure](results/full/headline.png)

STATUS: pipeline built and validated at `--scale small`; the `--scale full` run is pending
(ClippedGossip, panel 3, is being added to the library on another branch).

## Commands

```bash
python scripts/get_femnist.py --out data/femnist      # once, ~70 s; or set FEMNIST_DIR
export FEMNIST_DIR=$PWD/data/femnist
uv run python experiments/demo/run.py --scale small   # smoke test, every panel, a few minutes
uv run python experiments/demo/run.py --scale full    # the published figure (see wall-clock below)
uv run --extra dev python experiments/demo/summarise.py --tag full   # -> results/full/SUMMARY.md
uv run --extra dev python experiments/demo/plot.py --tag full        # -> results/full/headline.{png,svg}
make demo-figure                                      # the three steps above (SCALE=small|full)
```

`run.py` writes one JSON per (arm, seed) to `results/<scale>/` (`<arm>__s<seed>.json`: evaluation
rows, config, wall time, `run_provenance()`), skips files that exist (so it resumes), and runs
the panel-4 evaluation and the ClippedGossip arms as soon as the results they depend on exist.
On a machine whose copy of the code has no `.git` (`vm-run`), set
`PARLEY_GIT_COMMIT=$(git rev-parse HEAD)` so the stamp records the commit. An arm the library
cannot run (ClippedGossip before `algorithm.gossip_rule` exists) is skipped with a message; rerun
the same command once it exists and only the missing runs execute.
`plot.py` and `summarise.py` read the result files only.

## Setup shared by every arm

- Data: FEMNIST (LEAF), a fixed subsample of writers (data seed 0, the same in every run) with
  >= 10 samples each, split 80/20 per writer, grouped into n = 10 silos of near-equal writer
  count. Metric: accuracy on the **pooled held-out split of all writers** (the same set for every
  arm, Byzantine silos' writers included).
- Model: CNN, 2 x (3x3 conv, ReLU, 2x2 max-pool) + dense head. Inner optimiser: plain SGD, batch
  32, one learning rate for every arm (not tuned per arm; see caveats).
- Seeds: every arm runs the same seeds; a seed sets the initial parameters (shared by all
  nodes), each node's batch order and the random-regular graph. Panel 4's tuning uses a
  separate seed (100) that never enters the reported numbers.
- In-process simulator (`parley.simulate.simulate`), synchronous rounds, no delays or drops.

## The four panels

### 1. Why federate

Claim: star FedAvg reaches clearly higher pooled accuracy than any client training alone, and
gets close to training on all the data pooled in one place.

Arms: FedAvg (n clients + data-less server, weighted mean, K local steps per round); local only
(every client trains alone: gossip on a ring with every message dropped; we report the mean over
clients and the worst client); centralised (one client holding every silo's training data,
n x K steps per round, so at every round it has used the same number of gradient steps and
samples as the n FedAvg clients together; same model, same initial parameters).

Falsified if: FedAvg's paired advantage over the local mean is a tie, or the local arm matches
centralised (then the task is too easy for the comparison to mean anything).

### 2. No server

Claim: gossip (D-PSGD with Metropolis-Hastings weights) with no server reaches FedAvg's accuracy;
the bytes it needs are set by the graph: a ring sends as many bytes per round as the star
(2n messages), a random 4-regular graph 4n, the complete graph n(n-1).

Bytes: the msgpack wire size of one message (`parley.transport.wire.encode`, payload only, no
HTTP overhead; a delta and a params message have the same size) times the number of messages
the simulator's network logged as sent. Computed, not measured on a socket.

Falsified if: a gossip arm ends below FedAvg on every seed by more than a point, or needs far
more bytes than the star to reach the same accuracy on the sparse graphs.

### 3. Robustness

Claim: with f of 10 nodes Byzantine, plain averaging (FedAvg mean, plain gossip) collapses and
a robust rule (FedAvg with trimmed mean; ClippedGossip without a server) keeps accuracy near
its no-attack value.

Attack: `scaling` with factor 10 (= n, the "boost by n" model-replacement scale): each Byzantine
node sends 10 x its honest payload, every round. Chosen over sign flip from
`experiments/robust/` results: under scaling the mean collapses already at f = 1 (0.13, at
f >= 2 0.05) while the robust rules stay within ~0.03 of their no-attack accuracy, a clean
separation; under sign flip every robust rule also degraded at f = 3 (0.13-0.15), so the panel
would not separate "robust" from "not robust". For gossip the payload is the parameters, so a
Byzantine node sends 10 x its parameters.

Byzantine nodes are the first f data silos in every arm (star: clients 1..f; gossip: nodes
0..f-1), the same silos for every f. Gossip arms use the complete graph, so every honest node
hears every other node, as the server does in the star (the like-for-like comparison).
Accuracy is the mean over honest nodes (the server's model in the star).

Robust rules, no tuning on attacked runs: trimmed mean trims 3 per side (the largest f; as
`experiments/robust`). ClippedGossip's radius tau is set by one rule, not a grid: the median
honest neighbour distance ||x_j - x_i|| (before mixing) in plain complete-graph gossip without
attack, on the tuning seed, over the second half of training (`run.py: clip_radius`).

Falsified if: the robust line is not above the plain line by more than a point at f >= 1 on
every seed, or the plain line does not fall (then the attack is too weak to say anything).

### 4. Infrequent communication

Claim: at a fixed budget of local steps per client, as communication gets rarer (larger K, fewer
rounds), an outer optimiser (DiLoCo-style outer Nesterov; FedAdam) loses less accuracy than plain
FedAvg.

Arms (star, same inner optimiser, `inner_state=keep`), each tuning ONE knob, its outer learning
rate, over 5 values, on tuning seed 100, by final accuracy; the best lr per (arm, K) then runs on
the eval seeds:

| arm | outer optimiser | lr grid |
|---|---|---|
| FedAvg | SGD, no momentum (lr 1 = textbook FedAvg) | 0.5, 1, 2, 4, 8 |
| DiLoCo | SGD, Nesterov momentum 0.9 | 0.1, 0.3, 0.7, 1.5, 3 |
| FedAdam | Reddi et al. 2021 Alg. 2 (b1 0.9, b2 0.99, tau 1e-3) | 0.003, 0.01, 0.03, 0.1, 0.3 |

Grids from `experiments/outer/`, where the best lrs were FedAvg 1-8, DiLoCo 0.7-1.5, FedAdam
0.03-0.1 and several sat at a grid edge with 3 values; each grid now spans the previous best
values with room on both sides. `SUMMARY.md` flags any chosen lr that is at a grid edge.

Falsified if: at the largest K the outer optimisers tie or lose to FedAvg on the paired
per-seed differences.

## Controls

- Panel 1: local-only (lower reference) and centralised (upper reference).
- Panel 3: f = 0 of every arm (what robustness should preserve), and the plain rules under attack
  (what it should prevent). The robust rules' cost without attack is visible at f = 0.
- Flattening: `SUMMARY.md` reports, for every panel-1/2 curve, the accuracy gained over the last
  20% of rounds per seed, and labels it "flat" only if the median gain is below 0.01.

## Results

(filled in after the full run)

## Caveats

- One inner learning rate for every arm, not tuned per arm; panel 4's outer learning rates are
  tuned (5 values per arm) on one seed.
- FedAvg weights clients by sample count; gossip (Metropolis-Hastings) weights nodes equally.
  With near-equal silos the difference is small, but it is a difference.
- In-process simulator, synchronous rounds: bytes are computed from the wire format, not measured
  on a network; wall time is compute.
- The robustness panel uses one attack (scaling x10), on fixed Byzantine silos, with an honest
  server; other attacks (sign flip, ALIE, IPM) are in `experiments/robust/`.
- Five seeds: differences of a point or two are within seed spread; read the paired differences.
