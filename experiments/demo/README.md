# Headline experiment: parley on FEMNIST

Started 2026-12-08. Produces the figure for the repository README, the blog post and the CV
entry (`CLAUDE.md`, Goal 2: "one command runs the FEMNIST demo and regenerates the headline
figure"). It combines the three extensions (gossip R3, robust aggregation R4, outer optimisers R5)
into one figure with four claims, run at a budget where the curves have flattened (the earlier
experiments in `experiments/{gossip,robust,outer}` were all under-trained).

![headline figure](results/full/headline.png)

STATUS: done 2026-12-09. `--scale full` run at commit 2f197cb (results below); ClippedGossip
from `main` at f79c2db.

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
- Model: CNN, 2 x (3x3 conv, ReLU, 2x2 max-pool) + dense head, width 8 (25k parameters, 100 kB
  per message). Inner optimiser: plain SGD, lr 0.1, batch 32, the same for every arm (see Pilot).
- Panels 1-3: K = 10 local steps per round, R = 300 rounds (3000 local steps per client).
- Scale `full`: 200 writers in 10 silos, 3 seeds (0, 1, 2). Scale `small`: 60 writers, width 8,
  K = 5, R = 16, f in {0, 2}, K in {2, 20}, 2 lrs per grid: a smoke test of every code path, its
  numbers mean nothing.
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

Attack: `sign_flip` with scale 10: each Byzantine node sends -10 x its local update every round
(FedAvg: -10 x its delta; gossip: `anchor - 10 (x - anchor)`, via `attack.kwargs.relative_to_anchor`,
the same attack on the update). How it was chosen: `experiments/robust/` (20 rounds) suggested
`scaling` x10 (mean collapsed, robust rules held) over sign flip x1 (robust rules also degraded
at f = 3). But at this experiment's budget neither is an attack on the mean worth the name: a
scale-1 flip by f < n/2 clients only shrinks the mean's step, and in the `--scale small` run
`scaling` x10 *raised* the mean's and plain gossip's accuracy (a boosted honest direction acts as
a larger learning rate). Sign flip x10 reverses the mean's step for any f >= 1 of 10, as in
`experiments/robust_gossip/`, so it is the attack under which "robust vs not robust" is a
statement about the rules and not about the learning rate. The switch was made after the first
small-scale run and before the full run.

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

Claim (as pre-registered): at a fixed budget of local steps per client, as communication gets
rarer (larger K, fewer rounds), an outer optimiser (DiLoCo-style outer Nesterov; FedAdam) loses
less accuracy than plain FedAvg. (Result: not what happened; see Results.)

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

## Pilot (2026-12-08, bigbox, `results/pilot-lr0.05/`, `results/pilot-lr0.1/`)

Before the full run: FedAvg, local-only, centralised and complete-graph gossip at 200 writers,
CNN width 16, K = 10, R = 300, seed 0, inner lr 0.05 and 0.1 (`run.py --scale full --tag
pilot-lr<lr> --seeds 0 --lr <lr> --only fedavg central local gossip_complete`, commit 4bd9545).
Final accuracy, lr 0.05 / 0.1: FedAvg 0.788 / 0.811, gossip complete 0.787 / 0.811, centralised
0.803 / 0.805 (peaks ~0.82 earlier), local mean 0.683 / 0.691. lr 0.1 was better or equal for
all four arms, not just FedAvg, and its curves were flatter at round 300 (FedAvg +0.009 over the
last 60 rounds), so every arm uses 0.1. This is the only inner-lr choice made, on one seed.

Cost: with 22 runs sharing the 22-vCPU VM (11 physical cores), one SGD step of batch 32 took
68 ms at width 16 and 18 ms at width 8 (`taskset`-pinned micro-benchmark), i.e. ~34 min vs ~9
min per 30k-step run. The user's budget for the full run was about 1.5-2 h of the VM, so the
full run uses width 8 and 3 seeds instead of width 16 and 5 (133 runs).

## Controls

- Panel 1: local-only (lower reference) and centralised (upper reference).
- Panel 3: f = 0 of every arm (what robustness should preserve), and the plain rules under attack
  (what it should prevent). The robust rules' cost without attack is visible at f = 0.
- Flattening: `SUMMARY.md` reports, for every panel-1/2 curve, the accuracy gained over the last
  20% of rounds per seed, and labels it "flat" only if the median gain is below 0.01.

## Results (`results/full/`, 2026-12-08/09, bigbox)

`run.py --scale full --workers 20` at commit 2f197cb: 133 runs (94 static + 27 panel-4 evals +
12 ClippedGossip), 4863 s wall (81 min) on the 22-vCPU VM, shared part of the time with another
user's jobs; sum of per-run wall 25.6 h. One run of 300 rounds took 450-1040 s (gossip runs are
the slowest: 10 nodes evaluate). `--scale small`: 170 s with 12 workers on the same VM.
All numbers: `results/full/SUMMARY.md`. Final pooled held-out accuracy, median [min, max] over
seeds 0-2; paired = per seed; a tie is |d| < 0.01.

1. **Why federate.** FedAvg 0.778 [0.765, 0.786]; local only 0.653 [0.651, 0.662] (mean client),
   0.625 [0.621, 0.633] (worst client); centralised 0.782 [0.781, 0.793]. FedAvg beats the local
   mean by +0.114 to +0.124 on every seed. Centralised - FedAvg: +0.017, +0.004, +0.007, i.e.
   one win and two ties: at equal total gradient steps FedAvg ends within 1-2 points of pooled
   training, though it gets there far later (centralised is at 0.75 by round 30).
2. **No server.** Gossip on the complete graph 0.781 and random 4-regular 0.776 tie FedAvg on
   every seed (|d| <= 0.005); the ring is a point lower (-0.011, -0.011, -0.008: two small losses,
   one tie). Bytes are set by the graph: ring = star (20 messages of 100 kB per round, 602 MB in
   total), random-regular 2x, complete 4.5x. To reach 0.70: star 181 MB, ring 201 MB,
   random-regular 361 MB, complete 813 MB.
3. **Robustness** (sign flip x10). FedAvg's mean collapses at f = 1 (0.034) and diverges (NaN
   parameters) at f >= 2; plain gossip falls to 0.205 [0.071, 0.273] at f = 1 and diverges at
   f >= 2. The trimmed mean holds 0.765 / 0.750 / 0.702 at f = 1 / 2 / 3, ClippedGossip
   (tau = 0.74, from the no-attack pilot) 0.765 / 0.748 / 0.714, both +0.50 to +0.74 over their
   plain counterpart on every seed. Without attack, neither costs anything measurable (paired
   ties). ClippedGossip vs trimmed mean: ties at f = 0-2, ClippedGossip slightly ahead at f = 3
   (+0.008, +0.019, +0.028). Both still lose 0.06-0.07 at f = 3 compared with no attack.
4. **Infrequent communication.** All tuned lrs are interior to their grids. FedAvg 0.788 / 0.778 /
   0.778 at K = 1 / 10 / 50; DiLoCo 0.799 / 0.797 / 0.788; FedAdam 0.798 / 0.798 / 0.790. The
   outer optimisers are ahead of FedAvg by +0.002 to +0.036 per seed at every K (17 of 18 paired
   differences positive; 10 beyond the 0.01 tie threshold, 8 ties), but the gap does **not grow
   with K**: at this budget even FedAvg loses only one point from K = 1 to K = 50 (60 rounds). So
   the pre-registered claim ("outer optimisers lose less as communication gets rarer") is not
   supported here; what the panel shows is a small, consistent advantage of a tuned outer
   optimiser at every K. (`experiments/outer` found large gaps at K = 10-50, but at 200 local
   steps, far from convergence; with 3000 steps the gap mostly closes.)
   Control: the FedAvg K = 10 eval runs have the same config as panel 1's FedAvg and give
   identical numbers (the simulator is deterministic).

**Flattening.** Accuracy gained over the last 20% of rounds (median over seeds): centralised
-0.007, local 0.006, gossip complete 0.007, random-regular 0.008: flat by the 0.01 rule.
FedAvg +0.011 [0.002, 0.012] and the ring +0.010 are at the threshold: still rising by about one
point per 60 rounds. So FedAvg's and the ring's final numbers would rise by roughly a point with
more rounds; the panel-1 tie with centralised and the panel-2 ring gap are within that.

## Caveats

- One inner learning rate for every arm, not tuned per arm; panel 4's outer learning rates are
  tuned (5 values per arm) on one seed.
- FedAvg weights clients by sample count; gossip (Metropolis-Hastings) weights nodes equally.
  With near-equal silos the difference is small, but it is a difference.
- In-process simulator, synchronous rounds: bytes are computed from the wire format, not measured
  on a network; wall time is compute.
- The robustness panel uses one attack (scaling x10), on fixed Byzantine silos, with an honest
  server; other attacks (sign flip, ALIE, IPM) are in `experiments/robust/`.
- Three seeds (budget): differences of a point or two are within seed spread; read the paired
  differences. CNN width 8 (budget) reaches ~0.78-0.80; the width-16 pilot reached ~0.81.
- The robustness attack is sign flip with scale 10, not the scale 1 of `experiments/robust`:
  with long training a scale-1 flip by f < n/2 clients only shrinks the mean's step (it is not
  an attack on the mean at all, given time), and `scaling` x10 boosts an honest direction, which
  at the small scale even *raised* the mean's accuracy (it acts like a larger learning rate).
  -10 x update reverses the mean's step for any f >= 1 of 10, so a collapse is the expected
  outcome for the plain rules; the panel shows that the robust rules prevent it, not that the
  attack is subtle. Gossip attacks act on the local update (`relative_to_anchor`).
- ClippedGossip's tau comes from a no-attack pilot on the tuning seed (one rule, no grid); the
  adaptive tau rule of the library was not used.
- Panel 4's K = 1 runs are 3000 rounds of what is close to large-batch SGD.
