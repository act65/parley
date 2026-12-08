# Outer optimisers on FEMNIST as the communication interval varies (R5)

Started 2026-12-08. Serves the R5 claim in `CLAUDE.md`: an outer optimiser designed for
infrequent, noisy, possibly-stale communication (DiLoCo-style outer Nesterov; FedAdam) does
better than plain FedAvg when clients take many local steps between rounds.

## What is tested, and what would count as failure

At equal total local steps per client (T = 200) and equal tuning effort, compare final pooled
held-out accuracy of FedAvg, DiLoCo (outer Nesterov) and FedAdam for K = 1, 10, 50 local steps
per round (R = 200, 20, 4 rounds). Failure: at K = 10 and 50, FedAvg ties or beats both outer
optimisers on the paired per-seed differences.

## How

- Data: FEMNIST (LEAF), 60-writer deterministic subsample (data seed 0), grouped into 3 client
  silos; pooled held-out set of the same writers. Model: CNN depth 2, width 16. Star topology,
  in-process simulator, synchronous rounds.
- Inner optimiser, identical in every arm: SGD lr 0.05, batch 32. Clients keep their inner
  optimiser state across rounds (`inner_state=keep`; SGD has none, so this does not matter here).
- Arms and tuning (one knob per arm, five values each, including the baseline):
  - `fedavg`: outer SGD lr in {0.5, 1, 2, 4, 8} (1 is textbook FedAvg)
  - `diloco`: outer SGD with Nesterov momentum 0.9, lr in {0.1, 0.3, 0.7, 1.5, 3}
  - `fedadam`: Reddi et al. 2021 (b1 0.9, b2 0.99, tau 1e-3), lr in {0.003, 0.01, 0.03, 0.1, 0.3}

  The grid started at the first three values of each; on the tuning seed every arm's best sat
  at the top edge (FedAvg K=50 excepted), so the two larger values were added to every arm
  before any evaluation run.
- Phase `tune`: every (arm, K, lr) on tuning seed 100; the best lr per (arm, K) by final
  accuracy goes to phase `eval`: seeds 0, 1, 2, the same for every arm. Seeds set the init and
  the batch order; the data split is fixed.
- Phase `async`: K = 10, `delivery.max_delay=3` (each message delayed U{0..3} rounds), FedAvg
  lr 1.0, constant vs polynomial (a = 0.5) staleness weighting, seeds 0, 1, 2.

```bash
FEMNIST_DIR=~/data/femnist python experiments/outer/run.py --phase all --workers 3
python experiments/outer/plot.py         # needs matplotlib
```

Outputs in `results/`: one JSON per run (`<phase>_<seed>_<arm>_K<K>_lr<lr>.json`: pooled
accuracy per evaluation round, config, `run_provenance()`), `SUMMARY.md` and `outer_femnist.png`.

## Results

Run 2026-12-08 on devbox (shared, load 25-40), 4 workers: tune 45 runs + eval 27 + async 6,
about 35 min wall including a first 3-value tuning pass (above the 20 min target; one run is
40-130 s under that load). Full table, per-seed numbers and the tuning grid: `results/SUMMARY.md`;
figure: `results/outer_femnist.png`.

Final pooled held-out accuracy, median [min, max] over seeds 0-2; paired difference vs FedAvg
per seed (wins / ties / losses, tie = within 0.005):

| K | rounds | FedAvg | DiLoCo (Nesterov) | FedAdam |
|---|---|---|---|---|
| 1 | 200 | 0.620 [0.594, 0.624] (lr 8) | 0.696 [0.691, 0.699] (lr 1.5); +0.067..+0.105, 3/0/0 | 0.663 [0.644, 0.697] (lr 0.03); +0.020..+0.103, 3/0/0 |
| 10 | 20 | 0.256 [0.254, 0.309] (lr 2) | 0.475 [0.454, 0.482] (lr 0.7); +0.165..+0.228, 3/0/0 | 0.541 [0.434, 0.560] (lr 0.1); +0.180..+0.285, 3/0/0 |
| 50 | 4 | 0.242 [0.210, 0.257] (lr 1) | 0.309 [0.286, 0.326] (lr 0.7); +0.044..+0.099, 3/0/0 | 0.127 [0.104, 0.204] (lr 0.1); -0.153..-0.006, 0/0/3 |

Reading:
- DiLoCo beats FedAvg on every seed at every K (9 of 9 paired comparisons). The largest gap is
  at K = 10 (about +0.2).
- FedAdam beats FedAvg at K = 1 and 10 but loses on every seed at K = 50 (4 rounds): its
  accuracy curve peaks at round 3 and falls (see the figure), so with so few rounds the
  adaptive step is unstable at the tuned lr. This is a loss, reported as such.
- The setting is budget-limited (200 local steps per client; nothing has converged), so the
  outer optimisers mostly act as a larger effective step size. FedAvg's own outer lr was
  tuned too (it is interior at K = 10 and 50; lr 4 collapses), but at K = 1 its best lr (8) is
  at the grid edge, so FedAvg may be under-tuned there.
- Async (K = 10, delays U{0..3}, FedAvg lr 1): constant 0.104 [0.049, 0.120] vs polynomial
  0.061 [0.060, 0.138]; paired polynomial - constant: -0.059, +0.033, +0.011. A tie at this
  size: no evidence either way. Both are far below synchronous FedAvg at lr 1 (0.193 on the
  tuning seed), so the stale-delta handling itself (clients that miss a broadcast keep training
  from their own params) costs more than the weighting recovers.

Provenance: the runs used a synced copy without `.git`, so `provenance.commit` in the JSON is
null. Code: `parley` at commit 384fe92 plus `experiments/outer/run.py` as committed with these
results (the grid change is described above).

## Caveats

- Small: 3 clients, 60 writers, 200 local steps per client, 3 seeds. Differences of a point or
  two are within seed spread; read the paired differences, not the medians.
- At K = 50 there are only 4 rounds, so an outer optimiser with momentum has little time to
  build up; at K = 1 there are 200 rounds of what is close to large-batch SGD.
- The inner optimiser is SGD in every arm. DiLoCo proper uses inner AdamW; that combination is
  wired (`trainer.name=adamw`) and tested, but not run here.
- Tuning used one seed and a 5-point grid per arm; the chosen lr can sit at a grid edge (see
  SUMMARY.md), in which case the arm may be under-tuned.
