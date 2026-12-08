# Robust aggregation under Byzantine attacks (R4)

Started 2026-12-08. Serves the README / blog claim "robust aggregation (with attacks to defend
against)": which aggregator keeps star FedAvg working when some clients are Byzantine, and
against which attack.

## What is tested

Star FedAvg on FEMNIST, 10 clients + 1 data-less server. Every aggregator is crossed with every
attack and with n_byzantine in {1, 2, 3} (clients 1..n are Byzantine), plus each aggregator's
no-attack run (n_byzantine = 0). Same seeds (0, 1, 2) in every arm; the seed sets the writer
subsample, initial parameters and batch order. Metric: pooled held-out accuracy of the server
model after the last round (all clients' test splits pooled).

| aggregator | config | note |
|---|---|---|
| mean | `weighted_mean` | plain FedAvg, weights = reported n_samples; the control |
| median | `median` | coordinate-wise |
| trimmed_mean | `trimmed_mean`, trim = 3 | b = 3 per side, i.e. tuned for the largest f |
| krum | `krum`, f = 3 | needs n >= 2f + 3 = 9 |
| multi_krum | `krum`, f = 3, m = 4 | mean of the 4 best-scored |
| geometric_median | `geometric_median` | smoothed Weiszfeld, nu 1e-6, up to 500 iterations |
| centered_clipping | `centered_clipping`, tau = 0.3, n_iter = 3 | tau ~ honest client |delta| (0.21-0.46 by round; `run.py --pilot`) |

| attack | config | note |
|---|---|---|
| sign_flip | scale 1 | sends -u |
| scaling | factor 10 | sends 10 u (boost by n) |
| gaussian | std 0.1 | replaces u by N(0, 0.01 I); honest |u| ~ 0.25 over ~125k params |
| alie | z from (n, f) | Baruch et al. z_max = 0, 0.25, 0.52 for f = 1, 2, 3: at f = 1 it sends the honest mean |
| ipm | eps 0.1 | sends -0.1 x honest mean |
| sign_flip_lie | scale 1, report_n_samples 1e6 | sign flip AND claims 1e6 samples |

Training: MLP 784-128-128-62, local SGD lr 0.05, 10 local steps of batch 32 per round, 20 rounds,
200 writers grouped into 10 silos (`max_writers=200`).

Controls: the no-attack run of plain FedAvg (what robustness should preserve) and plain FedAvg
under attack (what it should prevent). A failure of the experiment would be: robust rules no
better than the mean under sign flip / scaling / the lie (then the attack or the run is too weak
to say anything), or the no-attack mean not learning.

## How

```bash
export FEMNIST_DIR=$HOME/data/femnist                     # python scripts/get_femnist.py
uv run python experiments/robust/run.py --pilot           # honest |delta| per round, timing
PARLEY_GIT_COMMIT=<sha> uv run python experiments/robust/run.py   # the grid; resumes (skips existing cells)
uv run --with matplotlib python experiments/robust/plot.py
```

`run.py` writes one JSON per cell to `results/femnist/` (`<aggregator>__<attack>__f<n>__s<seed>.json`:
config, accuracy every 5 rounds, wall time, `run_provenance()`). `plot.py` writes
`results/femnist/robust_accuracy.png`, `SUMMARY.md` (median [min, max] over seeds per cell) and
`summary.json`. matplotlib is not a project dependency, hence `--with`. `PARLEY_GIT_COMMIT` stamps
the commit into the provenance where the code was copied without `.git` (as `vm-run` does).

## Results

RESULTS_PLACEHOLDER

## Caveats

- Three seeds per arm and 20 rounds: differences of a few accuracy points between robust rules
  are within the seed range; read the figure for orders of magnitude (works / broken).
- Attacks are applied to the deltas of the 10 clients only; the server is honest. Byzantine ids
  are the first n clients, the same in every arm; their silos differ in size and writers.
- Krum and the trimmed mean are told f = 3 in every cell (an upper bound, as a deployment would).
- ALIE is omniscient: it sees the honest deltas of the round (simulator only, see
  `parley/attacks.py`). With the paper's z, f = 1 of 10 is no attack at all.
- `gaussian` scale and `scaling` factor are fixed, not tuned per aggregator.
