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

Run 2026-12-08 on devbox (commit ea8f8ce, 399 runs, 6 workers, 689 s wall at load ~20-30).
Full table: `results/femnist/SUMMARY.md`; figure: `results/femnist/robust_accuracy.png`.
Numbers: final pooled accuracy, median [min, max] over seeds 0-2.

![accuracy vs Byzantine clients](results/femnist/robust_accuracy.png)

- No attack: plain FedAvg 0.275 [0.255, 0.276]; median / trimmed mean / geometric median 0.258,
  centred clipping 0.265. Krum 0.085 [0.062, 0.152] and Multi-Krum 0.208: selecting one or four
  clients' updates on non-iid writers costs a lot even without attack.
- Plain FedAvg breaks as expected: scaling x10 at f = 2: 0.050 [0.050, 0.053]; sign flip at f = 3:
  0.091 [0.084, 0.160]; the n_samples lie at f = 1 already gives 0.004 [0.002, 0.005] (worse than
  chance, 1/62 = 0.016): one lying client hijacks the weighted mean.
- Robust rules ignore the lie: under `sign_flip_lie` every robust rule gives exactly its
  `sign_flip` numbers (weights are not used).
- Scaling and Gaussian noise: every rule except Krum stays within ~0.03 of its no-attack accuracy
  up to f = 3 (e.g. scaling f = 3: median 0.236, geometric median 0.250, centred clipping 0.256).
- Sign flip is the hardest of the simple attacks here. At f = 3 the median gives 0.150 [0.090, 0.215], the
  trimmed mean 0.137, the geometric median 0.133 and centred clipping 0.108. Only Multi-Krum holds,
  at 0.257 [0.253, 0.279]. With tau = 0.3, about one honest delta norm, centred clipping rarely
  clips and behaves almost like the mean (0.144 vs 0.136 at f = 2).
- ALIE at the paper's z_max is weak at n = 10 (z <= 0.52): every rule, the mean included, stays
  at 0.22-0.26.
- IPM (eps 0.1) is the attack that separates the rules. It destroys Krum (0.045 at f = 3) and
  halves Multi-Krum (0.115), because the small-norm inverted mean is the most central update.
  The coordinate-wise rules and the mean are barely affected.

Ties: differences below ~0.03 between robust rules are within the seed range (3 seeds).

## Caveats

- Three seeds per arm and 20 rounds: differences of a few accuracy points between robust rules
  are within the seed range; read the figure for orders of magnitude (works / broken).
- Attacks are applied to the deltas of the 10 clients only; the server is honest. Byzantine ids
  are the first n clients, the same in every arm; their silos differ in size and writers.
- Krum and the trimmed mean are told f = 3 in every cell (an upper bound, as a deployment would).
- ALIE is omniscient: it sees the honest deltas of the round (simulator only, see
  `parley/attacks.py`). With the paper's z, f = 1 of 10 is no attack at all.
- `gaussian` scale and `scaling` factor are fixed, not tuned per aggregator.
