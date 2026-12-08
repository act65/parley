# parley.data

## FEMNIST

`femnist.py` provides `FemnistDataset`, a `FederatedDataset` (see `base.py`) over FEMNIST from
LEAF: 28x28 grayscale handwritten characters, 62 classes (`0-9`, `A-Z`, `a-z`), naturally
partitioned by writer.

### Getting the data

```bash
python scripts/get_femnist.py                 # -> data/femnist/ (git-ignored)
python scripts/get_femnist.py --out DIR       # or: FEMNIST_DIR=DIR python scripts/get_femnist.py
```

The script downloads one parquet file (201 MB) from the Hugging Face dataset
[`flwrlabs/femnist`](https://huggingface.co/datasets/flwrlabs/femnist) at a pinned revision,
checks its size and sha256, decodes the PNGs and writes a cache of plain `.npy` files (~640 MB)
that loads as a memory map. It does nothing if the cache already exists (`--force` rebuilds).
It needs `pyarrow` and `pillow` (both in the main dependencies). On devbox it took 70 s in total.

The loader looks in `data_dir`, else `$FEMNIST_DIR`, else `./data/femnist`, and if the cache is
missing raises an error that names the script.

**License and citation.** The dataset card gives the license as BSD-2-Clause. It is derived from
NIST Special Database 19. Cite LEAF: Caldas et al., *LEAF: A Benchmark for Federated Settings*,
arXiv:1812.01097 (2018). If you use the Flower copy, the card also asks you to cite Flower:
Beutel et al., arXiv:2007.14390.

### What the data look like (measured 2026-12-08 on revision `df739a2`)

| | |
|---|---|
| samples | 814,277 (as on the dataset card) |
| writers | 3,597 |
| classes | all 62 present; per class 2,214 to 44,706 samples |
| class mix | 49.5% digits, 27.1% upper case, 23.5% lower case |
| samples per writer | min 18, 5% 134, 25% 165, median 178, 75% 306, 95% 392, max 583 |
| distinct labels per writer | 5% 43, median 57, 95% 61 |
| pixels | background is white: byte 255 (88% of pixels); the mean pixel is 0.96 after scaling |

Writers are not IID. The fraction of digits in a writer's samples varies 35 times more than it
would if samples were assigned to writers at random (the shuffled control gives 1.0). The mean
total-variation distance between a writer's label histogram and the global one is 0.26, against
0.195 after shuffling (most of the 0.195 is sampling noise from ~200 samples over 62 classes).

### FemnistDataset

```python
FemnistDataset(n_silos=None, max_writers=None, test_fraction=0.2,
               min_samples_per_writer=10, seed=0, data_dir=None)
```

- Each writer's samples are split into train and test first. The split depends only on
  `(seed, writer id)`, so grouping or subsampling writers never changes it.
  `n_test = round(test_fraction * n)` clipped to `[1, n-1]`.
- `n_silos=None` gives one silo per writer. An int shuffles the writers (by `seed`) and cuts them
  into that many groups with near-equal writer counts. Sample counts per group are not balanced.
- `max_writers` keeps a uniform random subset of the eligible writers (by `seed`).
- Inputs are float32 in [0, 1] (byte / 255, not inverted), shape (28, 28, 1). Labels are int32
  in [0, 62); the character is `femnist.CLASSES[label]`.
- `central_test()` concatenates every silo's test split.
- Silos are built on first access and cached. With every writer, all silos together hold about
  2.6 GB of float32. On devbox, init takes 0.2 s and building every silo plus `central_test`
  takes 1 to 2 s; with `max_writers=100` it takes 0.06 s.

The Hydra config is `configs/data/femnist.yaml` (`data=femnist`).

Tests: `tests/test_femnist.py`. The unit tests build a fake cache in `tmp_path` and do not need
the download. The `TestRealData` tests run with `--run-expensive` or `RUN_EXPENSIVE=1` and skip
if the cache is missing.

**The old loaders.** `FeMNIST` and `GroupedFeMNIST` in `legacy.py` read LEAF JSON files from a
hard-coded path. They are replaced by `FemnistDataset`, and their tests
(`tests/test_gfemnist.py`, the old `tests/test_femnist.py`) and `configs/data/gfemnist.yaml` have
been removed.
