"""Tests for parley/data/femnist.py and scripts/get_femnist.py.

Claims checked (docstring of femnist.py) and where:
  C1 protocol: n_silos/input_shape/n_outputs/task, Silo arrays with the documented dtypes,
     shapes and ranges                                                    -> TestProtocol
  C2 the cache round-trips: what write_cache is given is what silos return
     (pixel = byte/255, labels unchanged, rows stay with their writer)    -> TestCacheRoundTrip
  C3 per-writer split: train and test disjoint, union = the writer's rows,
     test size = round(fraction * n) clipped to [1, n-1]                  -> TestSplit
  C4 grouping is a partition of the kept writers; sample counts conserved -> TestGrouping
  C5 determinism under seed; different seeds differ; a writer's split does not
     depend on which other writers are kept                               -> TestDeterminism
  C6 central_test pools exactly the silo test splits                      -> TestProtocol
  C7 missing data -> error naming the download script                     -> TestErrors
  C8 the real data: 62 classes, writer/sample counts, non-IID by writer   -> TestRealData (expensive)

Fake data: writers have different sizes and different label sets, and every image encodes its
(writer, sample) identity in its pixels, so a row that moved to the wrong writer or split is
detectable from the returned arrays alone.

Expensive tests run with ``--run-expensive`` (if the root conftest defines it) or
``RUN_EXPENSIVE=1``, and skip if the FEMNIST cache is missing.
"""
from __future__ import annotations

import os

import numpy as np
import pytest

from parley.data import femnist
from parley.data.base import FederatedDataset, Silo
from parley.data.femnist import FemnistDataset

# --------------------------------------------------------------------------- fixtures

# writer id -> number of samples. Unequal sizes, including ones near the min_samples cut and
# sizes where round(0.2 * n) hits the [1, n-1] clip (n = 2, 3).
FAKE_SIZES = {"w07": 2, "w01": 3, "w13": 9, "w02": 10, "w05": 17, "w11": 31, "w03": 40, "w09": 12}


def _fake_arrays(seed: int = 0):
    """Shuffled rows from several writers. Pixel [0,0] = writer number, [0,1] = within-writer
    sample number, [0,2] = label, rest random. Each writer uses a different label subset."""
    rng = np.random.default_rng(seed)
    imgs, labels, wids = [], [], []
    for wnum, (wid, n) in enumerate(FAKE_SIZES.items()):
        lab_set = rng.choice(femnist.N_CLASSES, size=min(5, n), replace=False)
        for j in range(n):
            im = rng.integers(0, 256, size=(28, 28), dtype=np.uint8)
            lab = int(lab_set[j % len(lab_set)])
            im[0, 0], im[0, 1], im[0, 2] = wnum, j, lab
            imgs.append(im)
            labels.append(lab)
            wids.append(wid)
    # include extreme pixels so the [0, 1] range is actually exercised
    imgs[0][5, 5], imgs[1][5, 5] = 0, 255
    perm = rng.permutation(len(labels))  # interleave writers: the cache must regroup them
    return np.stack(imgs)[perm], np.array(labels)[perm], np.array(wids)[perm]


@pytest.fixture
def fake_dir(tmp_path):
    images, labels, wids = _fake_arrays()
    femnist.write_cache(tmp_path, images, labels, wids, meta={"source": "fake"})
    return tmp_path


def _identity(x: np.ndarray) -> list[tuple[int, int]]:
    """(writer number, sample number) encoded in each returned image."""
    raw = np.rint(x[:, 0, :2, 0] * 255).astype(int)
    return [tuple(r) for r in raw]


WRITER_NUM = {wid: i for i, wid in enumerate(FAKE_SIZES)}


def _ds(fake_dir, **kw) -> FemnistDataset:
    kw.setdefault("min_samples_per_writer", 2)
    return FemnistDataset(data_dir=fake_dir, **kw)


def _silo_writer_nums(ds: FemnistDataset, i: int) -> set[int]:
    s = ds.silo(i)
    return {w for w, _ in _identity(s.x_train)} | {w for w, _ in _identity(s.x_test)}


# --------------------------------------------------------------------------- unit


class TestProtocol:
    @pytest.mark.parametrize("n_silos", [None, 3])
    def test_conforms(self, fake_dir, n_silos):
        ds = _ds(fake_dir, n_silos=n_silos)
        # FederatedDataset is not @runtime_checkable: check its members by name.
        for name in [*FederatedDataset.__annotations__, "silo", "central_test"]:
            assert hasattr(ds, name), f"FemnistDataset lacks protocol member {name!r}"
        assert ds.input_shape == (28, 28, 1) and ds.n_outputs == 62 and ds.task == "classification"
        assert ds.n_silos == (len(FAKE_SIZES) if n_silos is None else 3)
        for i in range(ds.n_silos):
            s = ds.silo(i)
            assert isinstance(s, Silo)
            for x, y in [(s.x_train, s.y_train), (s.x_test, s.y_test)]:
                assert x.dtype == np.float32 and x.shape[1:] == (28, 28, 1), (x.dtype, x.shape)
                assert y.dtype == np.int32 and y.shape == (len(x),)
                assert 0.0 <= x.min() and x.max() <= 1.0, "inputs must be scaled to [0, 1]"
                assert 0 <= y.min() and y.max() < 62, "labels must lie in [0, 62)"
            assert len(s.x_train) >= 1 and len(s.x_test) >= 1, f"silo {i} has an empty split"
            assert ds.silo(i) is s, "silo(i) must return the same object every call"

    def test_pixel_range_reaches_both_ends(self, fake_dir):
        """byte 0 -> 0.0 and byte 255 -> 1.0 exactly (catches /256 or a missing scale)."""
        ds = _ds(fake_dir)
        allx = np.concatenate([np.concatenate([ds.silo(i).x_train, ds.silo(i).x_test]) for i in range(ds.n_silos)])
        assert allx.min() == 0.0 and allx.max() == 1.0, (allx.min(), allx.max())

    def test_central_test_pools_silo_tests(self, fake_dir):
        ds = _ds(fake_dir, n_silos=3)
        x, y = ds.central_test()
        xs = np.concatenate([ds.silo(i).x_test for i in range(3)])
        ys = np.concatenate([ds.silo(i).y_test for i in range(3)])
        np.testing.assert_array_equal(x, xs, err_msg="central_test inputs != concatenated silo tests")
        np.testing.assert_array_equal(y, ys, err_msg="central_test labels != concatenated silo tests")
        train_ids = {(w, j) for i in range(3) for w, j in _identity(ds.silo(i).x_train)}
        assert not train_ids & set(_identity(x)), "central_test contains training samples"


class TestCacheRoundTrip:
    def test_every_sample_returned_once_with_its_label(self, fake_dir):
        """All rows come back exactly once, label matches the label encoded in the image, and
        the writer encoded in the image is a writer of that silo (no cross-writer mixing)."""
        ds = _ds(fake_dir, test_fraction=0.3)
        seen = []
        for i in range(ds.n_silos):
            wid = str(ds._arrays.writer_ids[ds.silo_writers[i][0]])
            s = ds.silo(i)
            for x, y in [(s.x_train, s.y_train), (s.x_test, s.y_test)]:
                ids = _identity(x)
                assert {w for w, _ in ids} == {WRITER_NUM[wid]}, f"silo {i} ({wid}) has foreign rows"
                enc_label = np.rint(x[:, 0, 2, 0] * 255).astype(int)
                np.testing.assert_array_equal(y, enc_label, err_msg="label detached from its image")
                seen += ids
        expected = {(WRITER_NUM[w], j) for w, n in FAKE_SIZES.items() for j in range(n)}
        assert len(seen) == len(expected) and set(seen) == expected, "samples lost or duplicated"

    def test_cache_independent_of_input_row_order(self, tmp_path):
        a, b = tmp_path / "a", tmp_path / "b"
        images, labels, wids = _fake_arrays()
        femnist.write_cache(a, images, labels, wids)
        # same rows, writers interleaved differently, each writer's own row order unchanged
        shuffled_wids = wids[np.random.default_rng(1).permutation(len(wids))]
        p = np.empty(len(wids), dtype=int)
        for wid in FAKE_SIZES:
            p[shuffled_wids == wid] = np.flatnonzero(wids == wid)
        assert (p != np.arange(len(p))).any()
        femnist.write_cache(b, images[p], labels[p], wids[p])
        for f in ["images", "labels", "writer_offsets"]:
            np.testing.assert_array_equal(np.load(a / f"{f}.npy"), np.load(b / f"{f}.npy"), err_msg=f)

    def test_write_cache_rejects_bad_labels(self, tmp_path):
        images, labels, wids = _fake_arrays()
        labels = labels.copy()
        labels[0] = 62
        with pytest.raises(ValueError, match="labels"):
            femnist.write_cache(tmp_path, images, labels, wids)

    def test_parquet_roundtrip(self, tmp_path):
        """arrays_from_parquet reads the flwrlabs/femnist layout (PNG bytes in an image struct)."""
        pa = pytest.importorskip("pyarrow")
        pq = pytest.importorskip("pyarrow.parquet")
        Image = pytest.importorskip("PIL.Image")
        import io

        images, labels, wids = _fake_arrays()
        pngs = []
        for im in images:
            buf = io.BytesIO()
            Image.fromarray(im, mode="L").save(buf, format="PNG")
            pngs.append({"bytes": buf.getvalue(), "path": None})
        table = pa.table(
            {
                "image": pa.array(pngs, type=pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
                "writer_id": pa.array(wids.tolist()),
                "hsf_id": pa.array([0] * len(labels), type=pa.int64()),
                "character": pa.array(labels.tolist(), type=pa.int64()),
            }
        )
        pq.write_table(table, tmp_path / "x.parquet")
        gi, gl, gw = femnist.arrays_from_parquet(tmp_path / "x.parquet")
        np.testing.assert_array_equal(gi, images)
        np.testing.assert_array_equal(gl, labels)
        np.testing.assert_array_equal(gw, wids)


class TestSplit:
    @pytest.mark.parametrize("frac", [0.1, 0.2, 0.5])
    def test_disjoint_union_and_size(self, fake_dir, frac):
        ds = _ds(fake_dir, test_fraction=frac)
        counts = ds._arrays.counts
        for i in range(ds.n_silos):
            w = int(ds.silo_writers[i][0])
            tr, te = ds.silo_rows(i)
            assert not set(tr) & set(te), f"writer {w}: train/test overlap"
            start, stop = ds._arrays.offsets[w], ds._arrays.offsets[w + 1]
            assert sorted(np.concatenate([tr, te])) == list(range(start, stop)), f"writer {w}: rows lost"
            n = int(counts[w])
            expect = min(max(round(frac * n), 1), n - 1)
            assert len(te) == expect, f"writer {w} (n={n}): {len(te)} test rows, expected {expect}"

    def test_split_is_random_not_a_prefix(self, fake_dir):
        """The test split is a random subset, not the last/first rows of the writer."""
        ds = _ds(fake_dir, test_fraction=0.3)
        not_contiguous = 0
        for i in range(ds.n_silos):
            _, te = ds.silo_rows(i)
            if len(te) > 2 and te[-1] - te[0] + 1 != len(te):
                not_contiguous += 1
        assert not_contiguous >= 3, "test splits look like contiguous blocks: split not shuffled?"

    def test_zero_test_fraction(self, fake_dir):
        ds = _ds(fake_dir, test_fraction=0.0, min_samples_per_writer=1)
        assert all(len(ds.silo(i).x_test) == 0 for i in range(ds.n_silos))
        assert sum(ds.silo(i).n_train for i in range(ds.n_silos)) == sum(FAKE_SIZES.values())

    def test_min_samples_filters_writers(self, fake_dir):
        ds = _ds(fake_dir, min_samples_per_writer=10)
        kept = {str(ds._arrays.writer_ids[w]) for w in ds.writers}
        assert kept == {w for w, n in FAKE_SIZES.items() if n >= 10}


class TestGrouping:
    @pytest.mark.parametrize("n_silos", [1, 2, 3, 8])
    def test_partition_of_writers(self, fake_dir, n_silos):
        ds = _ds(fake_dir, n_silos=n_silos)
        groups = [_silo_writer_nums(ds, i) for i in range(n_silos)]
        flat = [w for g in groups for w in g]
        assert len(flat) == len(set(flat)), "a writer appears in more than one silo"
        assert set(flat) == set(WRITER_NUM.values()), "a writer was lost by grouping"
        sizes = [len(g) for g in groups]
        assert max(sizes) - min(sizes) <= 1, f"writer counts per silo unbalanced: {sizes}"
        total = sum(ds.silo(i).n_train + len(ds.silo(i).x_test) for i in range(n_silos))
        assert total == sum(FAKE_SIZES.values()), "sample count not conserved by grouping"

    def test_grouping_keeps_per_writer_split(self, fake_dir):
        """Grouping writers must not change any writer's train/test split."""
        a = _ds(fake_dir, seed=3)
        b = _ds(fake_dir, seed=3, n_silos=3)
        test_a = {t for i in range(a.n_silos) for t in _identity(a.silo(i).x_test)}
        test_b = {t for i in range(b.n_silos) for t in _identity(b.silo(i).x_test)}
        assert test_a == test_b

    def test_max_writers(self, fake_dir):
        ds = _ds(fake_dir, max_writers=4)
        assert ds.n_silos == 4 and len(set(int(w) for w in ds.writers)) == 4
        assert len(ds.central_test()[1]) == sum(len(ds.silo(i).y_test) for i in range(4))

    def test_bad_args(self, fake_dir):
        with pytest.raises(ValueError, match="n_silos"):
            _ds(fake_dir, n_silos=len(FAKE_SIZES) + 1)
        with pytest.raises(ValueError, match="max_writers"):
            _ds(fake_dir, max_writers=len(FAKE_SIZES) + 1)
        with pytest.raises(ValueError, match="min_samples_per_writer"):
            _ds(fake_dir, min_samples_per_writer=1)
        with pytest.raises(ValueError, match="test_fraction"):
            _ds(fake_dir, test_fraction=1.0)


class TestDeterminism:
    @pytest.mark.parametrize("kw", [{}, {"n_silos": 3}, {"max_writers": 5, "n_silos": 2}])
    def test_same_seed_same_data(self, fake_dir, kw):
        a, b = _ds(fake_dir, seed=7, **kw), _ds(fake_dir, seed=7, **kw)
        assert a.n_silos == b.n_silos
        for i in range(a.n_silos):
            for f in ["x_train", "y_train", "x_test", "y_test"]:
                np.testing.assert_array_equal(getattr(a.silo(i), f), getattr(b.silo(i), f), err_msg=f)

    def test_different_seed_different_split(self, fake_dir):
        """Control: seeds must matter, else the 'same seed' test above would pass trivially."""
        a, b = _ds(fake_dir, seed=0), _ds(fake_dir, seed=1)
        ta = {t for i in range(a.n_silos) for t in _identity(a.silo(i).x_test)}
        tb = {t for i in range(b.n_silos) for t in _identity(b.silo(i).x_test)}
        assert ta != tb, "seed does not affect the per-writer train/test split"

    def test_different_seed_different_grouping_and_subsample(self, fake_dir):
        groupings = {
            tuple(frozenset(_silo_writer_nums(_ds(fake_dir, seed=s, n_silos=3), i)) for i in range(3))
            for s in range(5)
        }
        assert len(groupings) > 1, "seed does not affect how writers are grouped"
        subsets = {tuple(_ds(fake_dir, seed=s, max_writers=3).writers) for s in range(5)}
        assert len(subsets) > 1, "seed does not affect writer subsampling"

    def test_split_independent_of_other_writers(self, fake_dir):
        """A writer kept under two different max_writers draws gets the same split."""
        for seed in range(4):
            full = _ds(fake_dir, seed=seed)
            full_test = {t for i in range(full.n_silos) for t in _identity(full.silo(i).x_test)}
            for m in [3, 5]:
                sub = _ds(fake_dir, seed=seed, max_writers=m)
                sub_test = {t for i in range(sub.n_silos) for t in _identity(sub.silo(i).x_test)}
                assert sub_test <= full_test, f"seed {seed}, max_writers {m}: a kept writer's split changed"


class TestErrors:
    def test_missing_data_names_the_script(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="get_femnist.py"):
            FemnistDataset(data_dir=tmp_path / "nope")

    def test_env_var(self, fake_dir, monkeypatch):
        monkeypatch.setenv("FEMNIST_DIR", str(fake_dir))
        assert FemnistDataset(min_samples_per_writer=2).n_silos == len(FAKE_SIZES)

    def test_script_is_idempotent(self, fake_dir, capsys):
        """With a complete cache present the script must not download anything."""
        import importlib.util
        from pathlib import Path

        path = Path(__file__).resolve().parents[1] / "scripts" / "get_femnist.py"
        spec = importlib.util.spec_from_file_location("get_femnist", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.requests = None  # any network call would raise AttributeError
        mod.main(["--out", str(fake_dir)])
        assert "nothing to do" in capsys.readouterr().out


# --------------------------------------------------------------------------- real data


def _run_expensive(config) -> bool:
    try:
        flag = config.getoption("--run-expensive")
    except ValueError:
        flag = False
    return bool(flag) or os.environ.get("RUN_EXPENSIVE") == "1"


@pytest.fixture(scope="module")
def real(request):
    if not _run_expensive(request.config):
        pytest.skip("expensive: pass --run-expensive or set RUN_EXPENSIVE=1")
    if not femnist.cache_present():
        pytest.skip(f"FEMNIST cache missing in {femnist.default_dir()}; run scripts/get_femnist.py")
    return femnist.load_cache()


@pytest.mark.expensive
class TestRealData:
    # flwrlabs/femnist dataset card: 814,277 samples, 62 classes. Writer count measured on the
    # pinned revision on 2026-12-08 (see parley/data/README.md); LEAF reports ~3,500 writers.
    N_SAMPLES = 814277
    N_WRITERS = 3597

    def test_counts(self, real):
        assert int(real.offsets[-1]) == self.N_SAMPLES == real.meta["n_samples"]
        assert real.n_writers == self.N_WRITERS, f"{real.n_writers} writers"
        assert (real.counts > 0).all()

    def test_all_62_classes(self, real):
        counts = np.bincount(np.asarray(real.labels), minlength=62)
        assert len(counts) == 62 and (counts > 0).all(), f"missing classes: {np.flatnonzero(counts == 0)}"

    def test_images_are_not_blank(self, real):
        sub = np.asarray(real.images[:: 997])
        assert sub.std(axis=(1, 2)).min() > 0, "some images are constant"

    def test_label_distribution_differs_by_writer(self, real):
        """Non-IID: mean total-variation distance between each writer's label histogram and the
        global one, against the same statistic after shuffling labels across writers (same writer
        sizes). The shuffled control is the IID baseline the real value must clearly exceed."""
        labels = np.asarray(real.labels).astype(np.int64)
        w = np.repeat(np.arange(real.n_writers), real.counts)

        def mean_tv(lab):
            h = np.zeros((real.n_writers, 62))
            np.add.at(h, (w, lab), 1)
            p = h / h.sum(1, keepdims=True)
            g = np.bincount(lab, minlength=62) / len(lab)
            return 0.5 * np.abs(p - g).sum(1).mean()

        def digit_dispersion(lab):
            """Variance of each writer's digit fraction / its binomial variance under IID (~1)."""
            f = np.bincount(w, weights=(lab < 10)) / real.counts
            p = (lab < 10).mean()
            return np.mean((f - p) ** 2 / (p * (1 - p) / real.counts))

        shuffled = np.random.default_rng(0).permutation(labels)
        tv_real, tv_iid = mean_tv(labels), mean_tv(shuffled)
        d_real, d_iid = digit_dispersion(labels), digit_dispersion(shuffled)
        print(f"mean TV(writer, global): real {tv_real:.3f}, shuffled {tv_iid:.3f}; "
              f"digit-fraction dispersion: real {d_real:.1f}, shuffled {d_iid:.2f}")
        # Measured 2026-12-08: TV 0.263 vs 0.195; dispersion 34.8 vs 1.00-1.03 over 5 shuffles.
        assert 0.9 < d_iid < 1.1, f"control broken: shuffled dispersion {d_iid:.2f}, expected ~1"
        assert d_real > 10, f"writers look IID: digit-fraction dispersion {d_real:.1f} (IID ~1)"
        assert tv_real > tv_iid + 0.05, f"writers look IID: TV real {tv_real:.3f} vs shuffled {tv_iid:.3f}"

    def test_full_dataset_loads(self, real):
        ds = FemnistDataset(min_samples_per_writer=2)
        n = sum(ds.silo(i).n_train + len(ds.silo(i).y_test) for i in range(ds.n_silos))
        assert n == int(real.counts[real.counts >= 2].sum())
        x, y = ds.central_test()
        assert x.dtype == np.float32 and 0 <= x.min() and x.max() <= 1 and y.max() < 62
