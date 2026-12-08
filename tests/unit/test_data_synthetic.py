"""Unit + numerical: synthetic datasets follow the protocol, are fixed (no per-epoch re-sampling),
have disjoint held-out splits, the stated labelling function, and real heterogeneity."""
import numpy as np
import pytest

from parley.data import batches, make_dataset
from parley.data.synthetic import FeSimple, Simple

import jax

DATASETS = {
    "simple": lambda **kw: Simple(n_silos=3, **kw),
    "fesimple": lambda **kw: FeSimple(n_silos=3, **kw),
}


@pytest.mark.parametrize("name", DATASETS)
def test_protocol(name):
    ds = DATASETS[name]()
    assert ds.n_silos == 3 and ds.task == "regression" and ds.n_outputs == 1
    for i in range(3):
        s = ds.silo(i)
        assert s.x_train.dtype == np.float32 and s.y_train.dtype == np.float32
        assert s.x_train.shape[1:] == ds.input_shape and s.y_train.shape == (s.n_train, 1)
        assert len(s.x_test) > 0 and s.y_test.shape == (len(s.x_test), 1)
    with pytest.raises(IndexError):
        ds.silo(3)


@pytest.mark.parametrize("name", DATASETS)
def test_deterministic_across_calls_and_instances(name):
    """Legacy FeSimple re-drew cluster centres and label noise from the per-epoch key."""
    a, b = DATASETS[name](seed=7), DATASETS[name](seed=7)
    for i in range(3):
        for f in ("x_train", "y_train", "x_test", "y_test"):
            assert np.array_equal(getattr(a.silo(i), f), getattr(a.silo(i), f))
            assert np.array_equal(getattr(a.silo(i), f), getattr(b.silo(i), f)), f"silo {i}.{f} not reproducible"
    c = DATASETS[name](seed=8)
    assert not np.array_equal(a.silo(0).x_train, c.silo(0).x_train), "seed must matter"


@pytest.mark.parametrize("name", DATASETS)
def test_held_out_disjoint_and_central_is_pooled_tests(name):
    ds = DATASETS[name]()
    for i in range(3):
        s = ds.silo(i)
        train_rows = {r.tobytes() for r in s.x_train}
        assert not any(r.tobytes() in train_rows for r in s.x_test), f"silo {i} test rows leak into train"
    xc, yc = ds.central_test()
    np.testing.assert_array_equal(xc, np.concatenate([ds.silo(i).x_test for i in range(3)]))
    np.testing.assert_array_equal(yc, np.concatenate([ds.silo(i).y_test for i in range(3)]))


def test_simple_labels_follow_formula():
    ds = Simple(n_silos=2)
    s = ds.silo(1)
    np.testing.assert_allclose(s.y_train[:, 0], (2 * s.x_train + 1).sum(axis=1), rtol=1e-5)


@pytest.mark.parametrize("target,g", [("linear", lambda x: x), ("sine", np.sin)])
def test_fesimple_labels_follow_formula(target, g):
    """y = sum_d (2 w_s g(x_d) + 1 + b_s), with silo-specific w_s, b_s (written out independently)."""
    ds = FeSimple(n_silos=3, target=target, label_shift=0.3, seed=1)
    for i in range(3):
        s = ds.silo(i)
        expect = (2 * ds.w[i] * g(s.x_train) + 1 + ds.b[i]).sum(axis=1)
        np.testing.assert_allclose(s.y_train[:, 0], expect, rtol=1e-4, atol=1e-4)
    assert len(set(np.round(ds.w, 6))) == 3, "label shift must differ across silos"


def test_fesimple_heterogeneity_controlled_by_alpha():
    """Small alpha -> silos see different clusters (different input means); huge alpha -> near IID."""
    def spread(alpha):
        ds = FeSimple(n_silos=4, alpha=alpha, min_size=400, max_size=400, seed=3)
        means = np.stack([ds.silo(i).x_train.mean(axis=0) for i in range(4)])
        return np.linalg.norm(means - means.mean(axis=0), axis=1).mean()
    hetero, iid = spread(0.05), spread(1e4)
    assert hetero > 5 * iid, f"alpha=0.05 spread {hetero:.3f} should dwarf alpha=1e4 spread {iid:.3f}"


def test_fesimple_sizes_unequal():
    ds = FeSimple(n_silos=4, seed=0)
    assert len({ds.silo(i).n_train for i in range(4)}) > 1


def test_batches_stay_within_fixed_silo_over_epochs():
    ds = FeSimple(n_silos=2, min_size=40, max_size=40, seed=0)
    s = ds.silo(0)
    rows = {r.tobytes() for r in s.x_train}
    it = batches(jax.random.PRNGKey(0), s.x_train, s.y_train, 8)
    for _ in range(3 * s.n_train // 8):
        x, _ = next(it)
        assert x.shape == (8, 4)
        assert all(r.tobytes() in rows for r in x), "a batch contained data that is not in the silo"


def test_make_dataset_sets_n_silos_and_rejects_unknown():
    assert make_dataset({"name": "fesimple", "n_silos": 99}, n_silos=3).n_silos == 3
    assert make_dataset({"name": "simple"}, n_silos=2).n_silos == 2
    with pytest.raises(ValueError):
        make_dataset({"name": "cifar"}, 2)
