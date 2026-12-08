"""Unit + numerical: aggregators against numpy on a pytree with unequal weights."""
import jax.numpy as jnp
import numpy as np
import pytest

from parley.aggregators import AGGREGATORS, make_aggregator, mean, weighted_mean


def _updates(rng, k=3):
    return [{"a": jnp.asarray(rng.normal(size=(2, 3)), jnp.float32), "b": {"c": jnp.asarray(rng.normal(size=4), jnp.float32)}}
            for _ in range(k)]


def test_weighted_mean_matches_numpy_on_pytree():
    rng = np.random.default_rng(0)
    ups = _updates(rng)
    w = np.array([1.0, 5.0, 14.0])
    out = weighted_mean(ups, jnp.asarray(w))
    for path in (("a",), ("b", "c")):
        get = (lambda t: t[path[0]]) if len(path) == 1 else (lambda t: t[path[0]][path[1]])
        expect = sum(wi * np.asarray(get(u)) for wi, u in zip(w, ups)) / w.sum()
        np.testing.assert_allclose(get(out), expect, rtol=1e-6, err_msg=f"weighted mean wrong at {path}")
    # discriminating: the unweighted mean is clearly different on this fixture
    assert not np.allclose(out["a"], mean(ups)["a"], atol=1e-3)


def test_weights_need_not_be_normalised():
    ups = _updates(np.random.default_rng(1))
    a = weighted_mean(ups, jnp.array([1.0, 2.0, 3.0]))
    b = weighted_mean(ups, jnp.array([10.0, 20.0, 30.0]))
    np.testing.assert_allclose(a["a"], b["a"], rtol=1e-6)


def test_none_weights_is_mean_and_mean_ignores_weights():
    ups = _updates(np.random.default_rng(2))
    np.testing.assert_allclose(weighted_mean(ups, None)["a"], np.mean([u["a"] for u in ups], axis=0), rtol=1e-6)
    np.testing.assert_allclose(mean(ups, jnp.array([1.0, 0.0, 0.0]))["a"], mean(ups)["a"])


@pytest.mark.parametrize("w", [[1.0, -1.0, 1.0], [0.0, 0.0, 0.0], [1.0, 1.0]])
def test_bad_weights_raise(w):
    with pytest.raises(ValueError):
        weighted_mean(_updates(np.random.default_rng(3)), jnp.asarray(w))


def test_empty_raises_and_registry():
    with pytest.raises(ValueError):
        mean([])
    assert set(AGGREGATORS) >= {"mean", "weighted_mean"}
    with pytest.raises(ValueError):
        make_aggregator("median-of-dreams")
