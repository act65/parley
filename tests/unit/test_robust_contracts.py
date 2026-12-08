"""Unit: contracts every robust aggregator promises (R4) - registry and argument checks, pytree
support with the GLOBAL L2 norm, permutation invariance, identical inputs, jit, the weight
policy (weights ignored) and the centred-clipping state hook."""
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.flatten_util import ravel_pytree

from parley.aggregators import (
    AGGREGATORS,
    CENTER_KEY,
    CenteredClipping,
    aggregate_with_state,
    centered_clipping,
    geometric_median,
    krum,
    make_aggregator,
    mean,
    median,
    trimmed_mean,
    weighted_mean,
)

ROBUST = {
    "median": median,
    "trimmed_mean": functools.partial(trimmed_mean, trim=2),
    "krum": functools.partial(krum, f=2),
    "multi_krum": functools.partial(krum, f=2, m=3),
    "geometric_median": geometric_median,
    "centered_clipping": CenteredClipping(tau=0.5, n_iter=3),
}
ALL = {"mean": mean, "weighted_mean": weighted_mean, **ROBUST}


def _tree(rng, scale=1.0, shift=0.0):
    """Unequal leaves and a nested dict: a per-leaf implementation would differ from a global one."""
    return {
        "w": jnp.asarray(shift + scale * rng.normal(size=(3, 2)), jnp.float32),
        "b": {"c": jnp.asarray(shift + 5 * scale * rng.normal(size=4), jnp.float32)},
    }


def _updates(seed=0, n=8):
    rng = np.random.default_rng(seed)
    return [_tree(rng, shift=1.5) for _ in range(n)]


def _flat(t):
    return np.asarray(ravel_pytree(t)[0])


def test_registry_and_factories():
    assert set(AGGREGATORS) >= {"mean", "weighted_mean", "median", "trimmed_mean", "krum", "geometric_median",
                                "centered_clipping"}
    ups = _updates()
    np.testing.assert_allclose(_flat(make_aggregator("krum", f=2, m=3)(ups, None)), _flat(ROBUST["multi_krum"](ups)))
    cc = make_aggregator("centered_clipping", tau=0.5, n_iter=3)
    assert isinstance(cc, CenteredClipping) and cc.stateful
    np.testing.assert_allclose(_flat(cc(ups, None)), _flat(centered_clipping(ups, tau=0.5, n_iter=3)))


@pytest.mark.parametrize("call", [
    lambda u: trimmed_mean(u, trim=0.5),      # fraction must be < 0.5
    lambda u: trimmed_mean(u, trim=True),
    lambda u: trimmed_mean(u, trim=-1),
    lambda u: krum(u, f=-1),
    lambda u: krum(u, f=2, m=0),
    # too FEW updates (trim=4 at n=8, krum f=3 at n=8, m > n - f) falls back to the median:
    # tests/numerical/test_aggregator_fallback.py
    lambda u: centered_clipping(u, tau=0.0),
    lambda u: median([]),
])
def test_bad_arguments_raise(call):
    with pytest.raises(ValueError):
        call(_updates())


def test_trim_fraction_is_floor_of_fraction_times_n():
    ups = _updates(n=10)
    np.testing.assert_allclose(_flat(trimmed_mean(ups, trim=0.25)), _flat(trimmed_mean(ups, trim=2)), rtol=1e-6)
    np.testing.assert_allclose(_flat(trimmed_mean(ups, trim=0.0)), _flat(mean(ups)), rtol=1e-6)


@pytest.mark.parametrize("name", list(ALL))
def test_permutation_invariant(name):
    agg, ups = ALL[name], _updates(1)
    w = jnp.asarray(np.arange(1.0, 9.0))
    perm = np.random.default_rng(7).permutation(len(ups))
    a = agg(ups, w)
    b = agg([ups[i] for i in perm], w[perm])
    np.testing.assert_allclose(_flat(a), _flat(b), rtol=1e-5, atol=1e-6, err_msg=f"{name} depends on input order")


@pytest.mark.parametrize("name", list(ALL))
def test_identical_updates_give_that_update(name):
    """When all updates agree, every rule must return them (= their mean). Centred clipping
    reaches it from centre 0 in ceil(|u| / tau) iterations; 3 * 0.5 > |u| is arranged here."""
    u = _tree(np.random.default_rng(2), scale=0.1)
    assert np.linalg.norm(_flat(u)) < 1.5
    out = ALL[name]([u] * 8, jnp.ones(8))
    np.testing.assert_allclose(_flat(out), _flat(u), rtol=1e-5, atol=1e-6, err_msg=name)


@pytest.mark.parametrize("name", list(ROBUST))
def test_pytree_aggregate_equals_flat_aggregate(name):
    """Distance-based rules must use the global L2 norm over the whole flattened pytree, not a
    norm per leaf (a per-leaf Krum / Weiszfeld / clipping gives a different answer here)."""
    agg, ups = ROBUST[name], _updates(3)
    tree_out = agg(ups, None)
    flat_out = agg([jnp.asarray(_flat(u)) for u in ups], None)
    np.testing.assert_allclose(_flat(tree_out), np.asarray(flat_out), rtol=1e-5, atol=1e-6)
    assert jax.tree.structure(tree_out) == jax.tree.structure(ups[0])


def test_per_leaf_clipping_would_differ_on_this_fixture():
    """Control for the test above: clipping each leaf separately gives a different answer."""
    ups = _updates(3)
    glob = _flat(centered_clipping(ups, tau=0.5))
    per_leaf = np.concatenate([
        _flat(centered_clipping([u["b"]["c"] for u in ups], tau=0.5)),
        _flat(centered_clipping([u["w"] for u in ups], tau=0.5)),
    ])
    assert not np.allclose(glob, per_leaf, atol=1e-3)


@pytest.mark.parametrize("name", list(ROBUST))
def test_jit_matches_eager(name):
    agg, ups = ROBUST[name], _updates(4)
    jitted = jax.jit(lambda u: agg(u, None))(ups)
    np.testing.assert_allclose(_flat(jitted), _flat(agg(ups, None)), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("name", list(ROBUST))
def test_robust_rules_ignore_weights(name):
    """Policy: reported n_samples are attacker-controlled, so robust rules ignore them."""
    agg, ups = ROBUST[name], _updates(5)
    lie = jnp.asarray([1.0] * 7 + [1e9])
    np.testing.assert_array_equal(_flat(agg(ups, lie)), _flat(agg(ups, None)), err_msg=name)


# ---- centred clipping: formula and state -----------------------------------------------------

def test_centered_clipping_matches_numpy_loop():
    ups, tau, n_iter = _updates(6), 0.7, 4
    x = np.stack([_flat(u) for u in ups]).astype(np.float64)
    c = _flat(_tree(np.random.default_rng(9)))
    v = c.astype(np.float64)
    for _ in range(n_iter):
        acc = np.zeros_like(v)
        for xi in x:
            z = xi - v
            acc += z * min(1.0, tau / np.linalg.norm(z))
        v = v + acc / len(x)
    out = _flat(centered_clipping(ups, tau=tau, n_iter=n_iter, center=_tree(np.random.default_rng(9))))
    np.testing.assert_allclose(out, v, rtol=1e-5, atol=1e-5)


def test_centered_clipping_huge_tau_is_the_mean():
    ups = _updates(7)
    out = centered_clipping(ups, tau=1e9, center=_tree(np.random.default_rng(1)))
    np.testing.assert_allclose(_flat(out), _flat(mean(ups)), rtol=1e-5, atol=1e-5)


def test_aggregate_with_state_threads_the_centre_through_extras():
    ups1, ups2 = _updates(8), _updates(9)
    cc = CenteredClipping(tau=0.3, n_iter=2)
    out1, ex1 = aggregate_with_state(cc, ups1, None, {"gossip": 1})
    assert ex1["gossip"] == 1, "other extensions' extras must be kept"
    np.testing.assert_allclose(_flat(out1), _flat(cc(ups1, None, center=None)))
    np.testing.assert_allclose(_flat(ex1[CENTER_KEY]), _flat(out1))
    out2, ex2 = aggregate_with_state(cc, ups2, None, ex1)
    np.testing.assert_allclose(_flat(out2), _flat(cc(ups2, None, center=out1)), err_msg="centre not the previous aggregate")
    assert not np.allclose(_flat(out2), _flat(cc(ups2, None, center=None)), atol=1e-4), "fixture: centre must matter"
    # stateless aggregators leave extras alone
    out, ex = aggregate_with_state(median, ups1, None, None)
    assert ex is None
    with pytest.raises(TypeError):
        aggregate_with_state(cc, ups1, None, extras=jnp.zeros(3))
