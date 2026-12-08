"""Unit + numerical: each attack does what it claims (R4), on a pytree payload with unequal leaves
and non-zero honest means."""
import statistics

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.flatten_util import ravel_pytree

from parley.attacks import (
    ATTACKS,
    Attack,
    AttackContext,
    alie_z,
    identity,
    is_omniscient,
    make_attack,
    reported_n_samples,
)


def _tree(rng, shift=0.0, scale=1.0):
    return {"w": jnp.asarray(shift + scale * rng.normal(size=(30, 20)), jnp.float32),
            "b": {"c": jnp.asarray(-shift + 3 * scale * rng.normal(size=7), jnp.float32)}}


def _flat(t):
    return np.asarray(ravel_pytree(t)[0], np.float64)


def _ctx(honest=None, n_byzantine=0, n_samples=50):
    return AttackContext(node_id=3, round=0, kind="delta", n_samples=n_samples, out_neighbours=(0,),
                         honest=honest, n_byzantine=n_byzantine)


KEY = jax.random.PRNGKey(0)


def test_registry():
    assert set(ATTACKS) >= {"none", "sign_flip", "scaling", "gaussian", "alie", "ipm"}
    with pytest.raises(ValueError):
        make_attack("gaslighting")
    assert make_attack("none") is identity


@pytest.mark.parametrize("name,kw,factor", [("sign_flip", {}, -1.0), ("sign_flip", {"scale": 3.0}, -3.0),
                                            ("scaling", {}, 10.0), ("scaling", {"factor": -0.5}, -0.5)])
def test_sign_flip_and_scaling_are_exact_multiples(name, kw, factor):
    u = _tree(np.random.default_rng(0), shift=0.7)
    out = make_attack(name, **kw)(KEY, u, _ctx())
    np.testing.assert_allclose(_flat(out), factor * _flat(u), rtol=1e-6)
    assert jax.tree.structure(out) == jax.tree.structure(u)


def test_gaussian_replaces_payload_with_iid_noise_of_stated_std():
    std = 2.5
    atk = make_attack("gaussian", std=std)
    u1, u2 = _tree(np.random.default_rng(1), shift=5.0), _tree(np.random.default_rng(2))
    a = _flat(atk(KEY, u1, _ctx()))
    np.testing.assert_array_equal(a, _flat(atk(KEY, u2, _ctx())), err_msg="replacement noise must not depend on the payload")
    n = a.size
    assert abs(a.mean()) < 5 * std / np.sqrt(n), f"noise mean {a.mean():.3f}"
    assert abs(a.std() - std) < 5 * std / np.sqrt(2 * n), f"noise std {a.std():.3f} vs {std}"
    b = _flat(atk(jax.random.PRNGKey(1), u1, _ctx()))
    assert abs(np.corrcoef(a, b)[0, 1]) < 5 / np.sqrt(n), "different keys must give fresh noise"


def test_gaussian_draws_each_leaf_independently():
    """Reusing one key per leaf would send identical noise in leaves of the same shape."""
    u = {"a": jnp.zeros((50,)), "b": jnp.zeros((50,))}
    out = make_attack("gaussian")(KEY, u, _ctx())
    assert abs(np.corrcoef(np.asarray(out["a"]), np.asarray(out["b"]))[0, 1]) < 0.7


def test_gaussian_additive_adds_the_same_noise():
    atk_add, atk_rep = make_attack("gaussian", std=0.3, additive=True), make_attack("gaussian", std=0.3)
    u = _tree(np.random.default_rng(3), shift=1.0)
    np.testing.assert_allclose(_flat(atk_add(KEY, u, _ctx())) - _flat(u), _flat(atk_rep(KEY, u, _ctx())), atol=1e-5)


def _honest(k=7, seed=4):
    rng = np.random.default_rng(seed)
    return tuple(_tree(rng, shift=1.0, scale=0.5) for _ in range(k))


def test_alie_is_mean_minus_z_std_per_coordinate():
    honest = _honest()
    h = np.stack([_flat(t) for t in honest])
    mu, sd = h.mean(0), h.std(0)  # population std, as in the module docstring
    z = 1.3
    out = _flat(make_attack("alie", z=z)(KEY, _tree(np.random.default_rng(9)), _ctx(honest)))
    np.testing.assert_allclose(out, mu - z * sd, rtol=1e-5, atol=1e-5)
    assert np.all(np.abs(out - mu) <= z * sd + 1e-5), "ALIE left the z-std band around the honest mean"
    # and it is not trivially the mean: it sits at the edge of the band on every coordinate
    assert np.all(out < mu - 0.99 * z * sd + 1e-6)


def test_alie_default_z_is_baruch_z_max():
    """s = floor(n/2 + 1) - f; z = Phi^-1((n - s)/n). Values: Phi^-1(0.5)=0, Phi^-1(0.6)=0.2533,
    Phi^-1(0.7)=0.5244 (normal tables)."""
    assert alie_z(10, 1) == pytest.approx(0.0, abs=1e-9)
    assert alie_z(10, 2) == pytest.approx(0.2533, abs=1e-4)
    assert alie_z(10, 3) == pytest.approx(0.5244, abs=1e-4)
    assert alie_z(50, 12) == pytest.approx(statistics.NormalDist().inv_cdf(36 / 50), abs=1e-9)
    honest = _honest(8)
    h = np.stack([_flat(t) for t in honest])
    out = _flat(make_attack("alie")(KEY, honest[0], _ctx(honest, n_byzantine=2)))
    np.testing.assert_allclose(out, h.mean(0) - alie_z(10, 2) * h.std(0), rtol=1e-5, atol=1e-5)


def test_ipm_is_negative_inner_product_with_honest_mean():
    honest = _honest()
    mu = np.stack([_flat(t) for t in honest]).mean(0)
    for eps in (0.1, 4.0):
        out = _flat(make_attack("ipm", eps=eps)(KEY, honest[0], _ctx(honest)))
        np.testing.assert_allclose(out, -eps * mu, rtol=1e-5, atol=1e-6)
        assert out @ mu == pytest.approx(-eps * mu @ mu, rel=1e-4) and out @ mu < 0


@pytest.mark.parametrize("name", ["alie", "ipm"])
def test_omniscient_attacks_refuse_without_honest_payloads(name):
    atk = make_attack(name)
    assert is_omniscient(atk)
    with pytest.raises(ValueError, match="simulator"):
        atk(KEY, _honest()[0], _ctx(honest=None))
    assert not is_omniscient(make_attack("sign_flip")) and not is_omniscient(identity)


def test_report_n_samples_is_a_reserved_kwarg_for_every_attack():
    u = _tree(np.random.default_rng(5))
    assert reported_n_samples(make_attack("sign_flip"), _ctx(n_samples=50)) == 50.0
    lie = make_attack("sign_flip", report_n_samples=1e6)
    assert isinstance(lie, Attack) and reported_n_samples(lie, _ctx(n_samples=50)) == 1e6
    np.testing.assert_allclose(_flat(lie(KEY, u, _ctx())), -_flat(u))
    only_lie = make_attack("none", report_n_samples=1e6)
    np.testing.assert_array_equal(_flat(only_lie(KEY, u, _ctx())), _flat(u))
    assert reported_n_samples(only_lie, _ctx()) == 1e6
    assert is_omniscient(make_attack("alie", z=1.0, report_n_samples=5.0))
    with pytest.raises(ValueError):
        make_attack("none", report_n_samples=-1.0)
