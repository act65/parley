"""Numerical: the Gaussian mechanism and its accountant.

Claims and oracles
  C1 clipping bounds the GLOBAL L2 norm by C, keeps direction, leaves small updates unchanged
     (control: per-leaf / per-element clipping, the legacy bug, fails the global bound)
  C2 noise is added AFTER clipping with std sigma*C (Monte Carlo, 5 se)
  C3 RDP of the Gaussian mechanism is alpha*Delta^2/(2 s^2)  (oracle: numerical quadrature of the
     Renyi divergence between N(0, s^2) and N(Delta, s^2))
  C4 the accountant matches the closed-form continuous minimum
  C5 the reported (eps, delta) is a VALID bound: the exact privacy profile of the composed Gaussian
     mechanism (Balle & Wang 2018, Thm 8; T-fold composition = one Gaussian with mu = sqrt(T)/z)
     at eps_rdp is <= delta; and not absurdly loose
  C6 sensitivity convention: 2C (any change to the node's data) == noise multiplier halved
"""
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from parley.privacy import (
    clip_by_global_norm,
    epsilon,
    epsilon_closed_form,
    gaussian_mechanism,
    global_l2_norm,
    rdp_gaussian,
)


def _tree(rng, scale=1.0):
    return {"a": jnp.asarray(scale * rng.normal(size=(30, 20)), jnp.float32),
            "b": {"c": jnp.asarray(scale * rng.normal(size=50), jnp.float32)}}


def _flat(t):
    return np.concatenate([np.ravel(x) for x in jax.tree.leaves(t)])


def test_clip_bounds_global_norm_and_keeps_direction():
    rng = np.random.default_rng(0)
    t = _tree(rng, scale=3.0)
    c, norm = clip_by_global_norm(t, 1.0)
    assert float(norm) == pytest.approx(np.linalg.norm(_flat(t)), rel=1e-5)
    assert np.linalg.norm(_flat(c)) == pytest.approx(1.0, rel=1e-5)
    cos = _flat(c) @ _flat(t) / (np.linalg.norm(_flat(c)) * np.linalg.norm(_flat(t)))
    assert cos == pytest.approx(1.0, abs=1e-6)
    small = _tree(rng, scale=1e-4)
    np.testing.assert_array_equal(_flat(clip_by_global_norm(small, 1.0)[0]), _flat(small))


def test_control_per_leaf_clipping_violates_global_bound():
    """Each leaf below C, total above C: per-leaf clipping would pass it through unclipped."""
    t = {"a": jnp.full((4,), 0.4), "b": jnp.full((4,), 0.4)}  # each leaf norm 0.8, total 1.13
    per_leaf = {k: v * min(1.0, 1.0 / float(jnp.linalg.norm(v))) for k, v in t.items()}
    assert float(global_l2_norm(per_leaf)) > 1.0
    assert float(global_l2_norm(clip_by_global_norm(t, 1.0)[0])) == pytest.approx(1.0, rel=1e-6)


@pytest.mark.parametrize("C,sigma", [(1.0, 1.0), (0.1, 3.0)])
def test_noise_after_clip_has_claimed_std(C, sigma):
    rng = np.random.default_rng(1)
    u = _tree(rng, scale=10.0)  # norm >> C, so clipping is active
    out = gaussian_mechanism(jax.random.PRNGKey(0), u, C, sigma)
    noise = _flat(out) - _flat(clip_by_global_norm(u, C)[0])
    n = noise.size
    se = sigma * C / math.sqrt(2 * n)
    assert abs(noise.std() - sigma * C) < 5 * se, f"noise std {noise.std():.4f}, claimed {sigma * C}"
    assert abs(noise.mean()) < 5 * sigma * C / math.sqrt(n)
    # noise-before-clip (legacy order) would give norm <= C; ours is ~ C*sqrt(1 + n sigma^2)
    assert np.linalg.norm(_flat(out)) > 0.5 * C * math.sqrt(n) * sigma


def test_noise_fresh_per_key_and_deterministic_per_key():
    u = _tree(np.random.default_rng(2))
    a = gaussian_mechanism(jax.random.PRNGKey(0), u, 1.0, 1.0)
    b = gaussian_mechanism(jax.random.PRNGKey(0), u, 1.0, 1.0)
    c = gaussian_mechanism(jax.random.PRNGKey(1), u, 1.0, 1.0)
    assert np.array_equal(_flat(a), _flat(b)) and not np.allclose(_flat(a), _flat(c))
    leaves = jax.tree.leaves(gaussian_mechanism(jax.random.PRNGKey(3), {"x": jnp.zeros(1000), "y": jnp.zeros(1000)}, 1.0, 1.0))
    assert abs(np.corrcoef(leaves[0], leaves[1])[0, 1]) < 0.15, "leaves must get independent noise"


@pytest.mark.parametrize("alpha,s,Delta", [(2.0, 1.0, 1.0), (5.0, 2.0, 1.5), (1.5, 0.7, 0.3)])
def test_rdp_formula_against_quadrature(alpha, s, Delta):
    x = np.linspace(-40 * s, 40 * s + Delta, 400_001)
    logp = -(x**2) / (2 * s**2) - math.log(s * math.sqrt(2 * math.pi))
    logq = -((x - Delta) ** 2) / (2 * s**2) - math.log(s * math.sqrt(2 * math.pi))
    integrand = np.exp(alpha * logp + (1 - alpha) * logq)
    integral = float(np.sum((integrand[1:] + integrand[:-1]) / 2 * np.diff(x)))
    renyi = math.log(integral) / (alpha - 1)
    assert float(rdp_gaussian(alpha, s / Delta)) == pytest.approx(renyi, rel=1e-6)


@pytest.mark.parametrize("z,T,delta", [(1.0, 1, 1e-5), (2.0, 10, 1e-5), (5.0, 100, 1e-6), (0.8, 50, 1e-3)])
def test_accountant_matches_closed_form(z, T, delta):
    eps, alpha = epsilon(z, T, delta, sensitivity=1.0)
    cf = epsilon_closed_form(z, T, delta)
    assert eps >= cf - 1e-9, "a grid cannot beat the continuous minimum"
    assert eps == pytest.approx(cf, rel=1e-3)
    assert alpha == pytest.approx(1 + z * math.sqrt(2 * math.log(1 / delta) / T), rel=0.02)


def _phi(x):
    return 0.5 * math.erfc(-x / math.sqrt(2))


def _exact_delta(eps, mu):
    """Privacy profile of a Gaussian mechanism with sensitivity/std = mu (Balle & Wang 2018)."""
    return _phi(-eps / mu + mu / 2) - math.exp(eps) * _phi(-eps / mu - mu / 2)


def _exact_eps(delta, mu, hi):
    lo = 0.0
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if _exact_delta(mid, mu) > delta else (lo, mid)
    return hi


@pytest.mark.parametrize("z,T,delta", [(1.0, 1, 1e-5), (2.0, 10, 1e-5), (4.0, 100, 1e-5), (10.0, 1000, 1e-6)])
def test_reported_epsilon_is_a_valid_and_reasonably_tight_bound(z, T, delta):
    eps, _ = epsilon(z, T, delta, sensitivity=1.0)
    mu = math.sqrt(T) / z
    assert _exact_delta(eps, mu) <= delta, "RDP epsilon is not a valid (eps, delta) bound"
    exact = _exact_eps(delta, mu, hi=eps)  # delta(eps) is decreasing; eps is a valid bracket
    assert exact <= eps <= 2.0 * exact, f"RDP eps {eps:.3f} vs exact {exact:.3f}"


def test_sensitivity_convention_and_monotonicity():
    e2, _ = epsilon(2.0, 10, 1e-5)  # default sensitivity 2C
    e1, _ = epsilon(1.0, 10, 1e-5, sensitivity=1.0)
    assert e2 == pytest.approx(e1, rel=1e-9)
    assert epsilon(1.0, 20, 1e-5)[0] > epsilon(1.0, 10, 1e-5)[0], "more releases must cost more"
    assert epsilon(2.0, 10, 1e-5)[0] < epsilon(1.0, 10, 1e-5)[0], "more noise must cost less"
    assert epsilon(1.0, 0, 1e-5)[0] == 0.0 and math.isinf(epsilon(0.0, 1, 1e-5)[0])
