"""Numerical: robust aggregators against independent references and against their stated
breakdown points (R4).

Fixture for the robustness claims: n = 11 updates in R^10 (as a two-leaf pytree), the honest ones
~ N(1.5, 1) (non-zero mean, so "output near 0" cannot pass by accident), k adversarial outliers
of magnitude M in {1e2, 1e4, 1e6}. Within the breakdown point the output must stay within a
bound that does not depend on M; plain mean (the control that must fail) moves by ~ k M / n.
Beyond the breakdown point, with the outliers clustered (the worst case), each rule must follow
them - showing the stated breakdown point is where the rule really breaks, not a loose bound.
"""
import functools
import itertools

import jax.numpy as jnp
import numpy as np
import pytest
from jax.flatten_util import ravel_pytree

from parley.aggregators import (
    centered_clipping,
    geometric_median,
    krum,
    krum_scores,
    mean,
    median,
    trimmed_mean,
    weighted_mean,
)

N, D = 11, 10
MAGNITUDES = (1e2, 1e4, 1e6)


def _to_tree(v):
    """R^10 -> a two-leaf pytree; ``_flat(_to_tree(v)) == v`` (ravel_pytree orders dict keys)."""
    v = jnp.asarray(v, jnp.float32)
    return {"b": v[:4], "w": v[4:].reshape(3, 2)}


def _flat(t):
    return np.asarray(ravel_pytree(t)[0], np.float64)


def _honest(n_honest, seed=0):
    return np.random.default_rng(seed).normal(1.5, 1.0, size=(n_honest, D))


def _outliers(k, M, kind, seed=1):
    rng = np.random.default_rng(seed)
    if kind == "clustered":  # all at the same far point: the worst case for every rule here
        u = rng.normal(size=D)
        return np.tile(M * u / np.linalg.norm(u), (k, 1))
    # "arbitrary": different directions and magnitudes up to M
    dirs = rng.normal(size=(k, D))
    return M * rng.uniform(0.1, 1.0, size=(k, 1)) * dirs / np.linalg.norm(dirs, axis=1, keepdims=True)


def _mix(honest, outliers, seed=2):
    x = np.concatenate([honest, outliers])
    x = x[np.random.default_rng(seed).permutation(len(x))]  # outliers are not at the end
    return [_to_tree(r) for r in x]


def _gm_bound(n, k, R):
    """Minsker (2015), Lemma 2.1: if at most alpha n points lie farther than R from z (alpha < 1/2),
    then |GM - z| <= C_alpha R, C_alpha = (1 - alpha) / sqrt(1 - 2 alpha). Here z = honest mean."""
    a = k / n
    return (1 - a) / np.sqrt(1 - 2 * a) * R


def _cc_bound(n, k, R, tau):
    """Fixed point v of centred clipping, sum_i clip_tau(x_i - v) = 0, with k < n/2 outliers and the
    honest points within R of mu. If |v - mu| = delta > R + tau, each honest term has norm tau and
    a component >= tau (delta - R) / (delta + R) towards mu; outliers pull <= tau each. Balance:
    (n - k)(delta - R) <= k (delta + R), so delta <= max(R + tau, n R / (n - 2k)). (Derived here.)"""
    return max(R + tau, n * R / (n - 2 * k))


RULES = {
    #  name: (aggregator, largest k it must survive, smallest clustered k that breaks it)
    "median": (median, 5, 6),
    "trimmed_mean_b3": (functools.partial(trimmed_mean, trim=3), 3, 4),
    "krum_f4": (functools.partial(krum, f=4), 4, 6),          # breaks once k >= n - f - 1 collude
    "multi_krum_f4_m3": (functools.partial(krum, f=4, m=3), 4, 6),
    "geometric_median": (geometric_median, 5, 6),
}


def _within_bound(name, out, honest):
    """The tightest bound each rule promises (independent of M)."""
    mu = honest.mean(0)
    R = np.max(np.linalg.norm(honest - mu, axis=1))
    if name in ("median", "trimmed_mean_b3"):  # every coordinate inside the honest range
        lo, hi = honest.min(0) - 1e-5, honest.max(0) + 1e-5
        return bool(np.all((out >= lo) & (out <= hi))), "coordinate outside the honest range"
    if name == "krum_f4":  # exactly one of the honest updates
        return bool(np.min(np.abs(honest - out).max(axis=1)) < 1e-5), "Krum did not return an honest update"
    if name == "multi_krum_f4_m3":  # mean of m honest updates: inside their hull
        return bool(np.linalg.norm(out - mu) <= R + 1e-4), "Multi-Krum left the honest ball"
    k = N - len(honest)
    return bool(np.linalg.norm(out - mu) <= _gm_bound(N, k, R)), "geometric median beyond its bound"


@pytest.mark.parametrize("kind", ["clustered", "arbitrary"])
@pytest.mark.parametrize("name", list(RULES))
def test_bounded_within_breakdown_point_while_mean_diverges(name, kind):
    agg, k, _ = RULES[name]
    honest = _honest(N - k)
    for M in MAGNITUDES:
        ups = _mix(honest, _outliers(k, M, kind))
        out = _flat(agg(ups, None))
        ok, why = _within_bound(name, out, honest)
        assert ok, f"{name}, k={k} {kind} outliers at M={M:g}: {why}; |out - honest mean| = {np.linalg.norm(out - honest.mean(0)):.3g}"
    # control that must fail: the plain mean follows a single outlier
    for M in MAGNITUDES:
        ups = _mix(_honest(N - 1), _outliers(1, M, "clustered"))
        dev = np.linalg.norm(_flat(mean(ups)) - _honest(N - 1).mean(0))
        assert dev > 0.5 * M / N, f"control: mean moved only {dev:.3g} for one outlier at M={M:g}"


@pytest.mark.parametrize("name", list(RULES))
def test_breaks_just_beyond_breakdown_point(name):
    """k clustered outliers one past the stated limit: the output grows with M (~ M / (n - 2b)
    for the trimmed mean, ~ M for the others)."""
    agg, _, k_break = RULES[name]
    honest = _honest(N - k_break)
    devs = [np.linalg.norm(_flat(agg(_mix(honest, _outliers(k_break, M, "clustered")), None)) - honest.mean(0))
            for M in MAGNITUDES]
    assert devs[-1] > 0.1 * MAGNITUDES[-1] and devs[-1] > 100 * devs[0], (
        f"{name} with k={k_break} clustered outliers should follow them; |out - honest mean| = {devs}")


def test_krum_survives_k_between_f_and_n_minus_f_minus_2():
    """Krum's guarantee is for k <= f; with clustered outliers it actually holds until
    k = n - f - 2 (here 5) and breaks at n - f - 1 (6; tested above). Records where it breaks."""
    honest = _honest(N - 5)
    out = _flat(krum(_mix(honest, _outliers(5, 1e6, "clustered")), None, f=4))
    assert np.min(np.abs(honest - out).max(axis=1)) < 1e-5


# ---- centred clipping: bounded by construction, breakdown 1/2 at the fixed point -------------

@pytest.mark.parametrize("kind", ["clustered", "arbitrary"])
def test_centered_clipping_bounded_and_independent_of_outlier_magnitude(kind):
    """k = 5 < n/2 outliers, many iterations from centre 0: once outliers are clipped, their pull
    is tau each whatever M is, so the output is the same for M = 1e2 .. 1e6 and stays near the
    honest cluster; and |out - centre| <= n_iter * tau always."""
    k, tau, n_iter = 5, 0.5, 200
    honest = _honest(N - k)
    outs = []
    for M in MAGNITUDES:
        out = _flat(centered_clipping(_mix(honest, _outliers(k, M, kind)), tau=tau, n_iter=n_iter))
        assert np.linalg.norm(out) <= n_iter * tau + 1e-3
        outs.append(out)
    mu = honest.mean(0)
    R = np.max(np.linalg.norm(honest - mu, axis=1))
    for out in outs:
        assert np.linalg.norm(out - mu) <= _cc_bound(N, k, R, tau), f"|out - honest mean| = {np.linalg.norm(out - mu):.3g}"
    np.testing.assert_allclose(outs[-1], outs[1], atol=1e-2, err_msg="output depends on outlier magnitude")


def test_centered_clipping_one_step_moves_at_most_tau_for_any_inputs():
    x = _mix(_honest(3), _outliers(8, 1e6, "arbitrary"))
    c = _to_tree(np.full(D, 3.0))
    out = _flat(centered_clipping(x, tau=0.25, n_iter=1, center=c))
    assert np.linalg.norm(out - _flat(c)) <= 0.25 + 1e-5


def test_centered_clipping_drifts_to_a_majority_of_outliers():
    """Beyond 1/2 the fixed-point iteration walks to the outliers at ~ (2k - n) tau / n per step:
    the distance grows linearly with n_iter (the rule's breakdown is in iterations/rounds, not M)."""
    k, tau = 6, 0.5
    ups = _mix(_honest(N - k), _outliers(k, 1e6, "clustered"))
    mu = _honest(N - k).mean(0)
    d1 = np.linalg.norm(_flat(centered_clipping(ups, tau=tau, n_iter=1000)) - mu)
    d4 = np.linalg.norm(_flat(centered_clipping(ups, tau=tau, n_iter=4000)) - mu)
    rate = (2 * k - N) * tau / N  # asymptotic: honest pulls become antiparallel far from the cluster
    assert d4 - d1 == pytest.approx(3000 * rate, rel=0.1), f"drift {d4 - d1:.3g} vs {3000 * rate:.3g}"


# ---- independent references -------------------------------------------------------------------

def test_median_matches_numpy_even_and_odd():
    for n in (6, 7):
        x = np.random.default_rng(n).normal(size=(n, D))
        np.testing.assert_allclose(_flat(median([_to_tree(r) for r in x], None)), np.median(x, axis=0), rtol=1e-6)


@pytest.mark.parametrize("n,b", [(7, 1), (10, 3), (11, 0), (9, 4)])
def test_trimmed_mean_matches_reference(n, b):
    """Reference: per coordinate, repeatedly delete the current max and min (no sorting)."""
    x = np.random.default_rng(n * 10 + b).standard_t(df=2, size=(n, D))  # heavy tails: trimming matters
    expect = np.empty(D)
    for j in range(D):
        col = list(x[:, j])
        for _ in range(b):
            col.remove(max(col))
            col.remove(min(col))
        expect[j] = sum(col) / len(col)
    out = _flat(trimmed_mean([_to_tree(r) for r in x], None, trim=b))
    np.testing.assert_allclose(out, expect, rtol=1e-5, atol=1e-6)
    if b > 0:
        assert not np.allclose(out, x.mean(0), atol=1e-3), "fixture: trimming must change the answer"


def _krum_reference(x, f, m):
    """Brute force from the definition (python loops, no sorting of a distance matrix)."""
    n = len(x)
    scores = []
    for i in range(n):
        d = sorted(float(np.sum((x[i] - x[j]) ** 2)) for j in range(n) if j != i)
        scores.append(sum(d[: n - f - 2]))
    order = sorted(range(n), key=lambda i: (scores[i], i))
    return x[order[:m]].mean(0), scores


@pytest.mark.parametrize("f,m", [(1, 1), (2, 1), (2, 3), (3, 5)])
def test_krum_matches_bruteforce(f, m):
    x = np.random.default_rng(f * 7 + m).normal(size=(9, D)) * np.linspace(0.5, 3, 9)[:, None]
    expect, scores = _krum_reference(x, f, m)
    np.testing.assert_allclose(np.asarray(krum_scores(jnp.asarray(x, jnp.float32), f)), scores, rtol=1e-4)
    np.testing.assert_allclose(_flat(krum([_to_tree(r) for r in x], None, f=f, m=m)), expect, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("byz", ["far", "near_cluster", "ipm_like"])
def test_krum_picks_an_honest_update_when_honest_are_clustered(byz):
    """Honest updates tightly clustered (std 0.1); f = 3 Byzantine of n = 10. Krum must return
    one of the honest inputs exactly; Multi-Krum with m = n - f must return exactly the honest mean."""
    rng = np.random.default_rng(3)
    c = rng.normal(size=D)
    honest = c + 0.1 * rng.normal(size=(7, D))
    if byz == "far":
        bad = rng.normal(size=(3, D)) * 50
    elif byz == "near_cluster":  # colluding, tight among themselves, 1.5 away from the honest centre
        u = rng.normal(size=D)
        bad = c + 1.5 * u / np.linalg.norm(u) + 0.01 * rng.normal(size=(3, D))
    else:
        bad = np.tile(-0.1 * c, (3, 1))
    x = np.concatenate([bad[:2], honest, bad[2:]])
    out = _flat(krum([_to_tree(r) for r in x], None, f=3))
    assert np.min(np.abs(honest - out).max(axis=1)) < 1e-6, "Krum returned a Byzantine update"
    out_m = _flat(krum([_to_tree(r) for r in x], None, f=3, m=7))
    np.testing.assert_allclose(out_m, honest.mean(0), rtol=1e-5, atol=1e-6, err_msg="Multi-Krum kept a Byzantine update")


def _gm_objective(points, v):
    return np.sum(np.linalg.norm(points - v, axis=1))


def _gm_bruteforce(points):
    """Grid search, then zoom in 6 times (each a 41 x 41 grid over the previous cell +- 2 steps)."""
    lo, hi = points.min(0), points.max(0)
    best = None
    for _ in range(7):
        gx, gy = np.linspace(lo[0], hi[0], 41), np.linspace(lo[1], hi[1], 41)
        grid = np.array(list(itertools.product(gx, gy)))
        vals = np.sum(np.linalg.norm(points[None] - grid[:, None], axis=2), axis=1)
        best = grid[np.argmin(vals)]
        step = (hi - lo) / 40
        lo, hi = best - 2 * step, best + 2 * step
    return best


@pytest.mark.parametrize("points", [
    [[0, 0], [4, 0], [0, 3], [5, 5], [1, 8]],                     # generic, asymmetric
    [[0, 0], [10, 0], [0, 1], [9, 7], [2, 2], [3, -1]],           # even n
    [[0, 0], [1, 0], [-1, 0.1], [0.2, -0.9]],                      # optimum near a data point
    [[0, 0], [2, 0], [-2, 0.15], [100, 100]],                      # obtuse: optimum at (0, 0) + an outlier
    [[0, 0], [10, 0], [5, 1], [5, 1.2], [5, 0.55]],               # an input sits at the mean (the start
])                                                                 # point) but is not the median
def test_weiszfeld_matches_bruteforce_geometric_median_2d(points):
    p = np.asarray(points, float)
    bf = _gm_bruteforce(p)
    out = np.asarray(geometric_median([jnp.asarray(r, jnp.float32) for r in p], None))
    f_out, f_bf = _gm_objective(p, out), _gm_objective(p, bf)
    assert f_out <= f_bf + 1e-4 * f_bf, f"Weiszfeld objective {f_out:.6f} > brute force {f_bf:.6f}"
    np.testing.assert_allclose(out, bf, atol=5e-3, err_msg="geometric median location")
    # discriminating fixture: neither the mean nor the coordinate-wise median is the answer
    assert np.linalg.norm(p.mean(0) - bf) > 0.1 and np.linalg.norm(np.median(p, 0) - bf) > 1e-2


def test_lying_n_samples_hijacks_weighted_mean():
    """One Byzantine sender that reports n_samples = 1e9 makes weighted_mean return (almost) its
    own payload, whatever the honest updates are. Robust rules ignore the weights (unit tier)."""
    honest = _honest(9)
    evil = np.full(D, -100.0)
    ups = [_to_tree(r) for r in np.concatenate([honest, evil[None]])]
    w = jnp.asarray([120.0, 80.0, 300.0, 95.0, 110.0, 70.0, 200.0, 150.0, 90.0, 1e9])
    out = _flat(weighted_mean(ups, w))
    np.testing.assert_allclose(out, evil, rtol=1e-5, err_msg="the lie should hijack weighted_mean")
    honest_w = _flat(weighted_mean(ups, w.at[-1].set(100.0)))
    assert np.linalg.norm(honest_w - evil) > 50, "control: with a truthful count the evil update is diluted"
    assert np.all(np.abs(_flat(median(ups, w)) - np.median(np.concatenate([honest, evil[None]]), 0)) < 1e-5)
