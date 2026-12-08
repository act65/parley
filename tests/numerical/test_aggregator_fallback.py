"""Numerical: rules with a minimum number of updates (``trimmed_mean`` n > 2b, ``krum`` n >= 2f + 3
and m <= n - f) fall back to the coordinate-wise median when fewer arrive (``aggregators.py``).

Claims: below the minimum the output IS the median of what arrived (numpy oracle, fixture with
an outlier so the mean, and the rule run with a smaller f / trim, would differ); a warning is
logged and ``FALLBACK_COUNTS[name]`` grows by one per call; from the minimum on the rule
itself runs (no fallback; its output differs from the median on this fixture); through the simulator
with drops, the server's fallback count equals the number of rounds in which it received
1..(minimum - 1) messages, and the run completes (it used to raise)."""
import logging

import jax
import numpy as np
import pytest

from parley import aggregators as A
from parley.simulate import run


def _ups(n, seed=0):
    rng = np.random.default_rng(seed)
    ups = [{"w": rng.normal(size=(3, 2)), "b": rng.normal(size=4)} for _ in range(n)]
    ups[0] = jax.tree.map(lambda x: x + 100.0, ups[0])  # outlier: mean != median
    return ups


def _flat(t):
    return np.concatenate([np.ravel(np.asarray(x, np.float64)) for x in jax.tree.leaves(t)])


def _np_median(ups):
    return np.median(np.stack([_flat(u) for u in ups]), axis=0)


CASES = [  # (name, call, n below minimum, n at minimum)
    ("krum", lambda u: A.krum(u, None, f=2), 6, 7),
    ("krum", lambda u: A.krum(u, None, f=1, m=5), 5, 6),  # n = 5 meets 2f + 3 but m > n - f
    ("trimmed_mean", lambda u: A.trimmed_mean(u, None, trim=2), 4, 7),  # at n = 5, 6 trim 2 IS a median
]


@pytest.mark.parametrize("name, call, n_low, n_ok", CASES)
def test_too_few_updates_gives_the_median_logged_and_counted(name, call, n_low, n_ok, caplog):
    A.reset_fallback_counts()
    for n in range(1, n_low + 1):
        ups = _ups(n, seed=n)
        with caplog.at_level(logging.WARNING, logger="parley.aggregators"):
            out = call(ups)
        np.testing.assert_allclose(_flat(out), _np_median(ups), rtol=1e-6, atol=1e-6,
                                   err_msg=f"{name} with n={n}: fallback is not the coordinate-wise median")
        assert A.FALLBACK_COUNTS[name] == n, f"{name}: fallback count should be {n}"
    assert sum(name in r.getMessage() and "median" in r.getMessage() for r in caplog.records) == n_low
    for n in range(n_low + 1, n_ok + 1):
        ups = _ups(n, seed=99)
        out = call(ups)
        assert A.FALLBACK_COUNTS[name] == n_low, f"{name} fell back at n={n}, which meets its minimum"
    assert np.abs(_flat(out) - _np_median(ups)).max() > 1e-6, "fixture: at the minimum the rule must differ from the median"


def test_fallback_under_jit_traces_once_per_n():
    A.reset_fallback_counts()
    f = jax.jit(lambda u: A.krum(u, None, f=2))
    ups = _ups(4)
    np.testing.assert_allclose(_flat(f(ups)), _np_median(ups), rtol=1e-6, atol=1e-6)
    f(_ups(4, seed=5))
    assert A.FALLBACK_COUNTS["krum"] == 1, "under jit the check (and the count) is per trace"


@pytest.mark.parametrize("aggregator, kwargs, minimum", [("krum", {"f": 1}, 5), ("trimmed_mean", {"trim": 2}, 5)])
def test_simulator_with_drops_falls_back_instead_of_raising(make_cfg, aggregator, kwargs, minimum):
    A.reset_fallback_counts()
    cfg = make_cfg(n_rounds=10, topology={"name": "star", "n_nodes": 7}, delivery={"drop_prob": 0.3},
                   algorithm={"aggregator": aggregator, "aggregator_kwargs": kwargs})
    res = run(cfg)
    received = [row[0]["n_received"] for row in res.history]
    short = sum(0 < k < minimum for k in received)
    assert 0 < short < len(received), f"fixture must have both short and full rounds: {received}"
    assert A.FALLBACK_COUNTS[aggregator] == short, \
        f"{aggregator}: {A.FALLBACK_COUNTS[aggregator]} fallbacks, {short} rounds with too few messages {received}"
    assert all(np.isfinite(_flat(s.params)).all() for s in res.states)
