"""Numerical: ClippedGossip (``parley/gossip.py``) against independent oracles.

The real ``ClippedGossip.merge`` is driven over a synchronous message exchange written here (float64
numpy pytrees with two leaves, so a per-leaf norm would differ from the global one). Claims:

* the merge equals the paper's form ``x_i + sum_j W_ij clip(x_j - x_i, tau)`` computed on flat
  numpy vectors (the code computes it as a re-weighted mix; the two are different arithmetic);
* ``tau = inf`` is the plain ``Gossip`` merge BIT FOR BIT, with and without missing neighbours;
* one merge moves a node by at most ``tau * sum_{j received} W_ij``, however far the neighbours are
  (fixture: neighbours at distance 1e6);
* f Byzantine nodes sending params of size M: over R rounds every honest node stays within
  ``R * tau`` of where it started, independent of M (M = 1e3 vs 1e6 give the same params to 1e-2);
  plain gossip moves honest nodes by ~W M (control that must fail);
* network mean, no local steps, symmetric delivery: preserved to round-off with ONE fixed tau
  (derivation: clip is odd, W symmetric, so the two directions of an edge cancel), on a fixture
  where clipping is active; with per-node adaptive radii it shifts by exactly
  ``(1/n) sum_{i<j} W_ij (s_ij - s_ji)(x_j - x_i)`` (and that shift is non-zero on the fixture);
  a one-way delivery j -> i with fixed tau shifts it by ``W_ij clip(x_j - x_i, tau) / n``;
* adaptive radius == a threshold-based oracle (largest distance r such that the weight of
  {self} + {j : d_j <= r} is <= 1 - delta), on tie-free fixtures, and a hand-computed example.
"""
import numpy as np
import pytest

from parley.algorithms import RoundContext
from parley.gossip import ClippedGossip, Gossip, adaptive_tau
from parley.topology import metropolis_hastings, random_regular, ring
from parley.types import Message

N = 10
ADJ = random_regular(N, 4, seed=3).adjacency
W = metropolis_hastings(ADJ)


def _tree(v):
    """Two-leaf pytree from a flat 5-vector (leaves of size 2 and 3)."""
    v = np.asarray(v, np.float64)
    return {"a": v[:2].copy(), "b": v[2:].reshape(1, 3).copy()}


def _flat(t):
    return np.concatenate([np.ravel(t["a"]), np.ravel(t["b"])])


def _ctx(i, w=W, adj=ADJ):
    nb = tuple(int(j) for j in np.flatnonzero(adj[i]))
    return RoundContext(i, 0, True, 1, nb, nb, {j: float(w[i, j]) for j in (i, *nb)})


def _state(algo, v):
    return algo.init_state(_tree(v), None)


def _round(algo, X, deliver=None, byz=(), byz_payload=None, adj=ADJ, w=W):
    """One synchronous round: every honest node merges its neighbours' params (Byzantine nodes
    send ``byz_payload``). ``deliver(j, i)`` -> False drops j -> i. Byzantine rows are kept."""
    n = len(X)
    out = X.copy()
    for i in range(n):
        if i in byz:
            continue
        msgs = [Message(_tree(byz_payload if j in byz else X[j]), j, 0, 1.0, "params")
                for j in np.flatnonzero(adj[i]) if deliver is None or deliver(j, i)]
        out[i] = _flat(algo.merge(_state(algo, X[i]), msgs, _ctx(i, w, adj)).params)
    return out


def _clip(z, t):
    nz = np.linalg.norm(z)
    return z if nz <= t else z * (t / nz)


@pytest.fixture
def X():
    return np.random.default_rng(0).normal(size=(N, 5)) * np.arange(1, N + 1)[:, None]  # unequal spreads


@pytest.mark.parametrize("tau", [0.3, 2.0, 50.0])
def test_merge_equals_paper_form(X, tau):
    """x_i + sum_j W_ij clip(x_j - x_i, tau), with global-L2 clipping on the flat vector."""
    got = _round(ClippedGossip(tau=tau), X)
    for i in range(N):
        expect = X[i] + sum(W[i, j] * _clip(X[j] - X[i], tau) for j in np.flatnonzero(ADJ[i]))
        np.testing.assert_allclose(got[i], expect, rtol=1e-12, atol=1e-12,
                                   err_msg=f"node {i}: merge != x_i + sum_j W_ij clip(x_j - x_i, {tau})")


def test_per_leaf_clipping_would_differ_on_this_fixture(X):
    """Discrimination check for the fixture above: clipping each leaf separately gives another answer."""
    tau, i = 0.3, 0
    leafwise = X[i] + sum(W[i, j] * np.concatenate([_clip((X[j] - X[i])[:2], tau), _clip((X[j] - X[i])[2:], tau)])
                          for j in np.flatnonzero(ADJ[i]))
    assert np.max(np.abs(_round(ClippedGossip(tau=tau), X)[i] - leafwise)) > 1e-3


@pytest.mark.parametrize("drop", [False, True])
def test_tau_inf_is_plain_gossip_bitwise(X, drop):
    deliver = (lambda j, i: (3 * j + i) % 4 != 0) if drop else None
    for algo_tau in (np.inf, "inf"):
        a = _round(ClippedGossip(tau=algo_tau), X, deliver)
        b = _round(Gossip(), X, deliver)
        assert np.array_equal(a, b), "tau = inf must reproduce the Gossip merge exactly"


@pytest.mark.parametrize("rule", ["fixed", "adaptive"])
def test_one_merge_moves_at_most_tau_times_received_weight(X, rule):
    """Neighbours at distance ~1e6: the step is still <= tau_i * sum_{received} W_ij."""
    algo = ClippedGossip(tau=0.5, tau_rule=rule, delta=0.3)
    far = X.copy()
    far[1::2] *= 1e6
    deliver = lambda j, i: (i + j) % 3 != 0
    for i in range(0, N, 2):
        nb = [j for j in np.flatnonzero(ADJ[i]) if deliver(j, i)]
        msgs = [Message(_tree(far[j]), j, 0, 1.0, "params") for j in nb]
        payloads = [m.payload for m in msgs]
        st = _state(algo, far[i])
        _, tau_i = algo.scales(st, payloads, [W[i, j] for j in nb], W[i, i])
        new = _flat(algo.merge(st, msgs, _ctx(i)).params)
        bound = tau_i * sum(W[i, j] for j in nb)
        assert np.linalg.norm(new - far[i]) <= bound * (1 + 1e-9) + 1e-12, \
            f"node {i} moved {np.linalg.norm(new - far[i]):.3g} > tau_i sum W = {bound:.3g}"


BYZ = (2, 7)
R = 20


@pytest.mark.parametrize("rule", ["fixed", "adaptive"])
def test_byzantine_large_params_bounded_while_plain_gossip_diverges(rule):
    rng = np.random.default_rng(1)
    X0 = rng.normal(size=(N, 5))
    delta = max(sum(W[i, j] for j in BYZ) for i in range(N) if i not in BYZ)
    tau = 1.0

    def run(algo, M):
        X = X0.copy()
        payload = M * np.ones(5)
        for _ in range(R):
            X = _round(algo, X, byz=BYZ, byz_payload=payload)
        return np.array([X[i] for i in range(N) if i not in BYZ])

    honest0 = np.array([X0[i] for i in range(N) if i not in BYZ])
    clipped = ClippedGossip(tau=tau, tau_rule=rule, delta=delta)
    a, b = run(clipped, 1e3), run(clipped, 1e6)
    moved = np.linalg.norm(b - honest0, axis=1).max()
    if rule == "fixed":
        assert moved <= R * tau + 1e-9, f"honest node moved {moved:.3g} > R tau = {R * tau}"
    else:
        assert moved < 10.0, f"adaptive ClippedGossip: honest node moved {moved:.3g} under M = 1e6"
    assert np.abs(a - b).max() < 1e-2, "honest params depend on the attack magnitude M"
    plain = run(Gossip(), 1e6)
    assert np.linalg.norm(plain - honest0, axis=1).max() > 1e4, "control: plain gossip should be dragged to ~M"


def test_fixed_tau_preserves_network_mean_with_clipping_active(X):
    algo = ClippedGossip(tau=0.5)
    m0 = X.mean(0)
    n_clipped = sum(np.linalg.norm(X[j] - X[i]) > 0.5 for i in range(N) for j in np.flatnonzero(ADJ[i]))
    assert n_clipped > N, "fixture must actually clip"
    Y = X
    sym = lambda j, i: (min(i, j) + 2 * max(i, j)) % 3 != 0  # symmetric drops
    for r in range(5):
        Y = _round(algo, Y, deliver=sym if r % 2 else None)
        np.testing.assert_allclose(Y.mean(0), m0, rtol=0, atol=1e-12,
                                   err_msg=f"round {r}: fixed-tau ClippedGossip moved the network mean")


def test_adaptive_tau_mean_shift_is_the_asymmetric_scale_formula(X):
    algo = ClippedGossip(tau_rule="adaptive", delta=0.2)
    S = np.ones((N, N))
    for i in range(N):
        nb = list(np.flatnonzero(ADJ[i]))
        s, _ = algo.scales(_state(algo, X[i]), [_tree(X[j]) for j in nb], [W[i, j] for j in nb], W[i, i])
        S[i, nb] = s
    expect = sum(W[i, j] * (S[i, j] - S[j, i]) * (X[j] - X[i])
                 for i in range(N) for j in range(i + 1, N) if ADJ[i, j]) / N
    shift = _round(algo, X).mean(0) - X.mean(0)
    np.testing.assert_allclose(shift, expect, rtol=1e-9, atol=1e-12)
    assert np.linalg.norm(expect) > 1e-3, "fixture: per-node radii should break mean preservation"


def test_one_way_delivery_shifts_mean_by_clipped_term(X):
    tau, (i0, j0) = 0.5, next((i, int(j)) for i in range(N) for j in np.flatnonzero(ADJ[i]))
    deliver = lambda j, i: not (j == i0 and i == j0)  # i0 -> j0 lost; j0 -> i0 delivered
    shift = _round(ClippedGossip(tau=tau), X, deliver).mean(0) - X.mean(0)
    expect = W[i0, j0] * _clip(X[j0] - X[i0], tau) / N
    assert np.linalg.norm(X[j0] - X[i0]) > tau
    np.testing.assert_allclose(shift, expect, rtol=1e-9, atol=1e-12)


def _adaptive_oracle(w_self, w, d, delta):
    best = 0.0
    for r in sorted(d):
        inside = d <= r
        if w_self + w[inside].sum() <= 1 - delta + 1e-12:
            best = np.sqrt(np.sum(w[inside] * d[inside] ** 2))
    return best


def test_adaptive_tau_hand_example():
    """W_ii = 0.2, neighbours (w, d) = (0.3, 1), (0.3, 2), (0.2, 10); delta = 0.25: budget 0.75,
    S = {self, d=1} (adding d=2 would reach 0.8) -> tau = sqrt(0.3 * 1) ."""
    assert adaptive_tau(0.2, [0.2, 0.3, 0.3], [10.0, 2.0, 1.0], 0.25) == pytest.approx(np.sqrt(0.3))
    assert adaptive_tau(0.2, [0.2, 0.3, 0.3], [10.0, 2.0, 1.0], 0.0) == pytest.approx(np.sqrt(0.3 + 1.2 + 20.0))


def test_adaptive_tau_self_weight_must_count():
    """Why W_ii is in the budget (gossip.py docstring). A node with W_ii = 0.4, two honest neighbours
    (0.25 each, d = 1) and one Byzantine neighbour (0.1, d = 1e6); delta = delta_max = 0.1.
    Counting self: budget 0.9 holds self + both honest (0.9) -> tau = sqrt(0.5), the Byzantine is
    clipped. Not counting self (the literal 'j in N_i' reading): all neighbours weigh 0.6 <= 0.9, the
    Byzantine joins S and tau ~ 3e5 -- no protection."""
    w, d = [0.25, 0.25, 0.1], [1.0, 1.0, 1e6]
    assert adaptive_tau(0.4, w, d, 0.1) == pytest.approx(np.sqrt(0.5))
    assert adaptive_tau(0.0, w, d, 0.1) > 1e5, "control: without self in the budget the attacker is admitted"


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("delta", [0.0, 0.1, 0.3])
def test_adaptive_tau_matches_threshold_oracle(seed, delta):
    rng = np.random.default_rng(seed)
    k = 6
    w = rng.dirichlet(np.ones(k + 1))
    d = rng.exponential(size=k)
    assert adaptive_tau(w[0], list(w[1:]), list(d), delta) == pytest.approx(_adaptive_oracle(w[0], w[1:], d, delta))


def test_ring_mh_weights_sanity():
    """Fixture check for the module's graph: MH weights symmetric and doubly stochastic."""
    for w in (W, metropolis_hastings(ring(5).adjacency)):
        np.testing.assert_allclose(w, w.T)
        np.testing.assert_allclose(w.sum(1), 1)
