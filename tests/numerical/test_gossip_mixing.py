"""Numerical: gossip mixing and D-PSGD (``parley/gossip.py``) against independent oracles.

Every test drives the real ``Gossip.merge`` over a synchronous message exchange written here
(float64 numpy pytrees), and compares with numbers computed another way:

* pure averaging (no local steps) preserves the network mean to round-off, because W is doubly
  stochastic; control: row- but not column-stochastic weights on an irregular graph drift;
* the disagreement x - mean(x) contracts at the second-largest eigenvalue modulus of W, taken from
  ``numpy.linalg.eigvals`` (bound at every round, asymptotic rate, exact ratio on an eigenvector);
  a complete graph reaches consensus in one round;
* D-PSGD on a heterogeneous quadratic (unequal curvatures, so the global optimum is NOT the mean of
  the local optima) converges to the closed-form fixed point of the linear iteration, whose mean
  is within O(eta) of the global optimum; control: no communication converges to the local optima;
* complete-graph gossip == unweighted FedAvg server aggregation on the same messages;
* drops: symmetric drops preserve the mean exactly; a one-way delivery shifts it by exactly
  W_ij (x_j - x_i) / n; the renormalising alternative drifts even under symmetric drops (why
  missing weight goes to self); every update stays in the convex hull of the inputs.
"""
import numpy as np
import pytest

from parley.algorithms import FedAvg, RoundContext
from parley.gossip import Gossip, consensus_distance
from parley.topology import complete, metropolis_hastings, random_regular, ring
from parley.types import Message


def _path(n):
    a = np.zeros((n, n), bool)
    for i in range(n - 1):
        a[i, i + 1] = a[i + 1, i] = True
    return a


ADJ = {
    "ring6": ring(6).adjacency,
    "rr8_3": random_regular(8, 3, seed=1).adjacency,
    "complete5": complete(5).adjacency,
    "path5": _path(5),  # irregular: MH weights differ from uniform-over-neighbours
}

G = Gossip()


def _row(W, A, i):
    return {j: float(W[i, j]) for j in (i, *np.flatnonzero(A[:, i]).tolist())}


def _round(xs, A, W, delivered=None, r=0):
    """One synchronous gossip round through ``Gossip.merge``. ``delivered[j, i]``: j -> i arrives."""
    n = len(xs)
    out = []
    for i in range(n):
        nb = tuple(int(j) for j in np.flatnonzero(A[:, i]))
        msgs = [Message(xs[j], j, r, 1.0, "params") for j in nb if delivered is None or delivered[j, i]]
        st = G.init_state(xs[i], None)
        out.append(G.merge(st, msgs, RoundContext(i, r, True, 1, nb, nb, _row(W, A, i))).params)
    return out


def _stack(xs, leaf="a"):
    return np.stack([x[leaf] for x in xs])


def _init(n, seed=0):
    rng = np.random.default_rng(seed)
    return [{"a": rng.normal(2.0, 1.0, size=3), "b": rng.normal(-1.0, 3.0, size=(2, 2))} for _ in range(n)]


@pytest.mark.parametrize("name", ADJ)
def test_pure_averaging_preserves_mean_exactly(name):
    A = ADJ[name]
    W = metropolis_hastings(A)
    xs = _init(A.shape[0])
    m0 = {k: np.mean([x[k] for x in xs], axis=0) for k in xs[0]}
    for r in range(50):
        xs = _round(xs, A, W, r=r)
    for k in m0:
        err = np.max(np.abs(np.mean([x[k] for x in xs], axis=0) - m0[k]))
        assert err < 1e-12, f"{name}: network mean of leaf {k} moved by {err:.2e} with no local steps"
    assert consensus_distance(xs) < 1e-3 * consensus_distance(_init(A.shape[0])), f"{name}: no consensus"


def test_control_row_stochastic_weights_drift_on_irregular_graph():
    """Uniform weights over {self} + neighbours on a path are row- but not column-stochastic: the
    nodes still agree, but on a degree-weighted average, not the mean. MH must not do this."""
    A = _path(5)
    U = (A + np.eye(5)) / (A.sum(axis=1, keepdims=True) + 1)
    xs = [{"a": np.array([v])} for v in (0.0, 0.0, 0.0, 0.0, 10.0)]  # asymmetric: mean 2
    for r in range(200):
        xs = _round(xs, A, U, r=r)
    # stationary distribution of U is proportional to degree + 1 = (2, 3, 3, 3, 2) -> 20 / 13
    np.testing.assert_allclose(_stack(xs)[:, 0], 20 / 13, atol=1e-6, err_msg="control: degree-weighted consensus")
    W = metropolis_hastings(A)
    xs = [{"a": np.array([v])} for v in (0.0, 0.0, 0.0, 0.0, 10.0)]
    for r in range(200):
        xs = _round(xs, A, W, r=r)
    np.testing.assert_allclose(_stack(xs)[:, 0], 2.0, atol=1e-6, err_msg="MH should reach the mean")


@pytest.mark.parametrize("name, graph", [("ring8", ring(8)), ("rr10_3", random_regular(10, 3, seed=2))])
def test_disagreement_contracts_at_second_eigenvalue_modulus(name, graph):
    A, W = graph.adjacency, graph.mixing_weights()
    lam = np.sort(np.abs(np.linalg.eigvals(W)))[-2]
    assert 0.1 < lam < 0.999, f"{name}: lambda_2 = {lam} makes a weak fixture"
    xs = [{"a": x} for x in np.random.default_rng(3).normal(size=(A.shape[0], 4))]
    T = int(np.ceil(np.log(1e-5) / np.log(lam)))  # stay far above float64 round-off
    e = [np.sqrt(consensus_distance(xs))]
    for r in range(T):
        xs = _round(xs, A, W, r=r)
        e.append(np.sqrt(consensus_distance(xs)))
    e = np.array(e)
    bound = lam ** np.arange(T + 1) * e[0]
    assert np.all(e <= bound * (1 + 1e-9)), f"{name}: contracted slower than lambda_2={lam:.4f}"
    h = T // 2
    rate = (e[T] / e[h]) ** (1 / (T - h))
    assert rate == pytest.approx(lam, rel=2e-2), f"{name}: asymptotic rate {rate:.4f} != lambda_2 {lam:.4f}"


@pytest.mark.parametrize("graph", [ring(8), random_regular(10, 3, seed=2)])
def test_eigenvector_disagreement_scales_exactly_by_its_eigenvalue(graph):
    A, W = graph.adjacency, graph.mixing_weights()
    vals, vecs = np.linalg.eigh(W)
    k = int(np.argsort(np.abs(vals))[-2])
    v = vecs[:, k]
    xs = [{"a": np.array([5.0 + v[i]])} for i in range(len(v))]  # non-zero mean on purpose
    out = _round(xs, A, W)
    np.testing.assert_allclose(_stack(out)[:, 0] - 5.0, vals[k] * v, atol=1e-12,
                               err_msg="one merge round is not multiplication by W")


def test_complete_graph_reaches_consensus_in_one_round():
    A, W = complete(5).adjacency, complete(5).mixing_weights()
    assert np.sort(np.abs(np.linalg.eigvals(W)))[-2] < 1e-12
    xs = _init(5)
    out = _round(xs, A, W)
    for k in xs[0]:
        mean = np.mean([x[k] for x in xs], axis=0)
        for i in range(5):
            np.testing.assert_allclose(out[i][k], mean, atol=1e-12, err_msg=f"node {i} not at the mean")


def test_complete_graph_gossip_equals_unweighted_fedavg_aggregate():
    """Gossip on a complete graph == FedAvg server aggregation, unweighted, of params messages, on
    the same (half-step) parameters, even with unequal n_samples (which FedAvg-weighted would use)."""
    n = 4
    A, W = complete(n).adjacency, complete(n).mixing_weights()
    xs = _init(n, seed=5)
    gossip = _round(xs, A, W)
    sizes = [10.0, 50.0, 90.0, 400.0]
    msgs = [Message(x, i + 1, 0, s, "params") for i, (x, s) in enumerate(zip(xs, sizes))]
    ctx = RoundContext(0, 0, False, 0, (1, 2, 3, 4), (1, 2, 3, 4), {})
    server_params = {"a": np.zeros(3), "b": np.zeros((2, 2))}
    for weighted, should_match in [(False, True), (True, False)]:
        fa = FedAvg(weighted=weighted, client_message="params")
        out = fa.merge(fa.init_state(server_params, None), msgs, ctx).params
        same = all(np.allclose(np.asarray(out[k]), gossip[0][k], atol=1e-5) for k in out)
        assert same == should_match, f"weighted={weighted}: FedAvg {'differs from' if should_match else 'equals'} gossip"


# ------------------------------------------------------------------ D-PSGD on a quadratic

def _quadratic(n=8, d=2, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.uniform(0.3, 3.0, size=n)  # unequal curvatures
    b = rng.normal(0.0, 3.0, size=(n, d))  # local optima
    x_opt = (a[:, None] * b).sum(0) / a.sum()  # argmin sum_i a_i/2 ||x - b_i||^2
    return a, b, x_opt


def _dpsgd(A, W, a, b, eta, K, rounds, communicate=True):
    n, d = b.shape
    xs = [{"x": np.zeros(d)} for _ in range(n)]
    for r in range(rounds):
        half = []
        for i in range(n):  # K exact gradient steps on f_i = a_i/2 ||x - b_i||^2
            x = xs[i]["x"]
            for _ in range(K):
                x = x - eta * a[i] * (x - b[i])
            half.append({"x": x})
        xs = _round(half, A, W, r=r) if communicate else half
    return np.stack([x["x"] for x in xs])


def _fixed_point(W, a, b, eta, K):
    """Fixed point of X <- W (M^K X + (I - M^K) B), M = diag(1 - eta a): solved, not iterated."""
    mk = np.diag((1 - eta * a) ** K)
    n = len(a)
    return np.linalg.solve(np.eye(n) - W @ mk, W @ (np.eye(n) - mk) @ b)


def test_dpsgd_converges_to_closed_form_fixed_point_near_global_optimum():
    A, W = ring(8).adjacency, ring(8).mixing_weights()
    a, b, x_opt = _quadratic()
    """Measured (closed form, this fixture): ||mean(X*) - x_opt|| = 0.248 / 0.077 and the worst
    node 1.05 / 0.34 at eta = 0.02 / 0.005; local optima are a median 3.55 from x_opt and
    mean(b_i) is 1.08 from it. The neighbourhood shrinks like O(eta)."""
    spread = np.median(np.linalg.norm(b - x_opt, axis=1))
    mean_gap = np.linalg.norm(b.mean(0) - x_opt)
    assert mean_gap > 0.3, "fixture: global optimum must differ from mean(b_i)"
    errs, worst = {}, {}
    for eta, rounds in [(0.02, 1500), (0.005, 5000)]:
        X = _dpsgd(A, W, a, b, eta, K=3, rounds=rounds)
        Xs = _fixed_point(W, a, b, eta, 3)
        np.testing.assert_allclose(X, Xs, atol=1e-7, err_msg=f"eta={eta}: D-PSGD iterate != closed-form fixed point")
        errs[eta] = np.linalg.norm(X.mean(0) - x_opt)
        worst[eta] = np.max(np.linalg.norm(X - x_opt, axis=1))
    assert errs[0.005] < 0.1 * mean_gap, f"mean ended {errs[0.005]:.3f} from x_opt (mean(b_i) is {mean_gap:.3f} away)"
    assert worst[0.005] < 0.15 * spread, f"a node ended {worst[0.005]:.3f} from x_opt (local optima: {spread:.2f})"
    assert errs[0.005] < errs[0.02] / 2.5 and worst[0.005] < worst[0.02] / 2.5, \
        f"neighbourhood does not shrink like O(eta): mean {errs}, worst {worst}"


def test_control_no_communication_converges_to_local_optima():
    A, W = ring(8).adjacency, ring(8).mixing_weights()
    a, b, x_opt = _quadratic()
    X = _dpsgd(A, W, a, b, 0.04, K=3, rounds=1500, communicate=False)
    np.testing.assert_allclose(X, b, atol=1e-8, err_msg="isolated nodes should reach their local optima")
    assert np.min(np.linalg.norm(X - x_opt, axis=1)) > 0.5, "control is not far from the global optimum"


# ------------------------------------------------------------------ drops

def _sym_mask(A, rng, p):
    keep = np.triu(rng.uniform(size=A.shape) >= p, 1)
    return A & (keep | keep.T)


def test_symmetric_drops_preserve_mean_and_still_reach_consensus():
    A = random_regular(8, 3, seed=1).adjacency
    W = metropolis_hastings(A)
    rng = np.random.default_rng(0)
    xs = _init(8)
    m0 = np.mean(_stack(xs), axis=0)
    d0 = consensus_distance(xs)
    n_dropped = 0
    for r in range(80):
        D = _sym_mask(A, rng, 0.4)
        n_dropped += int((A & ~D).sum())
        xs = _round(xs, A, W, D, r=r)
    assert n_dropped > 100
    err = np.max(np.abs(np.mean(_stack(xs), axis=0) - m0))
    assert err < 1e-12, f"symmetric drops moved the mean by {err:.2e}"
    assert consensus_distance(xs) < 1e-4 * d0


def test_one_way_delivery_shifts_mean_by_exactly_the_predicted_drift():
    """Drift of the average in one round = (1/n) sum over one-way deliveries j -> i (i -> j lost)
    of W_ij (x_j - x_i). Computed edge by edge here, independently of the merge."""
    A = random_regular(8, 3, seed=1).adjacency
    W = metropolis_hastings(A)
    rng = np.random.default_rng(1)
    D = A & (rng.uniform(size=A.shape) >= 0.5)  # independent per direction
    xs = _init(8)
    X = _stack(xs)
    one_way = [(j, i) for j in range(8) for i in range(8) if D[j, i] and not D[i, j]]
    assert len(one_way) >= 3, "fixture needs one-way deliveries"
    predicted = sum(W[i, j] * (X[j] - X[i]) for j, i in one_way) / 8
    drift = np.mean(_stack(_round(xs, A, W, D)), axis=0) - X.mean(0)
    np.testing.assert_allclose(drift, predicted, atol=1e-12, err_msg="mean drift under drops != formula")
    assert np.max(np.abs(predicted)) > 1e-2, "fixture: predicted drift too small to see"


def test_control_renormalising_rule_drifts_under_symmetric_drops():
    """Why the missing weight goes to self: renormalising over what arrived breaks column
    stochasticity, so even symmetric drops move the mean."""
    A = random_regular(8, 3, seed=1).adjacency
    W = metropolis_hastings(A)
    D = _sym_mask(A, np.random.default_rng(2), 0.4)
    X = _stack(_init(8))
    new = np.empty_like(X)
    for i in range(8):
        keep = [i] + [j for j in range(8) if D[j, i]]
        w = W[i, keep]
        new[i] = (w[:, None] * X[keep]).sum(0) / w.sum()
    assert np.max(np.abs(new.mean(0) - X.mean(0))) > 1e-2
    ours = _stack(_round([{"a": x} for x in X], A, W, D))
    assert np.max(np.abs(ours.mean(0) - X.mean(0))) < 1e-12


def test_updates_stay_in_convex_hull_under_drops():
    A = ring(6).adjacency
    W = metropolis_hastings(A)
    rng = np.random.default_rng(4)
    xs = _init(6)
    lo, hi = np.min(_stack(xs), axis=0), np.max(_stack(xs), axis=0)
    for r in range(40):
        xs = _round(xs, A, W, A & (rng.uniform(size=A.shape) >= 0.3), r=r)
        X = _stack(xs)
        assert np.all(X >= lo - 1e-12) and np.all(X <= hi + 1e-12), f"round {r}: left the convex hull"
