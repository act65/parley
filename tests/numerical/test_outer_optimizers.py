"""Numerical: outer optimisers and staleness weighting against independent numpy recursions.

Every oracle below is written from the paper's equations in float64 numpy, never by calling
optax or ``parley.outer``. Fixtures use UNEQUAL client weights (n = 10, 50, 200) and deltas of
varying size across rounds, so that a missing weight, a lost momentum buffer, a bias correction,
or a wrong Yogi sign gives a different number.

Claims:
  * Nesterov outer step (DiLoCo; PyTorch form  b = mu b + g;  x -= lr (g + mu b)) with
    g = -weighted-mean delta, over several rounds; momentum persists across rounds.
  * FedAdam / FedYogi == Reddi et al. 2021 Alg. 2 (no bias correction, v0 = tau^2).
  * Staleness: server step = sum_i n_i f(s_i) delta_i / sum_i n_i; all fresh -> unchanged.
  * NodeOuterStep (gossip hook): sgd(1) == base algorithm; Nesterov == per-node recursion.
"""
import dataclasses

import jax.numpy as jnp
import numpy as np
import optax
import pytest

from parley.algorithms import FedAvg, RoundContext
from parley.outer import NodeOuterStep, fedadam, fedyogi, make_staleness
from parley.types import Message

N = np.array([10.0, 50.0, 200.0])
SERVER = RoundContext(node_id=0, round=0, has_data=False, n_samples=0, in_neighbours=(1, 2, 3),
                      out_neighbours=(1, 2, 3), mixing_weights={})
SCALES = [1.0, 1.0, 0.01, 0.01, 2.0, 0.05]  # big then small deltas: Yogi's sign flips both ways


def _x0():
    rng = np.random.default_rng(0)
    return {"a": rng.normal(size=(3, 2)), "b": rng.normal(size=4)}


def _round_deltas(rng, scale):
    return [{"a": scale * rng.normal(size=(3, 2)), "b": scale * rng.normal(size=4)} for _ in N]


def _msgs(deltas, r=0, rounds=None):
    rounds = rounds or [r] * len(deltas)
    return [Message(payload={k: jnp.asarray(v, jnp.float32) for k, v in d.items()}, sender=i + 1,
                    round=ri, n_samples=float(N[i]), kind="delta") for i, (d, ri) in enumerate(zip(deltas, rounds))]


def _wmean(deltas, w=N):
    return {k: sum(wi * d[k] for wi, d in zip(w, deltas)) / w.sum() for k in deltas[0]}


def _run_fedavg(opt, n_rounds):
    """FedAvg server with outer optimiser ``opt`` over random rounds -> (params, list of deltas)."""
    algo = FedAvg(outer_optimizer=opt)
    x0 = _x0()
    st = algo.init_state({k: jnp.asarray(v, jnp.float32) for k, v in x0.items()}, None)
    rng = np.random.default_rng(1)
    history = []
    for r in range(n_rounds):
        deltas = _round_deltas(rng, SCALES[r % len(SCALES)])
        history.append(deltas)
        st = algo.merge(st, _msgs(deltas, r), dataclasses.replace(SERVER, round=r))
    return st.params, history, x0


def _close(a, b, msg, rtol=1e-4, atol=1e-5):
    for k in b:
        np.testing.assert_allclose(np.asarray(a[k]), b[k], rtol=rtol, atol=atol, err_msg=msg)


# ---- Nesterov (DiLoCo) ----------------------------------------------------------------------

def test_outer_nesterov_matches_hand_recursion_over_rounds():
    lr, mu, R = 0.7, 0.9, 6
    params, hist, x = _run_fedavg(optax.sgd(lr, momentum=mu, nesterov=True), R)
    buf = {k: np.zeros_like(v) for k, v in x.items()}
    for deltas in hist:
        agg = _wmean(deltas)
        for k in x:
            g = -agg[k]
            buf[k] = mu * buf[k] + g
            x[k] = x[k] - lr * (g + mu * buf[k])
    _close(params, x, "outer Nesterov != b = mu b + g; x -= lr (g + mu b) over 6 rounds")
    # control: plain heavy ball on the same rounds differs (fixture separates the two)
    hb, _, _ = _run_fedavg(optax.sgd(lr, momentum=mu), R)
    assert not np.allclose(hb["b"], x["b"], atol=1e-3)


def test_outer_momentum_lost_between_rounds_is_detected():
    """Control: re-initialising the buffer every round gives a different answer on this fixture."""
    lr, mu = 0.7, 0.9
    params, hist, x = _run_fedavg(optax.sgd(lr, momentum=mu, nesterov=True), 4)
    for deltas in hist:  # memoryless: buf = g each round
        agg = _wmean(deltas)
        for k in x:
            x[k] = x[k] + lr * (1 + mu) * agg[k]
    assert not np.allclose(np.asarray(params["a"]), x["a"], atol=1e-3)


# ---- FedAdam / FedYogi ------------------------------------------------------------------------

def _paper(x, hist, lr, b1, b2, tau, yogi):
    m = {k: np.zeros_like(v) for k, v in x.items()}
    v = {k: np.full_like(val, tau**2) for k, val in x.items()}
    signs = set()
    for deltas in hist:
        d = _wmean(deltas)  # Delta_t (aggregate model difference)
        for k in x:
            m[k] = b1 * m[k] + (1 - b1) * d[k]
            if yogi:
                s = np.sign(v[k] - d[k] ** 2)
                signs |= set(np.unique(s).tolist())
                v[k] = v[k] - (1 - b2) * d[k] ** 2 * s
            else:
                v[k] = b2 * v[k] + (1 - b2) * d[k] ** 2
            x[k] = x[k] + lr * m[k] / (np.sqrt(v[k]) + tau)
    return x, signs


@pytest.mark.parametrize("yogi", [False, True], ids=["fedadam", "fedyogi"])
def test_fed_adaptive_matches_paper_equations(yogi):
    lr, b1, b2, tau, R = 0.1, 0.9, 0.99, 1e-3, 6
    params, hist, x = _run_fedavg((fedyogi if yogi else fedadam)(lr, b1, b2, tau), R)
    expect, signs = _paper(x, hist, lr, b1, b2, tau, yogi)
    if yogi:
        assert {-1.0, 1.0} <= signs, "fixture must make Yogi's sign(v - Delta^2) take both signs"
    _close(params, expect, f"{'FedYogi' if yogi else 'FedAdam'} != Reddi et al. 2021 Alg. 2")


def test_fed_adaptive_controls_differ():
    """FedAdam != FedYogi and != optax.adam (bias-corrected) on this fixture; tau matters."""
    a, _, _ = _run_fedavg(fedadam(0.1), 6)
    y, _, _ = _run_fedavg(fedyogi(0.1), 6)
    o, _, _ = _run_fedavg(optax.adam(0.1, b1=0.9, b2=0.99, eps=1e-3), 6)
    t, _, _ = _run_fedavg(fedadam(0.1, tau=1e-1), 6)
    for other, name in ((y, "fedyogi"), (o, "optax.adam"), (t, "tau=0.1")):
        assert not np.allclose(a["a"], other["a"], atol=1e-3), f"fixture cannot tell fedadam from {name}"


# ---- staleness --------------------------------------------------------------------------------

@pytest.mark.parametrize("name,a,b", [("polynomial", 0.5, 4), ("hinge", 0.5, 1), ("hinge", 2.0, 0)])
def test_stale_server_step_is_scaled_weighted_mean(name, a, b):
    x = _x0()
    deltas = _round_deltas(np.random.default_rng(2), 1.0)
    rounds, now = [7, 4, 1], 7                       # s = 0, 3, 6
    f = {"polynomial": lambda s: (1 + s) ** -a, "hinge": lambda s: 1.0 if s <= b else 1 / (a * (s - b) + 1)}[name]
    expect = {k: x[k] + sum(n * f(now - r) * d[k] for n, r, d in zip(N, rounds, deltas)) / N.sum() for k in x}
    algo = FedAvg(staleness=make_staleness(name, a, b))
    st = algo.init_state({k: jnp.asarray(v, jnp.float32) for k, v in x.items()}, None)
    out = algo.merge(st, _msgs(deltas, rounds=rounds), dataclasses.replace(SERVER, round=now))
    _close(out.params, expect, f"{name}: server step != sum n_i f(s_i) delta_i / sum n_i")
    plain = FedAvg().merge(st, _msgs(deltas, rounds=rounds), dataclasses.replace(SERVER, round=now))
    assert not np.allclose(plain.params["a"], out.params["a"], atol=1e-3), "staleness had no effect"


@pytest.mark.parametrize("name", ["polynomial", "hinge"])
def test_all_fresh_equals_unweighted_by_staleness(name):
    x = _x0()
    deltas = _round_deltas(np.random.default_rng(3), 1.0)
    st = FedAvg().init_state({k: jnp.asarray(v, jnp.float32) for k, v in x.items()}, None)
    ctx = dataclasses.replace(SERVER, round=5)
    a = FedAvg(staleness=make_staleness(name)).merge(st, _msgs(deltas, 5), ctx)
    b = FedAvg().merge(st, _msgs(deltas, 5), ctx)
    for k in x:
        assert np.array_equal(a.params[k], b.params[k]), "fresh messages must give bitwise plain FedAvg"


def test_single_stale_message_is_not_renormalised():
    """One message of staleness 3 alone moves the server by f(3) of its delta, not all of it."""
    x = _x0()
    d = _round_deltas(np.random.default_rng(4), 1.0)[:1]
    algo = FedAvg(staleness=make_staleness("polynomial", a=1.0))
    st = algo.init_state({k: jnp.asarray(v, jnp.float32) for k, v in x.items()}, None)
    out = algo.merge(st, _msgs(d, rounds=[2]), dataclasses.replace(SERVER, round=5))
    _close(out.params, {k: x[k] + 0.25 * d[0][k] for k in x}, "lone stale message re-normalised to full weight")


# ---- gossip hook ------------------------------------------------------------------------------

class _Mix:
    """Toy D-PSGD merge: params <- sum_j W_ij p_j over self + received (all nodes hold data)."""

    def __init__(self, W):
        self.W = W

    def init_state(self, params, opt_state):
        return FedAvg().init_state(params, opt_state)

    def outgoing(self, state, ctx):
        return state.params, "params"

    def merge(self, state, messages, ctx):
        i = ctx.node_id
        out = {k: self.W[i, i] * state.params[k] for k in state.params}
        for m in messages:
            out = {k: out[k] + self.W[i, m.sender] * m.payload[k] for k in out}
        return state.replace(params=out)


W = np.array([[0.5, 0.25, 0.25], [0.25, 0.75, 0.0], [0.25, 0.0, 0.75]])  # MH weights of a path 1-0-2
NBRS = {0: (1, 2), 1: (0,), 2: (0,)}
CENTRES = [np.array([3.0, -1.0]), np.array([-2.0, 0.5]), np.array([0.0, 4.0])]


def _gossip(algo, R, lr_local=0.3, K=3):
    """R rounds of: K local GD steps on 0.5|x - c_i|^2 (sets anchor) -> exchange -> merge."""
    states = [algo.init_state({"x": jnp.zeros(2, jnp.float32)}, None) for _ in range(3)]
    for r in range(R):
        for i, s in enumerate(states):
            p = np.asarray(s.params["x"], np.float64)
            for _ in range(K):
                p = p - lr_local * (p - CENTRES[i])
            states[i] = s.replace(anchor=s.params, params={"x": jnp.asarray(p, jnp.float32)})
        sent = [algo.outgoing(s, None)[0] for s in states]
        states = [algo.merge(s, [Message(payload=sent[j], sender=j, round=r, kind="params") for j in NBRS[i]],
                             RoundContext(i, r, True, 1, NBRS[i], NBRS[i], {}))
                  for i, s in enumerate(states)]
    return [np.asarray(s.params["x"]) for s in states]


def test_gossip_outer_sgd1_equals_base_gossip():
    base = _gossip(_Mix(W), 5)
    wrapped = _gossip(NodeOuterStep(_Mix(W), optax.sgd(1.0)), 5)
    for b, w in zip(base, wrapped):
        np.testing.assert_allclose(w, b, rtol=1e-5, atol=1e-6, err_msg="outer sgd(1) changed gossip")


def test_gossip_outer_nesterov_matches_per_node_recursion():
    lr, mu, R, lr_local, K = 0.7, 0.9, 5, 0.3, 3
    got = _gossip(NodeOuterStep(_Mix(W), optax.sgd(lr, momentum=mu, nesterov=True)), R, lr_local, K)
    x = [np.zeros(2) for _ in range(3)]
    buf = [np.zeros(2) for _ in range(3)]
    for _ in range(R):
        local = []
        for i in range(3):
            p = x[i].copy()
            for _ in range(K):
                p = p - lr_local * (p - CENTRES[i])
            local.append(p)
        for i in range(3):
            mixed = W[i, i] * local[i] + sum(W[i, j] * local[j] for j in NBRS[i])
            g = x[i] - mixed
            buf[i] = mu * buf[i] + g
            x[i] = x[i] - lr * (g + mu * buf[i])
    for i in range(3):
        np.testing.assert_allclose(got[i], x[i], rtol=1e-4, atol=1e-5,
                                   err_msg=f"node {i}: decentralised outer Nesterov != per-node recursion")
    base = _gossip(_Mix(W), R, lr_local, K)
    assert not np.allclose(base[0], got[0], atol=1e-3), "fixture cannot tell outer momentum from plain gossip"
