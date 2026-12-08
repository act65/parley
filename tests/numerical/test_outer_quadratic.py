"""Numerical claim: with infrequent communication (K = 50 local GD steps per round) on
heterogeneous quadratics, the DiLoCo outer optimiser (Nesterov, lr 0.7, momentum 0.9) reaches a
target loss in fewer rounds than plain FedAvg (outer SGD lr 1) — and where that stops being true.

Problem: 4 clients, f_i(x) = 0.5 (x - c_i)^T A_i (x - c_i) in d = 20, A_i = Q_i diag(lambda * u_i) Q_i^T
with lambda log-spaced over [1e-3, 1], u_i ~ U(0.5, 1.5), random rotations Q_i, c_i ~ N(0, 9 I);
weights n = 1, 2, 3, 6. Clients run K exact GD steps, so their message is the closed form
delta_i(x) = (I - eta A_i)^K (x - c_i) + c_i - x; the server is the real ``FedAvg.merge``.

All outer optimisers that converge share the FedAvg fixed point x_fp (where the weighted mean
delta is zero; client drift puts it off the global optimum), so the target is relative to it:
    rounds until  F(x) - F(x_fp) <= 0.01 (F(x0) - F(x_fp)),  F = sum_i w_i f_i.

Measured on devbox (2026-12-08, float32 server, budget 150 rounds), rounds to target:
    eta = 0.01 (local training far from converged; the claim's regime), seeds 0-3:
        FedAvg 43 / 79 / 83 / 73      Nesterov 20 / 25 / 28 / 21
    eta = 0.5 (local training converges each round), seed 0:
        FedAvg 3                       Nesterov 4   -> outer momentum does NOT help here:
    when each round's local work nearly solves the client problems, FedAvg contracts to x_fp in a
    few rounds and outer momentum overshoots the stiff directions.
The claim is pinned at eta = 0.01; the eta = 0.5 boundary is pinned too, so a change that
silently alters either regime is caught. Control that must fail: outer lr 0 never reaches target.
"""
import dataclasses

import jax.numpy as jnp
import numpy as np
import optax
import pytest

from parley.algorithms import FedAvg, RoundContext
from parley.types import Message

D, K, BUDGET, EPS = 20, 50, 150, 1e-2
WEIGHTS = np.array([1.0, 2.0, 3.0, 6.0])
SERVER = RoundContext(0, 0, False, 0, (1, 2, 3, 4), (1, 2, 3, 4), {})
DILOCO = optax.sgd(0.7, momentum=0.9, nesterov=True)


def _problem(seed, eta):
    rng = np.random.default_rng(seed)
    lam = np.logspace(0, -3, D)
    A, C = [], []
    for _ in WEIGHTS:
        Q, _ = np.linalg.qr(rng.normal(size=(D, D)))
        A.append(Q @ np.diag(lam * rng.uniform(0.5, 1.5, D)) @ Q.T)
        C.append(3 * rng.normal(size=D))
    M = [np.linalg.matrix_power(np.eye(D) - eta * a, K) for a in A]
    w = WEIGHTS / WEIGHTS.sum()
    I = np.eye(D)
    x_fp = np.linalg.solve(sum(wi * (I - m) for wi, m in zip(w, M)),
                           sum(wi * (I - m) @ c for wi, m, c in zip(w, M, C)))
    return A, C, M, w, x_fp


def _loss(x, A, C, w):
    return sum(wi * 0.5 * (x - c) @ a @ (x - c) for wi, a, c in zip(w, A, C))


def _rounds_to_target(opt, seed, eta):
    A, C, M, w, x_fp = _problem(seed, eta)
    f_fp, f0 = _loss(x_fp, A, C, w), _loss(np.zeros(D), A, C, w)
    algo = FedAvg(outer_optimizer=opt)
    st = algo.init_state({"x": jnp.zeros(D, jnp.float32)}, None)
    for r in range(BUDGET):
        x = np.asarray(st.params["x"], np.float64)
        if _loss(x, A, C, w) - f_fp <= EPS * (f0 - f_fp):
            return r
        msgs = [Message({"x": jnp.asarray(c + m @ (x - c) - x, jnp.float32)}, i + 1, r, float(WEIGHTS[i]), "delta")
                for i, (m, c) in enumerate(zip(M, C))]
        st = algo.merge(st, msgs, dataclasses.replace(SERVER, round=r))
    return None


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_fixed_point_has_drift_but_meets_a_global_target(seed):
    """Fixture check at eta = 0.01: client drift is real (x_fp != x*), yet small enough that
    reaching the x_fp-relative target also means F(x) - F* <= 2 EPS (F0 - F*): the target is a
    target on the global loss too. Measured drift gap 4.6e-4 .. 1.2e-3 of F0 - F*."""
    A, C, M, w, x_fp = _problem(seed, 0.01)
    H = sum(wi * a for wi, a in zip(w, A))
    x_star = np.linalg.solve(H, sum(wi * a @ c for wi, a, c in zip(w, A, C)))
    f_star, f_fp, f0 = (_loss(x, A, C, w) for x in (x_star, x_fp, np.zeros(D)))
    drift = (f_fp - f_star) / (f0 - f_star)
    assert 1e-5 < drift < EPS / 5, f"seed {seed}: drift gap {drift:.2e}"


@pytest.mark.slow
@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_outer_nesterov_needs_fewer_rounds_than_fedavg(seed):
    fedavg = _rounds_to_target(optax.sgd(1.0), seed, 0.01)
    nest = _rounds_to_target(DILOCO, seed, 0.01)
    assert fedavg is not None and nest is not None, f"budget {BUDGET} too small: fedavg {fedavg}, nesterov {nest}"
    assert nest <= 0.67 * fedavg, f"seed {seed}: Nesterov {nest} rounds vs FedAvg {fedavg} (claimed <= 0.67x)"


@pytest.mark.slow
def test_boundary_outer_momentum_does_not_help_when_local_training_converges():
    """Pinned negative result (see module docstring): eta = 0.5, seed 0."""
    fedavg = _rounds_to_target(optax.sgd(1.0), 0, 0.5)
    nest = _rounds_to_target(DILOCO, 0, 0.5)
    assert fedavg is not None and nest is not None and nest >= fedavg, (fedavg, nest)


def test_dead_outer_optimizer_never_reaches_target():
    assert _rounds_to_target(optax.sgd(0.0), 0, 0.01) is None
