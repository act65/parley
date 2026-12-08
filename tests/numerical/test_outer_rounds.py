"""Numerical: full simulated rounds with every inner optimiser and both inner-state policies.

Oracle: each client runs K hand-written optimiser steps (sgd, heavy-ball momentum, Adam, AdamW
written out in jax.numpy from their textbook equations; independent of optax) on the same
minibatch stream; the server takes the sample-weighted mean of client params. With
``inner_state=keep`` each client carries its optimiser state (Adam moments and step count,
momentum buffer) from round to round; with ``reset`` it starts fresh every round.

Claims:
  * outer SGD lr 1.0 reproduces plain FedAvg for every inner optimiser (R5 default);
  * inner state is kept across rounds by default and reset only with ``inner_state=reset``
    (control: on this fixture keep != reset for every stateful optimiser).
"""
import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from parley.data import batches, make_dataset
from parley.runtime import STREAM_DATA, build_spec, node_key
from parley.simulate import build_runtimes, simulate
from parley.transport.memory import MemoryNetwork

INNER = {
    "sgd": {"name": "sgd", "learning_rate": 0.02},
    "momentum": {"name": "sgd", "learning_rate": 0.02, "momentum": 0.9},
    "nesterov": {"name": "sgd", "learning_rate": 0.02, "momentum": 0.9, "nesterov": True},
    "adam": {"name": "adam", "learning_rate": 0.01},
    "adamw": {"name": "adamw", "learning_rate": 0.01, "weight_decay": 0.1},
}


def _hand_opt(t):
    lr, mu, nest = t["learning_rate"], t.get("momentum"), t.get("nesterov", False)
    b1, b2, eps, wd = 0.9, 0.999, 1e-8, t.get("weight_decay", 0.0)

    def init(p):
        z = jax.tree.map(jnp.zeros_like, p)
        return {"n": 0, "m": z, "v": z}

    def step(p, g, s):
        if t["name"] == "sgd":
            if mu is None:
                return jax.tree.map(lambda p, g: p - lr * g, p, g), s
            m = jax.tree.map(lambda m, g: mu * m + g, s["m"], g)
            d = jax.tree.map(lambda m, g: g + mu * m, m, g) if nest else m
            return jax.tree.map(lambda p, d: p - lr * d, p, d), {**s, "m": m}
        n = s["n"] + 1
        m = jax.tree.map(lambda m, g: b1 * m + (1 - b1) * g, s["m"], g)
        v = jax.tree.map(lambda v, g: b2 * v + (1 - b2) * g * g, s["v"], g)
        upd = jax.tree.map(lambda m, v: (m / (1 - b1**n)) / (jnp.sqrt(v / (1 - b2**n)) + eps), m, v)
        return jax.tree.map(lambda p, u: p - lr * (u + wd * p), p, upd), {"n": n, "m": m, "v": v}

    return init, step


def _oracle(cfg, n_rounds, reset):
    spec = build_spec(cfg)
    ds = make_dataset(dict(cfg.data), 3)
    net = spec.model.network
    grad = jax.jit(jax.grad(lambda p, x, y: jnp.sum((net.apply(p, x) - y) ** 2) / x.shape[0]))
    init, step = _hand_opt(dataclasses.asdict(cfg.trainer))
    silos = [ds.silo(i) for i in range(3)]
    streams = [batches(node_key(cfg.seed, i + 1, STREAM_DATA), s.x_train, s.y_train, cfg.batch_size)
               for i, s in enumerate(silos)]
    n = np.array([s.n_train for s in silos], np.float64)
    server = spec.init_params
    states = [init(server) for _ in silos]
    for _ in range(n_rounds):
        clients = []
        for i, it in enumerate(streams):
            p, s = server, (init(server) if reset else states[i])
            for _ in range(cfg.local_steps):
                x, y = next(it)
                p, s = step(p, grad(p, x, y), s)
            states[i] = s
            clients.append(p)
        server = jax.tree.map(lambda *ps: sum(ni * np.asarray(pi, np.float64) for ni, pi in zip(n, ps)) / n.sum(), *clients)
    return server


def _close(a, b, **kw):
    return all(np.allclose(x, y, **kw) for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)))


@pytest.mark.parametrize("policy", ["keep", "reset"])
@pytest.mark.parametrize("inner", list(INNER))
def test_outer_sgd1_is_fedavg_for_every_inner_optimizer(make_cfg, inner, policy):
    cfg = make_cfg(n_rounds=3, local_steps=3, trainer=INNER[inner], algorithm={"inner_state": policy})
    res = simulate(build_runtimes(build_spec(cfg)), cfg.n_rounds, MemoryNetwork(4))
    expect = _oracle(cfg, 3, reset=policy == "reset")
    for i, st in enumerate(res.states):
        assert _close(st.params, expect, rtol=2e-4, atol=2e-6), \
            f"{inner}/{policy}: node {i} params != hand-written FedAvg with that inner optimiser"
    if inner != "sgd":
        other = _oracle(cfg, 3, reset=policy != "reset")
        assert not _close(other, expect, rtol=1e-3, atol=1e-5), f"{inner}: fixture cannot tell keep from reset"
