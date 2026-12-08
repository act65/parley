"""Numerical: full simulated FedAvg rounds against an independent oracle.

Oracle: for each client, K hand-written SGD steps (independent loss, plain jax.grad) on the same
minibatch stream, then the sample-weighted mean of client params; clients restart from it next
round. Fixture: unequal silo sizes, so a wrong weighting (or no weighting) is visible.
Claims: R1 round structure, sync star FedAvg == the textbook algorithm; delta and params messages
agree; outer SGD lr 1.0 (R5 default) reproduces it; the same message goes to every out-neighbour.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from parley.data import batches, make_dataset
from parley.runtime import STREAM_DATA, build_spec, node_key
from parley.simulate import build_runtimes, simulate
from parley.transport.memory import MemoryNetwork


def _oracle(cfg, n_rounds):
    spec = build_spec(cfg)
    ds = make_dataset(dict(cfg.data), 3)
    lr, K = cfg.trainer.learning_rate, cfg.local_steps
    net = spec.model.network

    def loss(p, x, y):
        return jnp.sum((net.apply(p, x) - y) ** 2) / x.shape[0]

    grad = jax.jit(jax.grad(loss))
    silos = [ds.silo(i) for i in range(3)]
    streams = [batches(node_key(cfg.seed, i + 1, STREAM_DATA), s.x_train, s.y_train, cfg.batch_size)
               for i, s in enumerate(silos)]
    n = np.array([s.n_train for s in silos], np.float64)
    server = spec.init_params
    unweighted = None
    for _ in range(n_rounds):
        clients = []
        for it in streams:
            p = server
            for _ in range(K):
                x, y = next(it)
                p = jax.tree.map(lambda a, g: a - lr * g, p, grad(p, x, y))
            clients.append(p)
        unweighted = jax.tree.map(lambda *ps: np.mean(np.stack(ps), axis=0), *clients)
        server = jax.tree.map(lambda *ps: sum(ni * np.asarray(pi, np.float64) for ni, pi in zip(n, ps)) / n.sum(), *clients)
    return server, unweighted, n


def _sim(cfg):
    spec = build_spec(cfg)
    return simulate(build_runtimes(spec), cfg.n_rounds, MemoryNetwork(4))


def _close(a, b, **kw):
    return all(np.allclose(x, y, **kw) for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)))


@pytest.mark.parametrize("message", ["delta", "params"])
def test_sync_star_fedavg_matches_oracle(make_cfg, message):
    cfg = make_cfg(n_rounds=2, local_steps=3, algorithm={"client_message": message})
    expect, unweighted, n = _oracle(cfg, 2)
    assert len(set(n)) == 3, "fixture needs unequal silo sizes"
    res = _sim(cfg)
    for i, st in enumerate(res.states):
        assert _close(st.params, expect, rtol=1e-4, atol=1e-6), f"node {i} params != weighted FedAvg oracle"
    assert not _close(expect, unweighted, rtol=1e-3, atol=1e-4), "fixture cannot tell weighted from unweighted"


def test_outer_lr_other_than_one_is_not_fedavg(make_cfg):
    """Control for the R5 default: the outer step really is applied."""
    cfg = make_cfg(n_rounds=1, algorithm={"outer_optimizer": {"name": "sgd", "learning_rate": 0.5}})
    expect, _, _ = _oracle(cfg, 1)
    res = _sim(cfg)
    assert not _close(res.states[0].params, expect, rtol=1e-3, atol=1e-4)
    p0 = build_spec(cfg).init_params
    half = jax.tree.map(lambda a, b: a + 0.5 * (np.asarray(b) - np.asarray(a)), p0, expect)
    assert _close(res.states[0].params, half, rtol=1e-4, atol=1e-6)


def test_one_message_object_per_sender_and_round(make_cfg):
    """Privacy noise must not be re-drawn per neighbour: each (sender, round) sends ONE message."""
    cfg = make_cfg(n_rounds=2, privacy={"enabled": True, "clip_norm": 0.1, "noise_multiplier": 1.0})
    spec = build_spec(cfg)
    net = MemoryNetwork(4)
    sent = {}
    post = net.post

    def spy(sender, receiver, message):
        sent.setdefault((sender, message.round), set()).add(id(message))
        post(sender, receiver, message)

    net.post = spy
    simulate(build_runtimes(spec), 2, net)
    assert all(len(ids) == 1 for ids in sent.values())
    assert len([e for e in net.log if e.sender == 0]) == 2 * 3, "server must broadcast to all 3 clients"
