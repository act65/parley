"""Integration: gossip (D-PSGD) through the assembled simulator (runtime + trainer + MemoryNetwork).

Claims:
* sync D-PSGD == a hand-written oracle (K SGD steps per node with plain jax.grad on that node's
  batch stream, then X <- W X with W from the topology) on ring and complete graphs, with plain SGD
  and with momentum (the momentum buffer persists across rounds: the optimiser-state decision);
  on the complete graph every node holds the UNWEIGHTED mean (fixture: unequal silo sizes);
* simulated drops (independent per direction): with lr 0 the one-round shift of the network mean
  equals sum over one-way deliveries of W_ij (x_j - x_i) / n, read off ``network.log``;
* simulated delays + drops: stale messages are mixed, every node stays in the convex hull of the
  initial values and the nodes still reach consensus.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from parley.data import batches, make_dataset
from parley.gossip import consensus_distance
from parley.runtime import STREAM_DATA, build_spec, node_key
from parley.simulate import build_runtimes, delivery_key, run, simulate
from parley.transport.memory import MemoryNetwork


def _oracle(cfg, n_rounds, outer=None):
    """D-PSGD oracle. ``outer=(lr, mu)`` adds per-node outer Nesterov after mixing:
    g = anchor - mixed; b <- mu b + g; x <- anchor - lr (g + mu b)  (anchor = round-start params)."""
    spec = build_spec(cfg)
    n = spec.topology.n_nodes
    W = spec.topology.mixing_weights()
    ds = make_dataset(dict(cfg.data), n)
    lr, K, mu = cfg.trainer.learning_rate, cfg.local_steps, cfg.trainer.momentum
    net = spec.model.network

    def loss(p, x, y):
        return jnp.sum((net.apply(p, x) - y) ** 2) / x.shape[0]

    grad = jax.jit(jax.grad(loss))
    silos = [ds.silo(i) for i in range(n)]
    streams = [batches(node_key(cfg.seed, i, STREAM_DATA), s.x_train, s.y_train, cfg.batch_size)
               for i, s in enumerate(silos)]
    params = [spec.init_params] * n
    vel = [jax.tree.map(jnp.zeros_like, spec.init_params) for _ in range(n)]
    obuf = [jax.tree.map(lambda a: np.zeros_like(a, np.float64), spec.init_params) for _ in range(n)]
    for _ in range(n_rounds):
        anchors = [jax.tree.map(lambda a: np.asarray(a, np.float64), p) for p in params]
        half = []
        for i, it in enumerate(streams):
            p = params[i]
            for _ in range(K):
                x, y = next(it)
                g = grad(p, x, y)
                if mu:  # heavy ball, optax convention: v <- g + mu v; p <- p - lr v
                    vel[i] = jax.tree.map(lambda v, gg: gg + mu * v, vel[i], g)
                    g = vel[i]
                p = jax.tree.map(lambda a, gg: a - lr * gg, p, g)
            half.append(jax.tree.map(lambda a: np.asarray(a, np.float64), p))
        params = [jax.tree.map(lambda *ps: sum(W[i, j] * ps[j] for j in range(n)), *half) for i in range(n)]
        if outer is not None:
            olr, omu = outer
            for i in range(n):
                g = jax.tree.map(lambda a, m: a - m, anchors[i], params[i])
                obuf[i] = jax.tree.map(lambda b, gg: omu * b + gg, obuf[i], g)
                params[i] = jax.tree.map(lambda a, gg, b: a - olr * (gg + omu * b), anchors[i], g, obuf[i])
    sizes = np.array([s.n_train for s in silos], np.float64)
    return params, half, sizes


def _close(a, b, **kw):
    return all(np.allclose(x, y, **kw) for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)))


@pytest.mark.parametrize("topology, momentum", [("ring", None), ("ring", 0.9), ("complete", None)])
def test_sync_gossip_matches_dpsgd_oracle(make_cfg, topology, momentum):
    cfg = make_cfg(n_rounds=2, local_steps=3, topology={"name": topology, "n_nodes": 4},
                   algorithm={"name": "gossip"}, trainer={"name": "sgd", "learning_rate": 0.05, "momentum": momentum})
    expect, half, sizes = _oracle(cfg, 2)
    res = run(cfg)
    for i, st in enumerate(res.states):
        assert _close(st.params, expect[i], rtol=1e-4, atol=1e-6), f"{topology}: node {i} != D-PSGD oracle"
    assert all(h["n_received"] == len(rt.in_neighbours) for row in res.history for h, rt in zip(row, res.runtimes))
    assert not _close(expect[0], expect[1], rtol=1e-3, atol=1e-4) or topology == "complete", \
        "ring fixture: nodes should still disagree after 2 rounds"
    if topology == "complete":
        assert len(set(sizes)) == 4, "fixture needs unequal silo sizes"
        unweighted = jax.tree.map(lambda *ps: np.mean(ps, axis=0), *half)
        weighted = jax.tree.map(lambda *ps: sum(s * p for s, p in zip(sizes, ps)) / sizes.sum(), *half)
        for i, st in enumerate(res.states):
            assert _close(st.params, unweighted, rtol=1e-4, atol=1e-6), f"node {i} != unweighted mean"
        assert not _close(unweighted, weighted, rtol=1e-3, atol=1e-4), "fixture cannot tell weighted from unweighted"
    if momentum:
        assert any(np.abs(np.asarray(x)).max() > 0 for x in jax.tree.leaves(res.states[0].opt_state))


def _perturbed_runtimes(cfg, scale=1.0):
    """Runtimes with lr 0 (local steps leave params unchanged) and different params per node."""
    spec = build_spec(cfg)
    rts = build_runtimes(spec)
    for rt in rts:
        k = jax.random.fold_in(jax.random.PRNGKey(123), rt.node_id)
        leaves, tdef = jax.tree.flatten(rt.state.params)
        noisy = [x + scale * jax.random.normal(jax.random.fold_in(k, n), x.shape) for n, x in enumerate(leaves)]
        p = jax.tree.unflatten(tdef, noisy)
        rt.state = rt.state.replace(params=p, anchor=p)
    return spec, rts


def _flat(p):
    return np.concatenate([np.ravel(np.asarray(x, np.float64)) for x in jax.tree.leaves(p)])


@pytest.mark.slow
def test_dropped_messages_shift_mean_by_predicted_drift(make_cfg):
    cfg = make_cfg(n_rounds=1, topology={"name": "ring", "n_nodes": 6}, algorithm={"name": "gossip"},
                   trainer={"name": "sgd", "learning_rate": 0.0}, delivery={"drop_prob": 0.4})
    spec, rts = _perturbed_runtimes(cfg)
    X = np.stack([_flat(rt.state.params) for rt in rts])
    net = MemoryNetwork(6, 0, 0.4, delivery_key(cfg.seed))
    simulate(rts, 1, net)
    W = spec.topology.mixing_weights()
    delivered = {(e.sender, e.receiver) for e in net.log if e.deliver_round is not None}
    one_way = [(j, i) for (j, i) in delivered if (i, j) not in delivered]
    assert one_way and len(delivered) < 12, "fixture needs some drops and some one-way deliveries"
    predicted = sum(W[i, j] * (X[j] - X[i]) for j, i in one_way) / 6
    drift = np.stack([_flat(rt.state.params) for rt in rts]).mean(0) - X.mean(0)
    np.testing.assert_allclose(drift, predicted, atol=2e-6, err_msg="mean drift under drops != formula")
    assert np.abs(predicted).max() > 0.05


@pytest.mark.slow
def test_delays_and_drops_still_reach_consensus_within_hull(make_cfg):
    cfg = make_cfg(n_rounds=60, local_steps=1, eval_every=60, topology={"name": "ring", "n_nodes": 6},
                   algorithm={"name": "gossip"}, trainer={"name": "sgd", "learning_rate": 0.0},
                   delivery={"max_delay": 2, "drop_prob": 0.1})
    _, rts = _perturbed_runtimes(cfg)
    X0 = np.stack([_flat(rt.state.params) for rt in rts])
    d0 = consensus_distance([rt.state.params for rt in rts])
    res = simulate(rts, cfg.n_rounds, MemoryNetwork(6, 2, 0.1, delivery_key(cfg.seed)), cfg.eval_every)
    assert max(h["max_staleness"] for row in res.history for h in row) >= 1, "no stale message was mixed"
    X = np.stack([_flat(s.params) for s in res.states])
    assert np.all(X >= X0.min(0) - 1e-5) and np.all(X <= X0.max(0) + 1e-5), "left the convex hull"
    d = consensus_distance([s.params for s in res.states])
    assert d < 1e-3 * d0, f"consensus distance {d0:.3g} -> {d:.3g} after 60 rounds with delays"


def test_gossip_with_outer_nesterov_matches_oracle(make_cfg):
    """R3 x R5: a non-default outer optimiser on gossip = per-node outer Nesterov on (anchor - mixed),
    with the buffer persisting across rounds. Control: plain D-PSGD gives different params."""
    outer = {"name": "sgd", "learning_rate": 0.7, "momentum": 0.9, "nesterov": True}
    cfg = make_cfg(n_rounds=3, local_steps=3, topology={"name": "ring", "n_nodes": 4},
                   algorithm={"name": "gossip", "outer_optimizer": outer},
                   trainer={"name": "sgd", "learning_rate": 0.05})
    expect, _, _ = _oracle(cfg, 3, outer=(0.7, 0.9))
    plain, _, _ = _oracle(cfg, 3)
    res = run(cfg)
    for i, st in enumerate(res.states):
        assert _close(st.params, expect[i], rtol=1e-4, atol=1e-6), f"node {i} != gossip + outer Nesterov oracle"
    assert not _close(expect[0], plain[0], rtol=1e-3, atol=1e-5), "control: outer Nesterov must change the result"
