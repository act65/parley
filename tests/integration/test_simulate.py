"""Integration: the simulator end to end — determinism, privacy and attack in the outgoing
pipeline (R7, R4), simulated asynchrony (R6), and a sanity-level learning claim with controls."""
import jax
import numpy as np
import pytest

from parley import attacks
from parley.data import batches, make_dataset
from parley.runtime import STREAM_DATA, NodeRuntime, build_spec, node_key
from parley.simulate import build_runtimes, run, simulate
from parley.transport.memory import MemoryNetwork


def _flat(t):
    return np.concatenate([np.ravel(np.asarray(x)) for x in jax.tree.leaves(t)])


def test_same_seed_same_params_different_seed_different(make_cfg):
    a, b = run(make_cfg()), run(make_cfg())
    for sa, sb in zip(a.states, b.states):
        assert np.array_equal(_flat(sa.params), _flat(sb.params)), "simulation is not deterministic"
    c = run(make_cfg(seed=1))
    assert not np.allclose(_flat(a.states[0].params), _flat(c.states[0].params))


def test_history_records_rounds_and_metrics(make_cfg):
    res = run(make_cfg(n_rounds=3))
    assert len(res.history) == 3 and all(len(row) == 4 for row in res.history)
    server, client = res.history[-1][0], res.history[-1][1]
    assert server["n_received"] == 3 and server["senders"] == [1, 2, 3]
    assert "central_mse" in server and "local_mse" in client and "train_loss" in client


# ---- privacy in the pipeline (R7) -----------------------------------------------------------

WIDE = {"name": "mlp", "depth": 2, "width": 128}  # ~640 params: enough samples for noise statistics

def _client_message(cfg, node=1):
    spec = build_spec(cfg)
    ds = make_dataset(dict(cfg.data), 3)
    rt = NodeRuntime(spec, node, ds)
    rt.local_phase(0)
    return rt.outgoing(0), rt


def test_privacy_noise_scale_on_real_messages(make_cfg):
    sigma, C = 2.0, 1e4  # C huge: clipping inactive, so (noisy - clean) is pure noise
    clean, _ = _client_message(make_cfg(model=WIDE))
    noisy, _ = _client_message(make_cfg(model=WIDE, privacy={"enabled": True, "clip_norm": C, "noise_multiplier": sigma}))
    noise = _flat(noisy.payload) - _flat(clean.payload)
    se = sigma * C / np.sqrt(2 * noise.size)
    assert abs(noise.std() - sigma * C) < 5 * se, f"noise std {noise.std():.1f} vs sigma*C = {sigma * C}"


def test_privacy_clips_real_update_to_C(make_cfg):
    clean, _ = _client_message(make_cfg())
    C = 0.1 * np.linalg.norm(_flat(clean.payload))
    clipped, _ = _client_message(make_cfg(privacy={"enabled": True, "clip_norm": float(C), "noise_multiplier": 0.0}))
    assert np.linalg.norm(_flat(clipped.payload)) == pytest.approx(C, rel=1e-4)
    cos = _flat(clipped.payload) @ _flat(clean.payload) / (C * np.linalg.norm(_flat(clean.payload)))
    assert cos == pytest.approx(1.0, abs=1e-5)


def test_privacy_noise_fresh_each_round_and_independent_across_nodes(make_cfg):
    """Reusing a noise draw across rounds (or nodes) lets an observer difference it away."""
    cfg = make_cfg(model=WIDE, privacy={"enabled": True, "clip_norm": 1e-8, "noise_multiplier": 1e8})  # ~ pure N(0,1)
    m1, rt1 = _client_message(cfg, node=1)
    m1b = rt1.outgoing(1)  # same state, next round
    m2, _ = _client_message(cfg, node=2)
    a, b, c = _flat(m1.payload), _flat(m1b.payload), _flat(m2.payload)
    tol = 5 / np.sqrt(a.size)  # 5 standard errors of a null correlation
    assert abs(np.corrcoef(a, b)[0, 1]) < tol, "noise repeated across rounds"
    assert abs(np.corrcoef(a, c)[0, 1]) < tol, "noise shared across nodes"


def test_privacy_not_applied_to_server_and_refuses_params_messages(make_cfg):
    cfg = make_cfg(privacy={"enabled": True, "clip_norm": 1e-6, "noise_multiplier": 0.0})
    spec = build_spec(cfg)
    rt = NodeRuntime(spec, 0, make_dataset(dict(cfg.data), 3))
    m = rt.outgoing(0)
    assert np.array_equal(_flat(m.payload), _flat(spec.init_params)), "server broadcast must not be clipped"
    with pytest.raises(ValueError, match="delta"):
        build_spec(make_cfg(privacy={"enabled": True}, algorithm={"client_message": "params"}))


# ---- Byzantine hook (R4) --------------------------------------------------------------------

@pytest.fixture
def flip_attack(monkeypatch):
    calls = []

    def factory(scale=-1.0):
        def attack(key, var, ctx):
            calls.append(ctx)
            return jax.tree.map(lambda x: scale * x, var)
        return attack

    monkeypatch.setitem(attacks.ATTACKS, "flip", factory)
    return calls


def _messages(cfg):
    spec = build_spec(cfg)
    net = MemoryNetwork(4)
    sent, post = {}, net.post

    def spy(s, r, m):
        sent[(s, m.round)] = m
        post(s, r, m)

    net.post = spy
    res = simulate(build_runtimes(spec), cfg.n_rounds, net)
    return res, sent


def test_attack_applied_only_to_byzantine_and_server_sees_it(make_cfg, flip_attack):
    honest, hm = _messages(make_cfg(n_rounds=1))
    byz, bm = _messages(make_cfg(n_rounds=1, attack={"name": "flip", "byzantine": [2]}))
    assert [c.node_id for c in flip_attack] == [2] and flip_attack[0].kind == "delta"
    for i in (1, 3):
        assert np.array_equal(_flat(hm[(i, 0)].payload), _flat(bm[(i, 0)].payload)), f"honest node {i} was altered"
    d2 = _flat(hm[(2, 0)].payload)
    np.testing.assert_allclose(_flat(bm[(2, 0)].payload), -d2, rtol=1e-6)
    n = np.array([hm[(i, 0)].n_samples for i in (1, 2, 3)])
    expect = _flat(honest.states[0].params) - 2 * n[1] / n.sum() * d2
    np.testing.assert_allclose(_flat(byz.states[0].params), expect, rtol=1e-4, atol=1e-6)


# ---- asynchrony (R6) ------------------------------------------------------------------------

def test_all_dropped_server_never_moves_clients_train_alone(make_cfg):
    cfg = make_cfg(n_rounds=3, delivery={"drop_prob": 1.0})
    res = run(cfg)
    spec = build_spec(cfg)
    assert np.array_equal(_flat(res.states[0].params), _flat(spec.init_params))
    assert all(row[0]["n_received"] == 0 for row in res.history)
    # client 1 == 9 local steps from init with no communication
    ds = make_dataset(dict(cfg.data), 3)
    s = ds.silo(0)
    it = batches(node_key(cfg.seed, 1, STREAM_DATA), s.x_train, s.y_train, cfg.batch_size)
    p, o = spec.init_params, spec.trainer.init_opt_state(spec.init_params)
    for _ in range(3):
        xs, ys = zip(*(next(it) for _ in range(cfg.local_steps)))
        p, o, _ = spec.trainer.local_update(p, o, np.stack(xs), np.stack(ys))
    np.testing.assert_allclose(_flat(res.states[1].params), _flat(p), rtol=1e-6)


def test_delays_produce_stale_and_empty_rounds_deterministically(make_cfg):
    cfg = make_cfg(n_rounds=8, eval_every=8, delivery={"max_delay": 2, "drop_prob": 0.2})
    a, b = run(cfg), run(cfg)
    stale = [row[0]["max_staleness"] for row in a.history]
    counts = [row[0]["n_received"] for row in a.history]
    assert max(stale) > 0, "max_delay=2 should deliver some stale messages"
    assert len(set(counts)) > 1, "server should see varying numbers of messages"
    assert [e.deliver_round for e in a.network.log] == [e.deliver_round for e in b.network.log]
    assert np.array_equal(_flat(a.states[0].params), _flat(b.states[0].params))
    assert np.all(np.isfinite(_flat(a.states[0].params)))


# ---- learning sanity (claim 8) --------------------------------------------------------------

@pytest.mark.slow
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_fedavg_beats_every_silo_alone_on_pooled_heldout(make_cfg, seed):
    """Covariate-shifted silos (alpha=0.05: each silo sees mostly one input cluster) with a sine
    target: a model trained on one silo cannot extrapolate to the other clusters; FedAvg sees all.
    Same optimiser steps per client in both arms. Control: the untrained init must be far worse.

    Measured on devbox 2026-12-08 (R=20, K=10, lr=0.01), FedAvg / best-silo-alone pooled MSE:
    alpha=0.05, seeds 0-4: 0.14, 0.52, 0.72, 0.18, 0.35.  At alpha=0.1 one silo can span most
    clusters and match FedAvg (seed 4: 1.02), and with the legacy *linear* target a single silo
    extrapolates and wins outright, so neither is a discriminating fixture for this claim.
    """
    data = {"name": "fesimple", "n_components": 3, "dims": 4, "alpha": 0.05, "target": "sine",
            "label_shift": 0.0, "seed": seed}
    R, K = 20, 10
    cfg = make_cfg(seed=seed, n_rounds=R, local_steps=K, batch_size=16, eval_every=R, data=data,
                   model={"name": "mlp", "depth": 3, "width": 32})
    res = run(cfg)
    fed = res.history[-1][0]["central_mse"]
    spec = build_spec(cfg)
    ds = make_dataset(data, 3)
    xc, yc = ds.central_test()
    init = spec.trainer.evaluate(spec.init_params, xc, yc)["mse"]
    alone = []
    for i in range(3):
        s = ds.silo(i)
        it = batches(node_key(seed, i + 1, STREAM_DATA), s.x_train, s.y_train, 16)
        p, o = spec.init_params, spec.trainer.init_opt_state(spec.init_params)
        for _ in range(R):
            xs, ys = zip(*(next(it) for _ in range(K)))
            p, o, _ = spec.trainer.local_update(p, o, np.stack(xs), np.stack(ys))
        alone.append(spec.trainer.evaluate(p, xc, yc)["mse"])
    assert fed < 0.8 * min(alone), f"FedAvg pooled MSE {fed:.3f} vs silos alone {np.round(alone, 3)}"
    assert fed < 0.3 * init, f"FedAvg {fed:.3f} vs untrained control {init:.3f}"
