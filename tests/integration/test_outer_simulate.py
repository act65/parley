"""Integration: outer optimisers and staleness weighting through the simulator, built from config.

A spy wraps the configured algorithm and records, for the server, the messages it merged and
the round. The server's final params are then recomputed from those records by a numpy oracle,
so the test checks the whole wiring (config -> build_algorithm -> runtime ctx.round -> merge)
at experiment-like settings: DiLoCo (inner AdamW, outer Nesterov 0.7/0.9) and asynchronous
delivery with polynomial staleness weighting.
"""
import dataclasses

import jax
import numpy as np
import pytest

from parley.runtime import build_spec
from parley.simulate import build_runtimes, delivery_key, run, simulate
from parley.transport.memory import MemoryNetwork

DILOCO = {"outer_optimizer": {"name": "sgd", "learning_rate": 0.7, "momentum": 0.9, "nesterov": True}}
ADAMW = {"name": "adamw", "learning_rate": 0.01, "weight_decay": 0.1}


class _Spy:
    def __init__(self, base):
        self.base, self.calls = base, []

    def init_state(self, params, opt_state):
        return self.base.init_state(params, opt_state)

    def outgoing(self, state, ctx):
        return self.base.outgoing(state, ctx)

    def merge(self, state, messages, ctx):
        if not ctx.has_data:
            self.calls.append((ctx.round, list(messages)))
        return self.base.merge(state, messages, ctx)


def _run_spied(cfg):
    spec = build_spec(cfg)
    spy = _Spy(spec.algorithm)
    spec = dataclasses.replace(spec, algorithm=spy)
    d = cfg.delivery
    net = MemoryNetwork(spec.topology.n_nodes, d.max_delay, d.drop_prob, delivery_key(cfg.seed))
    res = simulate(build_runtimes(spec), cfg.n_rounds, net)
    return res, spy.calls, spec.init_params


def _np(t):
    return jax.tree.map(lambda a: np.asarray(a, np.float64), t)


def _replay(x, calls, step):
    """Oracle: x <- step(x, aggregated delta, state) over the recorded server rounds."""
    state = None
    for r, msgs in calls:
        if not msgs:
            continue
        x, state = step(x, r, msgs, state)
    return x


def _wmean(x, r, msgs, f=lambda s: 1.0):
    n = np.array([m.n_samples for m in msgs])
    out = jax.tree.map(np.zeros_like, x)
    for ni, m in zip(n, msgs):
        out = jax.tree.map(lambda o, d: o + ni * f(r - m.round) * np.asarray(d, np.float64), out, m.payload)
    return jax.tree.map(lambda o: o / n.sum(), out)


def _close(a, b, **kw):
    return all(np.allclose(x, y, **kw) for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)))


def test_diloco_from_config_matches_nesterov_replay(make_cfg):
    cfg = make_cfg(n_rounds=4, local_steps=5, trainer=ADAMW, algorithm=DILOCO)
    res, calls, p0 = _run_spied(cfg)
    lr, mu = 0.7, 0.9

    def step(x, r, msgs, buf):
        g = jax.tree.map(np.negative, _wmean(x, r, msgs))
        buf = g if buf is None else jax.tree.map(lambda b, g: mu * b + g, buf, g)
        return jax.tree.map(lambda x, g, b: x - lr * (g + mu * b), x, g, buf), buf

    expect = _replay(_np(p0), calls, step)
    assert len(calls) == 4 and all(len(m) == 3 for _, m in calls)
    assert _close(res.states[0].params, expect, rtol=1e-4, atol=1e-6), "DiLoCo server != Nesterov replay"
    # clients adopted the server's params; their inner AdamW step count kept growing (keep policy)
    assert _close(res.states[1].params, res.states[0].params, rtol=0, atol=0)
    assert int(res.states[1].opt_state[0].count) == 4 * 5, "inner AdamW state was reset between rounds"
    # control: plain FedAvg from the same config differs
    plain = run(make_cfg(n_rounds=4, local_steps=5, trainer=ADAMW))
    assert not _close(plain.states[0].params, res.states[0].params, rtol=1e-3, atol=1e-4)


def test_inner_state_reset_in_pipeline(make_cfg):
    res = run(make_cfg(n_rounds=3, local_steps=5, trainer=ADAMW, algorithm={"inner_state": "reset"}))
    assert int(res.states[1].opt_state[0].count) == 0, "reset policy: state re-initialised at adoption"
    assert np.all(np.asarray(jax.tree.leaves(res.states[1].opt_state[0].mu)[0]) == 0)


@pytest.mark.parametrize("name", ["polynomial", "hinge"])
def test_async_staleness_weighting_matches_replay(make_cfg, name):
    a, b = (1.0, 0) if name == "hinge" else (0.5, 4)
    cfg = make_cfg(n_rounds=8, eval_every=8, delivery={"max_delay": 3, "drop_prob": 0.1},
                   algorithm={"staleness": {"name": name, "a": a, "b": b}})
    res, calls, p0 = _run_spied(cfg)
    f = (lambda s: (1 + s) ** -a) if name == "polynomial" else (lambda s: 1.0 if s <= b else 1 / (a * (s - b) + 1))
    stale = [r - m.round for r, ms in calls for m in ms]
    assert max(stale) >= 2 and min(stale) == 0, f"fixture needs fresh and stale messages, got {sorted(set(stale))}"

    def step(x, r, msgs, _):
        return jax.tree.map(np.add, x, _wmean(x, r, msgs, f)), None

    expect = _replay(_np(p0), calls, step)
    assert _close(res.states[0].params, expect, rtol=1e-4, atol=1e-6), f"{name}: server != staleness replay"
    unweighted = _replay(_np(p0), calls, lambda x, r, ms, _: (jax.tree.map(np.add, x, _wmean(x, r, ms)), None))
    assert not _close(unweighted, expect, rtol=1e-3, atol=1e-5), "fixture cannot tell weighted from constant"


@pytest.mark.parametrize("name", ["polynomial", "hinge"])
def test_sync_staleness_is_bitwise_plain_fedavg(make_cfg, name):
    base = run(make_cfg(n_rounds=3))
    other = run(make_cfg(n_rounds=3, algorithm={"staleness": {"name": name}}))
    for sa, sb in zip(base.states, other.states):
        for x, y in zip(jax.tree.leaves(sa.params), jax.tree.leaves(sb.params)):
            assert np.array_equal(x, y), "all-fresh staleness weighting changed synchronous FedAvg"


@pytest.mark.parametrize("outer", [
    {"name": "fedadam", "learning_rate": 0.03},
    {"name": "fedyogi", "learning_rate": 0.03},
])
def test_adaptive_outer_runs_from_config_and_round0_step(make_cfg, outer):
    """Round 0: m = (1-b1) D, v = b2 tau^2 + (1-b2) D^2  ->  x1 = x0 + lr m / (sqrt(v) + tau)
    (Yogi: v = tau^2 + (1-b2) D^2 when D^2 > tau^2) from the recorded aggregate D."""
    cfg = make_cfg(n_rounds=1, algorithm={"outer_optimizer": outer})
    res, calls, p0 = _run_spied(cfg)
    x0, tau, b1, b2, lr = _np(p0), 1e-3, 0.9, 0.99, outer["learning_rate"]
    D = _wmean(x0, 0, calls[0][1])

    def one(x, d):
        if outer["name"] == "fedadam":
            v = b2 * tau**2 + (1 - b2) * d**2
        else:
            v = tau**2 - (1 - b2) * d**2 * np.sign(tau**2 - d**2)
        return x + lr * (1 - b1) * d / (np.sqrt(v) + tau)

    assert _close(res.states[0].params, jax.tree.map(one, x0, D), rtol=1e-4, atol=1e-6)
