"""Unit + numerical: FedAvg's merge on hand-made pytrees (no training), so each claim is checked
against a closed form:
  * server merge of deltas or params == sum_i n_i p_i / sum_i n_i  (outer SGD lr 1.0, R5 default)
  * outer optimiser with momentum follows the heavy-ball recursion over rounds (state persists)
  * 0 messages -> state unchanged; stale messages are accepted (R6)
  * client adopts the newest server params
"""
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from parley.aggregators import mean
from parley.algorithms import FedAvg, RoundContext
from parley.types import Message

SERVER = RoundContext(node_id=0, round=5, has_data=False, n_samples=0, in_neighbours=(1, 2, 3),
                      out_neighbours=(1, 2, 3), mixing_weights={})
CLIENT = RoundContext(node_id=1, round=5, has_data=True, n_samples=10, in_neighbours=(0,),
                      out_neighbours=(0,), mixing_weights={})


def _tree(rng):
    return {"a": jnp.asarray(rng.normal(size=(3, 2)), jnp.float32), "b": jnp.asarray(rng.normal(size=4), jnp.float32)}


@pytest.fixture
def setup():
    rng = np.random.default_rng(0)
    s, ps, n = _tree(rng), [_tree(rng) for _ in range(3)], np.array([10.0, 50.0, 200.0])
    expect = {k: sum(ni * np.asarray(p[k]) for ni, p in zip(n, ps)) / n.sum() for k in s}
    return s, ps, n, expect


def _msgs(s, ps, n, kind, rounds=(5, 5, 5)):
    if kind == "delta":
        pay = [{k: p[k] - s[k] for k in s} for p in ps]
    else:
        pay = ps
    return [Message(payload=q, sender=i + 1, round=r, n_samples=float(ni), kind=kind)
            for i, (q, ni, r) in enumerate(zip(pay, n, rounds))]


@pytest.mark.parametrize("kind", ["delta", "params"])
def test_server_merge_is_weighted_fedavg(setup, kind):
    s, ps, n, expect = setup
    algo = FedAvg()
    out = algo.merge(algo.init_state(s, None), _msgs(s, ps, n, kind), SERVER)
    for k in s:
        np.testing.assert_allclose(out.params[k], expect[k], rtol=1e-5, atol=1e-6,
                                   err_msg=f"{kind} messages: server params != weighted mean of client params")


def test_unweighted_option_and_control(setup):
    s, ps, n, expect = setup
    out = FedAvg(weighted=False).merge(FedAvg().init_state(s, None), _msgs(s, ps, n, "delta"), SERVER)
    np.testing.assert_allclose(out.params["a"], np.mean([p["a"] for p in ps], axis=0), rtol=1e-5, atol=1e-6)
    assert not np.allclose(out.params["a"], expect["a"], atol=1e-3), "fixture must separate weighted/unweighted"


def test_outer_lr_scales_step(setup):
    s, ps, n, expect = setup
    algo = FedAvg(outer_optimizer=optax.sgd(0.5))
    out = algo.merge(algo.init_state(s, None), _msgs(s, ps, n, "delta"), SERVER)
    np.testing.assert_allclose(out.params["a"], s["a"] + 0.5 * (expect["a"] - s["a"]), rtol=1e-5, atol=1e-6)


def test_outer_momentum_state_persists_across_rounds(setup):
    """Heavy ball: v_t = beta v_{t-1} + g_t, x_t = x_{t-1} - lr v_t with g_t = -aggregate_t."""
    s, ps, n, _ = setup
    beta, lr = 0.9, 0.7
    algo = FedAvg(outer_optimizer=optax.sgd(lr, momentum=beta))
    state = algo.init_state(s, None)
    rng = np.random.default_rng(1)
    x, v = {k: np.asarray(s[k], np.float64) for k in s}, {k: 0.0 for k in s}
    for _ in range(3):
        deltas = [_tree(rng) for _ in range(3)]
        msgs = [Message(payload=d, sender=i + 1, round=0, n_samples=float(n[i]), kind="delta") for i, d in enumerate(deltas)]
        state = algo.merge(state, msgs, SERVER)
        for k in s:
            g = -sum(ni * np.asarray(d[k], np.float64) for ni, d in zip(n, deltas)) / n.sum()
            v[k] = beta * v[k] + g
            x[k] = x[k] - lr * v[k]
    for k in s:
        np.testing.assert_allclose(state.params[k], x[k], rtol=1e-5, atol=1e-5, err_msg="outer momentum state lost")


def test_no_messages_is_identity_and_stale_accepted(setup):
    s, ps, n, expect = setup
    algo = FedAvg()
    st = algo.init_state(s, None)
    assert algo.merge(st, [], SERVER) is st
    assert algo.merge(st, [], CLIENT) is st
    stale = algo.merge(st, _msgs(s, ps, n, "delta", rounds=(1, 3, 5)), SERVER)
    np.testing.assert_allclose(stale.params["b"], expect["b"], rtol=1e-5, atol=1e-6)


def test_client_adopts_newest_server_params(setup):
    s, ps, n, _ = setup
    algo = FedAvg()
    st = algo.init_state(s, None)
    msgs = [Message(payload=ps[0], sender=0, round=3, kind="params"),
            Message(payload=ps[1], sender=0, round=4, kind="params")]
    out = algo.merge(st, msgs, CLIENT)
    np.testing.assert_array_equal(out.params["a"], ps[1]["a"])


def test_outgoing_kinds(setup):
    s, ps, n, _ = setup
    st = FedAvg().init_state(s, None).replace(params=ps[0])
    d, kind = FedAvg().outgoing(st, CLIENT)
    assert kind == "delta"
    np.testing.assert_allclose(d["a"], ps[0]["a"] - s["a"])
    p, kind = FedAvg(client_message="params").outgoing(st, CLIENT)
    assert kind == "params" and p is ps[0]
    p, kind = FedAvg().outgoing(st, SERVER)
    assert kind == "params", "the server always broadcasts params"


def test_aggregator_is_swappable(setup):
    """R4 hook: the server calls aggregator(deltas, weights)."""
    s, ps, n, _ = setup
    seen = {}

    def spy(updates, weights):
        seen["n"], seen["w"] = len(updates), np.asarray(weights)
        return mean(updates)

    FedAvg(aggregator=spy).merge(FedAvg().init_state(s, None), _msgs(s, ps, n, "delta"), SERVER)
    assert seen["n"] == 3 and np.array_equal(seen["w"], n)
