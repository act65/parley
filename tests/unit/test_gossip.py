"""Unit: the gossip algorithm (``parley/gossip.py``) and its registration in ``runtime.py``.

Claims: merge is the row-i weighted mix over {self} + received in-neighbours, with the weight of a
missing neighbour moved to self (hand-computed numbers, non-uniform weights so that a wrong
pairing of weight and sender is visible); of several messages from one sender only the newest is
mixed; zero messages leave the state untouched; the inner optimiser state is never touched by
merge; protocol errors (delta messages, non-neighbours, asymmetric graphs) raise; gossip builds on
ring / complete / random_regular and is refused on star and with privacy, with a clear message.
"""
import jax
import numpy as np
import pytest

from parley.algorithms import RoundContext
from parley.gossip import Gossip, consensus_distance
from parley.runtime import build_spec
from parley.types import Message, NodeState

W0 = {0: 0.5, 1: 0.3, 2: 0.2}


def _ctx(weights=W0, node_id=0, r=5):
    nb = tuple(j for j in weights if j != node_id)
    return RoundContext(node_id, r, True, 10, nb, nb, weights)


def _state(x, opt_state=None):
    return Gossip().init_state({"a": np.asarray(x, np.float64), "b": np.asarray([2 * x], np.float64)},
                               opt_state)


def _msg(sender, x, r=5, kind="params"):
    return Message({"a": np.asarray(x, np.float64), "b": np.asarray([2 * x], np.float64)}, sender, r, 1.0, kind)


def test_outgoing_sends_own_params():
    s = _state(1.5)
    payload, kind = Gossip().outgoing(s, _ctx())
    assert kind == "params" and payload is s.params


def test_full_merge_is_weighted_mix():
    s = Gossip().merge(_state(1.0), [_msg(1, 10.0), _msg(2, 100.0)], _ctx())
    expect = 0.5 * 1.0 + 0.3 * 10.0 + 0.2 * 100.0  # 23.5
    assert float(s.params["a"]) == pytest.approx(expect, abs=1e-12), "merge is not sum_j W_ij x_j"
    assert float(s.params["b"][0]) == pytest.approx(2 * expect, abs=1e-12), "second pytree leaf not mixed"


def test_missing_neighbour_weight_goes_to_self():
    """Node 2 (weight 0.2) is missing: x0 <- (0.5 + 0.2) x0 + 0.3 x1, NOT renormalised
    (0.5 x0 + 0.3 x1) / 0.8."""
    s = Gossip().merge(_state(1.0), [_msg(1, 10.0)], _ctx())
    assert float(s.params["a"]) == pytest.approx(0.7 * 1.0 + 0.3 * 10.0, abs=1e-12)
    renormalised = (0.5 * 1.0 + 0.3 * 10.0) / 0.8
    assert abs(float(s.params["a"]) - renormalised) > 0.1


def test_zero_messages_keep_state():
    st = _state(3.0, opt_state={"m": np.ones(2)})
    assert Gossip().merge(st, [], _ctx()) is st


def test_newest_message_per_sender_supersedes_older():
    msgs = [_msg(1, 10.0, r=3), _msg(1, 40.0, r=4), _msg(1, 99.0, r=2), _msg(2, 100.0, r=5)]
    s = Gossip().merge(_state(1.0), msgs, _ctx())
    assert float(s.params["a"]) == pytest.approx(0.5 + 0.3 * 40.0 + 0.2 * 100.0, abs=1e-12), \
        "should mix only sender 1's round-4 message"


def test_merge_does_not_touch_optimiser_state_or_anchor():
    opt = {"momentum": np.array([0.25, -1.0])}
    st = _state(1.0, opt_state=opt)
    s = Gossip().merge(st, [_msg(1, 10.0)], _ctx())
    assert s.opt_state is opt, "inner optimiser state must persist across rounds unchanged by merge"
    assert s.anchor is st.anchor


def test_merge_preserves_float32_dtype():
    st = Gossip().init_state({"a": jax.numpy.ones(3, jax.numpy.float32)}, None)
    m = Message({"a": jax.numpy.zeros(3, jax.numpy.float32)}, 1, 5, 1.0, "params")
    assert Gossip().merge(st, [m], _ctx()).params["a"].dtype == jax.numpy.float32


@pytest.mark.parametrize("bad, match", [
    (_msg(1, 1.0, kind="delta"), "params"),
    (_msg(7, 1.0), "not an in-neighbour"),
    (_msg(0, 1.0), "not an in-neighbour"),
])
def test_protocol_errors_raise(bad, match):
    with pytest.raises(ValueError, match=match):
        Gossip().merge(_state(1.0), [bad], _ctx())


def test_asymmetric_graph_without_weights_raises():
    with pytest.raises(ValueError, match="symmetric"):
        Gossip().merge(_state(1.0), [_msg(1, 1.0)], _ctx(weights={}))


def test_consensus_distance_closed_form():
    xs = [{"a": np.array([0.0, 0.0]), "b": np.array(1.0)}, {"a": np.array([2.0, 0.0]), "b": np.array(3.0)}]
    # mean = ([1, 0], 2); each node is at squared distance 1 + 1 = 2
    assert consensus_distance(xs) == pytest.approx(2.0)
    assert consensus_distance([xs[0], xs[0]]) == 0.0


@pytest.mark.parametrize("topo", [{"name": "ring", "n_nodes": 5}, {"name": "complete", "n_nodes": 4},
                                  {"name": "random_regular", "n_nodes": 6, "degree": 3}])
def test_gossip_builds_on_symmetric_topologies(make_cfg, topo):
    spec = build_spec(make_cfg(topology=topo, algorithm={"name": "gossip"}))
    assert isinstance(spec.algorithm, Gossip)
    assert spec.topology.data_nodes() == list(range(topo["n_nodes"])), "every gossip node holds data"


def test_gossip_on_star_refused_with_reason(make_cfg):
    with pytest.raises(ValueError, match="data-less server"):
        build_spec(make_cfg(algorithm={"name": "gossip"}))


def test_gossip_with_privacy_refused(make_cfg):
    with pytest.raises(ValueError, match="gossip sends params"):
        build_spec(make_cfg(topology={"name": "ring"}, algorithm={"name": "gossip"}, privacy={"enabled": True}))


def test_unknown_algorithm_lists_gossip(make_cfg):
    with pytest.raises(ValueError, match="fedavg or gossip"):
        build_spec(make_cfg(algorithm={"name": "dsgd"}))


def test_gossip_outer_optimizer_wiring(make_cfg):
    from parley.outer import NodeOuterStep
    ring = {"name": "ring", "n_nodes": 4}
    sgd1 = {"name": "sgd", "learning_rate": 1.0}
    nest = {"name": "sgd", "learning_rate": 0.7, "momentum": 0.9, "nesterov": True}
    assert isinstance(build_spec(make_cfg(topology=ring, algorithm={"name": "gossip", "outer_optimizer": sgd1})).algorithm, Gossip), \
        "outer sgd(1.0) is the identity: plain Gossip expected"
    alg = build_spec(make_cfg(topology=ring, algorithm={"name": "gossip", "outer_optimizer": nest})).algorithm
    assert isinstance(alg, NodeOuterStep), "non-default outer optimiser must wrap gossip in NodeOuterStep"
