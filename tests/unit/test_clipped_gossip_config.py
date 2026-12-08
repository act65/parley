"""Unit: ClippedGossip construction / config surface, and the ``relative_to_anchor`` attack option.

Claims: ``algorithm.gossip_rule=clipped`` builds ``ClippedGossip`` with ``tau`` / ``tau_rule`` /
``delta`` from ``algorithm.aggregator_kwargs`` (the surface the demo uses), ``mix`` (default)
builds ``Gossip``, an unknown rule or kwarg raises, fixed tau needs tau > 0, an outer optimiser
wraps it; merge keeps its contract (zero messages -> same state, newest per sender, missing
weight on self at tau = inf); hand-computed clip of a single far neighbour.
``relative_to_anchor``: sign flip sends 2 anchor - x, scaling anchor + c (x - anchor), gaussian
anchor + noise; refused for delta messages, without an anchor and for omniscient attacks; the
runtime passes the round-start params as the anchor.
"""
import jax
import numpy as np
import pytest

from parley.algorithms import RoundContext
from parley.attacks import AttackContext, make_attack
from parley.gossip import ClippedGossip, Gossip
from parley.outer import NodeOuterStep
from parley.runtime import build_spec
from parley.simulate import build_runtimes
from parley.types import Message

W0 = {0: 0.5, 1: 0.3, 2: 0.2}
CTX = RoundContext(0, 5, True, 10, (1, 2), (1, 2), W0)


def _p(x):
    return {"a": np.asarray([x, 0.0], np.float64), "b": np.zeros((1, 1))}


def _gossip_cfg(make_cfg, **algorithm):
    return make_cfg(topology={"name": "ring", "n_nodes": 4}, algorithm={"name": "gossip", **algorithm})


def test_config_surface_builds_clipped_gossip(make_cfg):
    algo = build_spec(_gossip_cfg(make_cfg, gossip_rule="clipped", aggregator_kwargs={"tau": 0.7})).algorithm
    assert isinstance(algo, ClippedGossip) and algo.tau == 0.7 and algo.tau_rule == "fixed"
    algo = build_spec(_gossip_cfg(make_cfg, gossip_rule="clipped",
                                  aggregator_kwargs={"tau_rule": "adaptive", "delta": 0.25})).algorithm
    assert algo.tau_rule == "adaptive" and algo.delta == 0.25
    assert type(build_spec(_gossip_cfg(make_cfg)).algorithm) is Gossip, "default gossip_rule must stay mix"
    algo = build_spec(_gossip_cfg(make_cfg, gossip_rule="clipped", aggregator_kwargs={"tau": 1.0},
                                  outer_optimizer={"name": "sgd", "learning_rate": 0.7, "momentum": 0.9})).algorithm
    assert isinstance(algo, NodeOuterStep) and isinstance(algo.base, ClippedGossip)


@pytest.mark.parametrize("algorithm, match", [
    ({"gossip_rule": "clip"}, "gossip_rule"),
    ({"gossip_rule": "clipped"}, "tau"),
    ({"gossip_rule": "clipped", "aggregator_kwargs": {"tau": 0.0}}, "tau"),
    ({"gossip_rule": "clipped", "aggregator_kwargs": {"tau": 1.0, "tau_rule": "magic"}}, "tau_rule"),
    ({"gossip_rule": "clipped", "aggregator_kwargs": {"tau_rule": "adaptive", "delta": 1.0}}, "delta"),
])
def test_bad_clipped_config_raises(make_cfg, algorithm, match):
    with pytest.raises(ValueError, match=match):
        build_spec(_gossip_cfg(make_cfg, **algorithm))


def test_unknown_clipped_kwarg_raises(make_cfg):
    with pytest.raises(TypeError):
        build_spec(_gossip_cfg(make_cfg, gossip_rule="clipped", aggregator_kwargs={"tau": 1.0, "n_iter": 3}))


def test_single_far_neighbour_hand_computed():
    """x0 = 0, x1 = (10, 0) clipped to tau = 2: x0 <- 0.3 * (2, 0) = (0.6, 0); x2 = (1, 0) unclipped: + 0.2."""
    st = ClippedGossip(tau=2.0).init_state(_p(0.0), None)
    out = ClippedGossip(tau=2.0).merge(st, [Message(_p(10.0), 1, 5, 1.0, "params"),
                                            Message(_p(1.0), 2, 5, 1.0, "params")], CTX)
    np.testing.assert_allclose(out.params["a"], [0.3 * 2.0 + 0.2 * 1.0, 0.0], atol=1e-15)


def test_merge_contract():
    algo = ClippedGossip(tau=np.inf)
    st = algo.init_state(_p(1.0), {"m": np.ones(1)})
    assert algo.merge(st, [], CTX) is st
    msgs = [Message(_p(10.0), 1, 3, 1.0, "params"), Message(_p(40.0), 1, 4, 1.0, "params")]
    out = algo.merge(st, msgs, CTX)
    assert out.params["a"][0] == pytest.approx(0.7 * 1.0 + 0.3 * 40.0), "newest per sender, missing weight on self"
    assert out.opt_state is st.opt_state
    with pytest.raises(ValueError, match="params"):
        algo.merge(st, [Message(_p(1.0), 1, 5, 1.0, "delta")], CTX)
    assert algo.outgoing(st, CTX) == (st.params, "params")


def _actx(kind="params", anchor=None):
    return AttackContext(1, 0, kind, 10, (0, 2), anchor=anchor)


def test_relative_to_anchor_attacks_the_update():
    x, a = _p(3.0), _p(1.0)
    k = jax.random.PRNGKey(0)
    sf = make_attack("sign_flip", relative_to_anchor=True)(k, x, _actx(anchor=a))
    np.testing.assert_allclose(sf["a"], [2 * 1.0 - 3.0, 0.0])
    sc = make_attack("scaling", factor=10.0, relative_to_anchor=True)(k, x, _actx(anchor=a))
    np.testing.assert_allclose(sc["a"], [1.0 + 10 * 2.0, 0.0])
    g = make_attack("gaussian", std=1.0, relative_to_anchor=True)(k, x, _actx(anchor=a))
    g0 = make_attack("gaussian", std=1.0)(k, x, _actx(anchor=a))
    np.testing.assert_allclose(g["a"], np.asarray(a["a"]) + np.asarray(g0["a"]), rtol=1e-6)
    # default unchanged: the payload itself is attacked
    np.testing.assert_allclose(make_attack("sign_flip")(k, x, _actx(anchor=a))["a"], [-3.0, 0.0])
    lie = make_attack("sign_flip", relative_to_anchor=True, report_n_samples=5.0)
    assert lie.report_n_samples == 5.0 and lie.relative_to_anchor


def test_relative_to_anchor_refusals():
    k = jax.random.PRNGKey(0)
    att = make_attack("sign_flip", relative_to_anchor=True)
    with pytest.raises(ValueError, match="relative_to_anchor"):
        att(k, _p(1.0), _actx(kind="delta", anchor=_p(0.0)))
    with pytest.raises(ValueError, match="relative_to_anchor"):
        att(k, _p(1.0), _actx(anchor=None))
    with pytest.raises(ValueError, match="omniscient"):
        make_attack("alie", relative_to_anchor=True)


def test_runtime_passes_round_start_params_as_anchor(make_cfg):
    cfg = make_cfg(topology={"name": "ring", "n_nodes": 4}, algorithm={"name": "gossip"},
                   trainer={"name": "sgd", "learning_rate": 0.1},
                   attack={"name": "sign_flip", "byzantine": [1], "kwargs": {"relative_to_anchor": True}})
    rt = build_runtimes(build_spec(cfg))[1]
    start = jax.tree.map(np.asarray, rt.state.params)
    rt.local_phase(0)
    x = rt.state.params
    sent = rt.outgoing(0).payload
    for s, a, xx in zip(jax.tree.leaves(sent), jax.tree.leaves(start), jax.tree.leaves(x)):
        np.testing.assert_allclose(s, 2 * a - np.asarray(xx), rtol=1e-5, atol=1e-6)
    assert any(np.abs(np.asarray(xx) - a).max() > 1e-4 for a, xx in zip(jax.tree.leaves(start), jax.tree.leaves(x)))
