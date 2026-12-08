"""Unit: ``parley.outer`` contracts — optimiser factory from config, staleness functions against
hand-computed values, the gossip wrapper's pass-through behaviour, and config wiring."""
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from parley.algorithms import FedAvg, RoundContext
from parley.config import OptimizerConfig, RunConfig
from parley.outer import (
    NodeOuterStep,
    constant,
    hinge,
    make_staleness,
    optimizer_from_config,
    outer_step,
    polynomial,
)
from parley.runtime import build_algorithm
from parley.trainer import make_optimizer
from parley.types import Message

P = {"w": jnp.asarray([1.0, -2.0, 3.0]), "b": jnp.asarray(0.5)}
G = {"w": jnp.asarray([0.3, 0.1, -0.2]), "b": jnp.asarray(-1.0)}


def _step(opt, params=P, grads=G, n=3):
    s = opt.init(params)
    p = params
    for _ in range(n):
        u, s = opt.update(grads, s, p)
        p = optax.apply_updates(p, u)
    return p


def _same(a, b, **kw):
    return all(np.allclose(a[k], b[k], **kw) for k in a)


# ---- optimizer_from_config ------------------------------------------------------------------

@pytest.mark.parametrize("name,momentum", [("sgd", None), ("sgd", 0.9), ("adam", None)])
def test_defaults_equal_the_legacy_factory(name, momentum):
    """Config-built sgd/adam must equal trainer.make_optimizer (no silent change to old runs)."""
    new = optimizer_from_config(OptimizerConfig(name=name, learning_rate=0.1, momentum=momentum))
    old = make_optimizer(name, 0.1, momentum)
    assert _same(_step(new), _step(old), rtol=0, atol=0)


def test_nesterov_flag_reaches_optax():
    plain = _step(optimizer_from_config(OptimizerConfig("sgd", 0.1, momentum=0.9)))
    nest = _step(optimizer_from_config(OptimizerConfig("sgd", 0.1, momentum=0.9, nesterov=True)))
    assert not _same(plain, nest, atol=1e-4), "nesterov=true gave plain momentum"
    assert _same(nest, _step(optax.sgd(0.1, momentum=0.9, nesterov=True)), rtol=0, atol=0)


def test_adamw_applies_decoupled_weight_decay():
    """Zero gradient: adamw's update is exactly -lr * wd * p (adam's is 0)."""
    zero = {k: jnp.zeros_like(v) for k, v in P.items()}
    p = _step(optimizer_from_config(OptimizerConfig("adamw", 0.1, weight_decay=0.5)), grads=zero, n=1)
    for k in P:
        np.testing.assert_allclose(p[k], np.asarray(P[k]) * (1 - 0.1 * 0.5), rtol=1e-6,
                                   err_msg="adamw weight decay not decoupled / not applied")


def test_fed_adaptive_hyperparameters_from_config():
    """b1/b2/eps from config reach fedadam (eps is tau)."""
    a = _step(optimizer_from_config(OptimizerConfig("fedadam", 0.1, b1=0.5, b2=0.5, eps=0.1)), n=2)
    from parley.outer import fedadam
    b = _step(fedadam(0.1, b1=0.5, b2=0.5, tau=0.1), n=2)
    c = _step(fedadam(0.1), n=2)
    assert _same(a, b, rtol=0, atol=0) and not _same(a, c, atol=1e-4)


@pytest.mark.parametrize("cfg", [
    OptimizerConfig("sgd", 0.1, nesterov=True),               # nesterov without momentum
    OptimizerConfig("adam", 0.1, nesterov=True),
    OptimizerConfig("adam", 0.1, weight_decay=0.1),           # weight decay ignored by adam
    OptimizerConfig("adam", 0.1, momentum=0.9),
    OptimizerConfig("sgd", 0.1, b1=0.9),
    OptimizerConfig("rmsprop", 0.1),
])
def test_bad_optimizer_configs_raise(cfg):
    with pytest.raises(ValueError):
        optimizer_from_config(cfg)


# ---- staleness --------------------------------------------------------------------------------

def test_staleness_values_by_hand():
    assert constant(0) == constant(7) == 1.0
    assert polynomial(0, 0.5) == 1.0 and polynomial(3, 0.5) == pytest.approx(0.5)
    assert polynomial(1, 2.0) == pytest.approx(0.25)
    assert hinge(0, 0.5, 4) == hinge(4, 0.5, 4) == 1.0, "hinge must keep full weight up to b"
    assert hinge(6, 0.5, 4) == pytest.approx(0.5)            # 1 / (0.5 * 2 + 1)
    assert hinge(5, 10.0, 4) == pytest.approx(1 / 11)


@pytest.mark.parametrize("name", ["constant", "polynomial", "hinge"])
def test_staleness_is_one_when_fresh_and_non_increasing(name):
    f = make_staleness(name, a=0.7, b=2)
    vals = [f(s) for s in range(30)]
    assert vals[0] == 1.0
    assert all(0 < b <= a for a, b in zip(vals, vals[1:])), f"{name}: weights not in (0, 1] or increasing"


def test_staleness_rejects_negative_and_unknown():
    for f in (polynomial, hinge):
        with pytest.raises(ValueError):
            f(-1)
    with pytest.raises(ValueError, match="unknown staleness"):
        make_staleness("exponential")


# ---- outer_step / NodeOuterStep ----------------------------------------------------------------

def test_outer_step_sgd1_returns_target():
    target = {k: v + 1.5 for k, v in P.items()}
    p, _ = outer_step(optax.sgd(1.0), P, target, optax.sgd(1.0).init(P))
    assert _same(p, target, rtol=1e-6)


class _Echo:
    """Minimal base algorithm: merge = adopt the first message's params, outgoing = params."""

    def init_state(self, params, opt_state):
        return FedAvg().init_state(params, opt_state)

    def outgoing(self, state, ctx):
        return state.params, "params"

    def merge(self, state, messages, ctx):
        return state.replace(params=messages[0].payload) if messages else state


CTX = RoundContext(1, 0, True, 10, (2,), (2,), {})


def test_node_outer_step_contract():
    opt = optax.sgd(0.5, momentum=0.9)
    algo = NodeOuterStep(_Echo(), opt)
    st = algo.init_state(P, None)
    assert np.array_equal(st.outer_opt_state[0].trace["w"], np.zeros(3)), "outer state not from the wrapper's optimiser"
    assert algo.outgoing(st, CTX)[0] is st.params, "outgoing must be the base algorithm's"
    tgt = {k: v + 2.0 for k, v in P.items()}
    msg = [Message(payload=tgt, sender=2, round=0, kind="params")]
    out = algo.merge(st, msg, CTX)
    np.testing.assert_allclose(out.params["w"], np.asarray(P["w"]) + 0.5 * 2.0, rtol=1e-6)
    server = algo.merge(st, msg, RoundContext(0, 0, False, 0, (2,), (2,), {}))
    assert server.params is tgt and server.outer_opt_state is st.outer_opt_state, "data-less node must be untouched"


# ---- config wiring ------------------------------------------------------------------------------

def test_build_algorithm_reads_outer_staleness_and_inner_state():
    cfg = RunConfig.from_mapping({
        "trainer": {"name": "adam", "learning_rate": 0.01},
        "algorithm": {"outer_optimizer": {"name": "sgd", "learning_rate": 0.7, "momentum": 0.9, "nesterov": True},
                      "staleness": {"name": "polynomial", "a": 2.0}, "inner_state": "reset"},
    })
    algo = build_algorithm(cfg)
    assert algo.staleness(1) == pytest.approx(0.25)
    assert _same(_step(algo.outer_optimizer), _step(optax.sgd(0.7, momentum=0.9, nesterov=True)), rtol=0, atol=0)
    reset = algo.inner_init(P)
    assert int(reset[0].count) == 0 and np.array_equal(reset[0].mu["w"], np.zeros(3)), "reset must be adam's init"
    assert build_algorithm(RunConfig()).inner_init is None, "default inner_state must be keep"
    with pytest.raises(ValueError, match="inner_state"):
        build_algorithm(RunConfig.from_mapping({"algorithm": {"inner_state": "forget"}}))
