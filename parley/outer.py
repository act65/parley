"""Outer optimisers for infrequent, noisy, possibly-stale communication (R5).

A node that aggregates (the star server in FedAvg; every node in gossip) treats
``anchor - target`` as a pseudo-gradient, where ``anchor`` is its parameters at the start of
the round and ``target`` is where averaging would put it (the FedAvg aggregate, or the mixed
parameters in gossip), and feeds that to an optax optimiser whose state persists across rounds.
SGD with learning rate 1 and no momentum gives back the target exactly (plain averaging).

Interface:

    optimizer_from_config(cfg: OptimizerConfig) -> optax.GradientTransformation
        names: sgd (momentum, nesterov) | adam | adamw | fedadam | fedyogi.
        Used for both the inner (local) and the outer optimiser.
    fedadam(learning_rate, b1=0.9, b2=0.99, tau=1e-3), fedyogi(...)
        Reddi et al. 2021, "Adaptive Federated Optimization", Algorithm 2, exactly: no bias
        correction, v initialised to tau**2, step  x += lr * m / (sqrt(v) + tau)  with
        m, v accumulated from the aggregate delta (= minus the pseudo-gradient).
        These are NOT optax.adam / optax.yogi (those bias-correct, and yogi's v0 is 1e-6).
    outer_apply(optimizer, params, pseudo_grad, opt_state) -> (params, opt_state)
    outer_step(optimizer, anchor, target, opt_state) -> (params, opt_state)
        = outer_apply(optimizer, anchor, anchor - target, opt_state).
    NodeOuterStep(base, optimizer)
        Wraps any Algorithm (gossip): after ``base.merge`` a data-holding node replaces its
        mixed params with ``outer_step(optimizer, state.anchor, mixed, outer_opt_state)``.
        Decentralised outer momentum (node-local DiLoCo). See its docstring for the contract.

Staleness (FedAsync, Xie et al. 2019, section 5.2), s = ctx.round - message.round >= 0:

    constant      f(s) = 1
    polynomial    f(s) = (1 + s) ** (-a)
    hinge         f(s) = 1 if s <= b else 1 / (a (s - b) + 1)

    make_staleness(name, a=0.5, b=4) -> Callable[[int], float];  STALENESS registry.
    All three give f(0) = 1, so with every message fresh the aggregate is unchanged.
    FedAvg multiplies each update (delta vs the server's current params) by f(s) BEFORE the
    aggregator, so the result is  sum_i w_i f(s_i) delta_i / sum_i w_i  for weighted_mean: a
    stale update takes a smaller step and is not re-normalised away (one stale message alone
    still moves the server by only f(s) of its delta, as in FedAsync's alpha_t = alpha f(s)).

Inner optimiser state across rounds: by default each client KEEPS its inner optimiser state
(Adam moments, momentum buffer) across rounds, as DiLoCo does; ``algorithm.inner_state=reset``
re-initialises it every time the client adopts the server's params (``FedAvg.inner_init``).
"""
from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Callable, NamedTuple, Sequence

import jax
import jax.numpy as jnp
import optax

from parley.types import Message, NodeState, PyTree

if TYPE_CHECKING:
    from parley.algorithms import Algorithm, RoundContext
    from parley.config import OptimizerConfig

__all__ = [
    "optimizer_from_config",
    "fedadam",
    "fedyogi",
    "FedAdaptiveState",
    "outer_apply",
    "outer_step",
    "NodeOuterStep",
    "constant",
    "polynomial",
    "hinge",
    "STALENESS",
    "make_staleness",
    "INNER_STATE_POLICIES",
]

INNER_STATE_POLICIES = ("keep", "reset")


# ---- FedAdam / FedYogi (Reddi et al. 2021) ----------------------------------------------------


class FedAdaptiveState(NamedTuple):
    m: PyTree
    v: PyTree


def _fed_adaptive(learning_rate: float, b1: float, b2: float, tau: float, yogi: bool) -> optax.GradientTransformation:
    if tau <= 0:
        raise ValueError(f"tau must be > 0, got {tau}")

    def init(params):
        return FedAdaptiveState(
            m=jax.tree.map(jnp.zeros_like, params),
            v=jax.tree.map(lambda p: jnp.full_like(p, tau**2), params),
        )

    def update(grads, state, params=None):
        del params
        # the paper accumulates the aggregate delta d = -g; m changes sign, d**2 == g**2
        m = jax.tree.map(lambda m, g: b1 * m + (1 - b1) * g, state.m, grads)
        if yogi:
            v = jax.tree.map(lambda v, g: v - (1 - b2) * g * g * jnp.sign(v - g * g), state.v, grads)
        else:
            v = jax.tree.map(lambda v, g: b2 * v + (1 - b2) * g * g, state.v, grads)
        updates = jax.tree.map(lambda m, v: -learning_rate * m / (jnp.sqrt(v) + tau), m, v)
        return updates, FedAdaptiveState(m, v)

    return optax.GradientTransformation(init, update)


def fedadam(learning_rate: float, b1: float = 0.9, b2: float = 0.99, tau: float = 1e-3) -> optax.GradientTransformation:
    """FedAdam server optimiser (Reddi et al. 2021, Alg. 2), applied to pseudo-gradients."""
    return _fed_adaptive(learning_rate, b1, b2, tau, yogi=False)


def fedyogi(learning_rate: float, b1: float = 0.9, b2: float = 0.99, tau: float = 1e-3) -> optax.GradientTransformation:
    """FedYogi server optimiser (Reddi et al. 2021, Alg. 2), applied to pseudo-gradients."""
    return _fed_adaptive(learning_rate, b1, b2, tau, yogi=True)


def optimizer_from_config(cfg: "OptimizerConfig") -> optax.GradientTransformation:
    """Build an optax optimiser from an ``OptimizerConfig``. ``b1``/``b2``/``eps`` None means the
    optimiser's own default (adam/adamw: 0.9, 0.999, 1e-8; fedadam/fedyogi: 0.9, 0.99, tau=1e-3).
    ``sgd`` and ``adam`` with default fields equal ``trainer.make_optimizer``."""
    name, lr = cfg.name, cfg.learning_rate
    if cfg.nesterov and (name != "sgd" or not cfg.momentum):
        raise ValueError("nesterov=true needs name=sgd and a momentum")
    if cfg.weight_decay and name != "adamw":
        raise ValueError(f"weight_decay is only used by adamw, got name={name!r}")
    if cfg.momentum is not None and name != "sgd":
        raise ValueError(f"momentum is only used by sgd, got name={name!r}")
    adam_kw = {k: v for k, v in (("b1", cfg.b1), ("b2", cfg.b2), ("eps", cfg.eps)) if v is not None}
    if name == "sgd":
        if adam_kw:
            raise ValueError("b1/b2/eps are not used by sgd")
        return optax.sgd(lr, momentum=cfg.momentum, nesterov=cfg.nesterov)
    if name == "adam":
        return optax.adam(lr, **adam_kw)
    if name == "adamw":
        return optax.adamw(lr, weight_decay=cfg.weight_decay, **adam_kw)
    if name in ("fedadam", "fedyogi"):
        if "eps" in adam_kw:
            adam_kw["tau"] = adam_kw.pop("eps")
        return (fedadam if name == "fedadam" else fedyogi)(lr, **adam_kw)
    raise ValueError(f"unknown optimizer {name!r}; expected sgd | adam | adamw | fedadam | fedyogi")


# ---- applying an outer step ------------------------------------------------------------------


def outer_apply(
    optimizer: optax.GradientTransformation, params: PyTree, pseudo_grad: PyTree, opt_state: PyTree
) -> tuple[PyTree, PyTree]:
    """One outer step: ``params + optimizer.update(pseudo_grad)``. Returns (params, opt_state)."""
    updates, opt_state = optimizer.update(pseudo_grad, opt_state, params)
    return optax.apply_updates(params, updates), opt_state


def outer_step(
    optimizer: optax.GradientTransformation, anchor: PyTree, target: PyTree, opt_state: PyTree
) -> tuple[PyTree, PyTree]:
    """Outer step from ``anchor`` with pseudo-gradient ``anchor - target`` (DiLoCo's
    ``theta_{t-1} - theta_t``). With ``optax.sgd(1.0)`` the result is ``target`` (up to rounding)."""
    pseudo_grad = jax.tree.map(jnp.subtract, anchor, target)
    return outer_apply(optimizer, anchor, pseudo_grad, opt_state)


@dataclasses.dataclass(frozen=True, eq=False)
class NodeOuterStep:
    """Decentralised outer optimiser: wrap any ``Algorithm`` (written for gossip / D-PSGD).

    Contract (what the wrapped algorithm must satisfy):
      * ``state.anchor`` is the node's params at the start of the round's local training
        (``NodeRuntime.local_phase`` sets it), i.e. the params of the previous outer step;
      * ``base.merge`` returns the node's params after mixing (and does not use
        ``outer_opt_state``, which this wrapper owns).
    Then, on every data-holding node, ``merge`` returns
        params = anchor + optimizer.update(anchor - mixed),  outer_opt_state updated,
    and leaves data-less nodes (a star server) untouched. ``optax.sgd(1.0)`` reproduces the base
    algorithm. The node's outgoing message is the base algorithm's, unchanged.
    """

    base: "Algorithm"
    optimizer: optax.GradientTransformation

    def init_state(self, params: PyTree, opt_state: PyTree) -> NodeState:
        return self.base.init_state(params, opt_state).replace(outer_opt_state=self.optimizer.init(params))

    def outgoing(self, state: NodeState, ctx: "RoundContext"):
        return self.base.outgoing(state, ctx)

    def merge(self, state: NodeState, messages: Sequence[Message], ctx: "RoundContext") -> NodeState:
        mixed = self.base.merge(state, messages, ctx)
        if not ctx.has_data:
            return mixed
        params, outer = outer_step(self.optimizer, state.anchor, mixed.params, state.outer_opt_state)
        return mixed.replace(params=params, outer_opt_state=outer)


# ---- staleness weighting (FedAsync) ----------------------------------------------------------


def _check(s: int) -> None:
    if s < 0:
        raise ValueError(f"staleness must be >= 0, got {s}")


def constant(s: int) -> float:
    """1 for every s (no check, so the default FedAvg path never raises on message rounds)."""
    return 1.0


def polynomial(s: int, a: float = 0.5) -> float:
    _check(s)
    return float((1.0 + s) ** (-a))


def hinge(s: int, a: float = 0.5, b: int = 4) -> float:
    _check(s)
    return 1.0 if s <= b else float(1.0 / (a * (s - b) + 1.0))


STALENESS: dict[str, Callable[..., float]] = {"constant": constant, "polynomial": polynomial, "hinge": hinge}


def make_staleness(name: str, a: float = 0.5, b: int = 4) -> Callable[[int], float]:
    """``f(s)`` for the named staleness function; ``a``/``b`` are ignored where unused."""
    if name == "constant":
        return constant
    if name == "polynomial":
        return lambda s: polynomial(s, a)
    if name == "hinge":
        return lambda s: hinge(s, a, b)
    raise ValueError(f"unknown staleness function {name!r}; known: {sorted(STALENESS)}")
