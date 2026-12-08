"""Byzantine attacks (R4). A Byzantine node's outgoing payload passes through

    attack(key, message_var, context: AttackContext) -> message_var

after the privacy mechanism, just before sending; honest nodes skip it. Register a factory in
``ATTACKS`` (name -> factory(**kwargs) -> attack); config ``attack.name``, ``attack.byzantine``,
``attack.kwargs``. Every attack built by ``make_attack`` is an ``Attack`` object.

    name          kwargs              payload sent (u = the node's own payload)
    none          -                   u
    sign_flip     scale=1.0           -scale * u
    scaling       factor=10.0         factor * u                         ("boosting")
    gaussian      std=1.0, additive=False   std * N(0, I)  (or u + std * N(0, I))
    alie          z=None              mu - z * sigma  (coordinate-wise; omniscient)
    ipm           eps=0.1             -eps * mu       (omniscient)

mu and sigma are the coordinate-wise mean and (population) std of the honest payloads of the
round. ALIE ("A Little Is Enough", Baruch, Baruch & Goldberg 2019): default z is the paper's
z_max = Phi^-1((n - s) / n), s = floor(n/2 + 1) - f, with n = honest + Byzantine senders and
f = Byzantine; e.g. n=10: f=1 -> 0 (the honest mean: harmless), f=2 -> 0.25, f=3 -> 0.52. IPM
(inner-product manipulation, Xie, Koyejo & Gupta 2020): <-eps mu, mu> < 0.

**Lying about n_samples.** Every attack accepts the reserved kwarg ``report_n_samples`` (float):
the Byzantine node then reports that sample count in its ``Message`` instead of its true one
(``NodeRuntime.outgoing`` reads ``Attack.report_n_samples``). E.g. ``attack.name=none
attack.kwargs.report_n_samples=1e9`` lies without changing the payload; combined with
``sign_flip`` it hijacks ``weighted_mean``. Robust aggregators ignore weights (``aggregators.py``).

**Attacks on params (gossip).** Gossip sends params, and the attack sees what is sent. Applied
to params, ``sign_flip`` sends ``-x`` (a point at distance 2|x| from the honest models, not an
inverted update) and ``scaling`` sends ``factor * x`` (arbitrarily far for a large factor: the
"large params" attack). The reserved kwarg ``relative_to_anchor=true`` (any non-omniscient
attack, "params" messages only) applies the attack to the node's local update instead:
``anchor + fn(x - anchor)``, with ``anchor`` = its round-start params (``AttackContext.anchor``,
filled by the runtime). Then ``sign_flip`` inverts the local progress (``2 anchor - x``),
``scaling`` boosts it and ``gaussian`` sends ``anchor + noise``: the gossip analogue of the update
attacks used against FedAvg. Default off (the payload is attacked as is, as before).

**Omniscient attacks (simulator only).** ``alie`` and ``ipm`` set ``omniscient = True`` and need
``context.honest``: the payloads the honest data-holding nodes send in the same round (after
privacy). The simulator fills it in two phases (``simulate.py``: honest data nodes send first,
then Byzantine ones see their payloads). In gossip ``honest`` holds the params of EVERY honest
node of the round (network-wide statistics, a stronger attacker than the per-neighbourhood
mu_{N_i} of He et al. 2022), and every out-neighbour gets the same message. The HTTP node never fills it (a real attacker would
need to observe the other nodes' traffic), so an omniscient attack there raises ValueError on
its first message.
"""
from __future__ import annotations

import dataclasses
import statistics
from typing import Callable, Sequence

import jax
import jax.numpy as jnp

from parley.aggregators import stack
from parley.types import PyTree

__all__ = [
    "AttackContext",
    "Attack",
    "identity",
    "sign_flip",
    "scaling",
    "gaussian",
    "alie",
    "alie_z",
    "ipm",
    "ATTACKS",
    "make_attack",
    "is_omniscient",
    "reported_n_samples",
]


@dataclasses.dataclass(frozen=True)
class AttackContext:
    node_id: int
    round: int
    kind: str
    """"params" or "delta": what the payload is."""
    n_samples: int
    out_neighbours: tuple[int, ...]
    honest: tuple[PyTree, ...] | None = None
    """Payloads sent this round by the honest data-holding nodes (simulator only; else None)."""
    n_byzantine: int = 0
    """Number of Byzantine nodes in the run (``len(attack.byzantine)``)."""
    anchor: PyTree | None = None
    """The node's round-start params (``NodeState.anchor``), for ``relative_to_anchor`` attacks."""


AttackFn = Callable[[jax.Array, PyTree, AttackContext], PyTree]


@dataclasses.dataclass(frozen=True, eq=False)
class Attack:
    """A payload transform plus what else the attacker controls."""

    fn: AttackFn
    omniscient: bool = False
    """Needs ``context.honest`` (simulator only)."""
    report_n_samples: float | None = None
    """If set, the Byzantine node reports this sample count instead of its true one."""
    relative_to_anchor: bool = False
    """If set, a "params" payload x is attacked as an update: sends anchor + fn(x - anchor)."""

    def __call__(self, key: jax.Array, message_var: PyTree, context: AttackContext) -> PyTree:
        if self.omniscient and context.honest is None:
            raise ValueError(
                "omniscient attack needs the honest payloads (AttackContext.honest); it runs only in "
                "the simulator, not over HTTP"
            )
        if not self.relative_to_anchor:
            return self.fn(key, message_var, context)
        if context.kind != "params" or context.anchor is None:
            raise ValueError(
                f"relative_to_anchor attacks a 'params' payload against the node's anchor; got kind "
                f"{context.kind!r}, anchor {'missing' if context.anchor is None else 'given'}"
            )
        anchor = context.anchor
        update = jax.tree.map(lambda x, a: x - a, message_var, anchor)
        out = self.fn(key, update, context)
        return jax.tree.map(lambda a, u, x: (a + u).astype(x.dtype), anchor, out, message_var)


def is_omniscient(attack: Callable) -> bool:
    return bool(getattr(attack, "omniscient", False))


def reported_n_samples(attack: Callable, context: AttackContext) -> float:
    """The sample count a Byzantine node puts in its message."""
    lie = getattr(attack, "report_n_samples", None)
    return float(context.n_samples if lie is None else lie)


def identity(key: jax.Array, message_var: PyTree, context: AttackContext) -> PyTree:
    return message_var


def sign_flip(scale: float = 1.0) -> Attack:
    return Attack(lambda key, u, ctx: jax.tree.map(lambda x: -scale * x, u))


def scaling(factor: float = 10.0) -> Attack:
    return Attack(lambda key, u, ctx: jax.tree.map(lambda x: factor * x, u))


def gaussian(std: float = 1.0, additive: bool = False) -> Attack:
    def fn(key, u, ctx):
        leaves, treedef = jax.tree.flatten(u)
        keys = jax.random.split(key, len(leaves))
        noise = [std * jax.random.normal(k, x.shape, x.dtype) for k, x in zip(keys, leaves)]
        out = [x + e for x, e in zip(leaves, noise)] if additive else noise
        return jax.tree.unflatten(treedef, out)

    return Attack(fn)


def _honest_moments(honest: Sequence[PyTree]) -> tuple[PyTree, PyTree]:
    s = stack(honest)
    return jax.tree.map(lambda x: jnp.mean(x, axis=0), s), jax.tree.map(lambda x: jnp.std(x, axis=0), s)


def alie_z(n: int, f: int) -> float:
    """Baruch et al. 2019, z_max: s = floor(n/2 + 1) - f supporters needed; z = Phi^-1((n - s)/n)."""
    s = n // 2 + 1 - f
    p = min(max((n - s) / n, 1e-12), 1 - 1e-12)
    return statistics.NormalDist().inv_cdf(p)


def alie(z: float | None = None) -> Attack:
    def fn(key, u, ctx):
        mu, sigma = _honest_moments(ctx.honest)
        zz = alie_z(len(ctx.honest) + ctx.n_byzantine, ctx.n_byzantine) if z is None else z
        return jax.tree.map(lambda m, s, x: (m - zz * s).astype(x.dtype), mu, sigma, u)

    return Attack(fn, omniscient=True)


def ipm(eps: float = 0.1) -> Attack:
    def fn(key, u, ctx):
        mu, _ = _honest_moments(ctx.honest)
        return jax.tree.map(lambda m, x: (-eps * m).astype(x.dtype), mu, u)

    return Attack(fn, omniscient=True)


ATTACKS: dict[str, Callable[..., Callable]] = {
    "none": lambda: identity,
    "sign_flip": sign_flip,
    "scaling": scaling,
    "gaussian": gaussian,
    "alie": alie,
    "ipm": ipm,
}


def make_attack(name: str, **kwargs) -> Callable:
    """Build an attack. Reserved kwargs (any attack): ``report_n_samples`` sets the lie;
    ``relative_to_anchor`` (bool) attacks a params payload as an update (not with omniscient attacks)."""
    if name not in ATTACKS:
        raise ValueError(f"unknown attack {name!r}; known: {sorted(ATTACKS)}")
    lie = kwargs.pop("report_n_samples", None)
    relative = bool(kwargs.pop("relative_to_anchor", False))
    attack = ATTACKS[name](**kwargs)
    if lie is None and not relative:
        return attack
    if lie is not None and not float(lie) >= 0:
        raise ValueError(f"report_n_samples must be >= 0, got {lie}")
    if not isinstance(attack, Attack):
        attack = Attack(attack, omniscient=is_omniscient(attack))
    if relative and attack.omniscient:
        raise ValueError(
            f"relative_to_anchor is not supported for the omniscient attack {name!r}: its honest "
            "statistics are of the payloads (params), not of updates"
        )
    return dataclasses.replace(attack, report_n_samples=None if lie is None else float(lie),
                               relative_to_anchor=relative)
