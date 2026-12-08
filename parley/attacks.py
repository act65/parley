"""Byzantine attack hook (R4). A Byzantine node's outgoing payload passes through

    attack(key, message_var, context: AttackContext) -> message_var

after the privacy mechanism, just before sending; honest nodes skip it. The default is the
identity. Register new attacks in ``ATTACKS`` (name -> factory(**kwargs) -> attack fn).
The hook sees and may change only the payload; ``n_samples`` and other metadata are set by the
runtime (a lying sample count is a separate threat, not modelled here).
"""
from __future__ import annotations

import dataclasses
from typing import Callable

import jax

from parley.types import PyTree

__all__ = ["AttackContext", "Attack", "identity", "ATTACKS", "make_attack"]


@dataclasses.dataclass(frozen=True)
class AttackContext:
    node_id: int
    round: int
    kind: str
    """"params" or "delta": what the payload is."""
    n_samples: int
    out_neighbours: tuple[int, ...]


Attack = Callable[[jax.Array, PyTree, AttackContext], PyTree]


def identity(key: jax.Array, message_var: PyTree, context: AttackContext) -> PyTree:
    return message_var


ATTACKS: dict[str, Callable[..., Attack]] = {"none": lambda: identity}


def make_attack(name: str, **kwargs) -> Attack:
    if name not in ATTACKS:
        raise ValueError(f"unknown attack {name!r}; known: {sorted(ATTACKS)}")
    return ATTACKS[name](**kwargs)
