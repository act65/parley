"""Aggregators: pure functions ``aggregate(updates, weights) -> pytree``.

Interface (every aggregator, including robust ones added later):

    aggregate(updates: Sequence[PyTree], weights: jax.Array | None) -> PyTree

``updates`` is a non-empty list of pytrees with identical structure (params or deltas);
``weights`` is a 1-D array of non-negative per-update weights (e.g. sample counts), or None.
Aggregators that ignore weights must still accept the argument. Weights need not sum to 1.

Registry: ``AGGREGATORS[name]``; ``make_aggregator(name, **kwargs)`` binds keyword options.
"""
from __future__ import annotations

import functools
from typing import Callable, Sequence

import jax
import jax.numpy as jnp

from parley.types import PyTree

Aggregator = Callable[[Sequence[PyTree], "jax.Array | None"], PyTree]

__all__ = ["Aggregator", "mean", "weighted_mean", "AGGREGATORS", "make_aggregator", "stack"]


def stack(updates: Sequence[PyTree]) -> PyTree:
    """Stack a list of pytrees leafwise along a new leading axis."""
    if len(updates) == 0:
        raise ValueError("cannot aggregate an empty list of updates")
    return jax.tree.map(lambda *xs: jnp.stack(xs), *updates)


def mean(updates: Sequence[PyTree], weights: jax.Array | None = None) -> PyTree:
    """Unweighted mean; ``weights`` is ignored."""
    return jax.tree.map(lambda x: jnp.mean(x, axis=0), stack(updates))


def weighted_mean(updates: Sequence[PyTree], weights: jax.Array | None = None) -> PyTree:
    """sum_i w_i u_i / sum_i w_i. ``weights=None`` gives the plain mean."""
    if weights is None:
        return mean(updates)
    w = jnp.asarray(weights, dtype=jnp.float32)
    if w.shape != (len(updates),):
        raise ValueError(f"weights shape {w.shape} != ({len(updates)},)")
    if bool(jnp.any(w < 0)) or not float(jnp.sum(w)) > 0:
        raise ValueError(f"weights must be non-negative with a positive sum, got {w}")
    w = w / jnp.sum(w)
    return jax.tree.map(lambda x: jnp.tensordot(w, x, axes=1).astype(x.dtype), stack(updates))


AGGREGATORS: dict[str, Aggregator] = {"mean": mean, "weighted_mean": weighted_mean}


def make_aggregator(name: str, **kwargs) -> Aggregator:
    if name not in AGGREGATORS:
        raise ValueError(f"unknown aggregator {name!r}; known: {sorted(AGGREGATORS)}")
    fn = AGGREGATORS[name]
    return functools.partial(fn, **kwargs) if kwargs else fn
