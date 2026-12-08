"""Local optimisation: ``Trainer`` runs K optimiser steps on a node's data in one jitted call.

Interface:
    trainer = Trainer(model, optimizer)
    trainer.init_opt_state(params) -> opt_state
    trainer.local_update(params, opt_state, xs, ys) -> (params, opt_state, losses)
        xs: (K, B, *input_shape), ys: (K, B, ...) — K minibatches, one optimiser step each
        (``lax.scan``). Data are ARGUMENTS of the jitted function, so new data never retrace;
        a given (K, B) compiles once.
    trainer.evaluate(params, x, y) -> dict[str, float]  (fixed-size chunks, sample-weighted mean)

``make_optimizer(name, learning_rate, momentum=None)`` builds an optax transformation
(``sgd`` or ``adam``); used for both the inner and the outer optimiser.

Removed (2026-12-08): the pmap path (it called a nonexistent ``_apply_grads``), per-leaf
gradient clipping, checkpoint save/load. Recover from commit 4986179 if needed.
"""
from __future__ import annotations

import dataclasses
import functools
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax

from parley.models import Model

__all__ = ["Trainer", "make_optimizer"]


def make_optimizer(
    name: str, learning_rate: float, momentum: float | None = None
) -> optax.GradientTransformation:
    if name == "sgd":
        return optax.sgd(learning_rate, momentum=momentum)
    if name == "adam":
        return optax.adam(learning_rate)
    raise ValueError(f"unknown optimizer {name!r}; expected sgd or adam")


def _local_update(model: Model, optimizer: optax.GradientTransformation, params, opt_state, xs, ys):
    def step(carry, batch):
        p, s = carry
        loss, grads = jax.value_and_grad(model.loss)(p, *batch)
        updates, s = optimizer.update(grads, s, p)
        return (optax.apply_updates(p, updates), s), loss

    (params, opt_state), losses = jax.lax.scan(step, (params, opt_state), (xs, ys))
    return params, opt_state, losses


@dataclasses.dataclass(frozen=True, eq=False)
class Trainer:
    model: Model
    optimizer: optax.GradientTransformation
    eval_chunk: int = 1024

    def __post_init__(self):
        object.__setattr__(
            self, "_update", jax.jit(functools.partial(_local_update, self.model, self.optimizer))
        )
        object.__setattr__(self, "_metrics", jax.jit(self.model.metrics))

    def init_opt_state(self, params: Any) -> Any:
        return self.optimizer.init(params)

    def local_update(self, params, opt_state, xs, ys):
        return self._update(params, opt_state, jnp.asarray(xs), jnp.asarray(ys))

    def evaluate(self, params: Any, x: np.ndarray, y: np.ndarray) -> dict[str, float]:
        n = len(x)
        if n == 0:
            raise ValueError("cannot evaluate on an empty set")
        totals: dict[str, float] = {}
        for i in range(0, n, self.eval_chunk):
            xb, yb = x[i : i + self.eval_chunk], y[i : i + self.eval_chunk]
            m = self._metrics(params, jnp.asarray(xb), jnp.asarray(yb))
            for k, v in m.items():
                totals[k] = totals.get(k, 0.0) + float(v) * len(xb)
        return {k: v / n for k, v in totals.items()}
