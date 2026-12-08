"""Flax (linen) networks and the ``Model`` wrapper that pairs a network with a loss and metrics.

``make_model(cfg, input_shape, n_outputs, task)`` builds a ``Model`` from ``{name: mlp|cnn, ...}``.
``Model`` interface (all pure; batch-first arrays):
    init(key) -> params
    apply(params, x) -> outputs (B, n_outputs)
    loss(params, x, y) -> scalar   regression: mean over batch of the summed squared error
                                   classification: mean softmax cross-entropy, integer labels
    metrics(params, x, y) -> dict  {"loss", "mse"} or {"loss", "accuracy"}
"""
from __future__ import annotations

import dataclasses
from typing import Any, Literal, Mapping

import flax.linen as nn
import jax
import jax.numpy as jnp
import optax

__all__ = ["MLP", "CNN", "Model", "make_model"]


class MLP(nn.Module):
    """``depth`` Dense layers (depth - 1 hidden of size ``width``); input flattened per example."""

    depth: int = 3
    width: int = 32
    n_out: int = 1

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        x = x.reshape(x.shape[0], -1)
        for _ in range(self.depth - 1):
            x = nn.swish(nn.Dense(self.width, kernel_init=nn.initializers.orthogonal())(x))
        return nn.Dense(self.n_out)(x)


class CNN(nn.Module):
    """``depth`` x (3x3 conv, relu, 2x2 max-pool), then a Dense head. Accepts (B, H, W) or (B, H, W, C)."""

    depth: int = 2
    width: int = 32
    n_out: int = 62

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        if x.ndim == 3:
            x = x[..., None]
        for _ in range(self.depth):
            x = nn.relu(nn.Conv(self.width, kernel_size=(3, 3), padding="SAME")(x))
            x = nn.max_pool(x, window_shape=(2, 2), strides=(2, 2))
        return nn.Dense(self.n_out)(x.reshape(x.shape[0], -1))


@dataclasses.dataclass(frozen=True, eq=False)
class Model:
    network: nn.Module
    input_shape: tuple[int, ...]
    task: Literal["classification", "regression"]

    def init(self, key: jax.Array) -> Any:
        return self.network.init(key, jnp.zeros((1, *self.input_shape), jnp.float32))

    def apply(self, params: Any, x: jax.Array) -> jax.Array:
        return self.network.apply(params, jnp.asarray(x, jnp.float32))

    def loss(self, params: Any, x: jax.Array, y: jax.Array) -> jax.Array:
        out = self.apply(params, x)
        if self.task == "classification":
            return jnp.mean(optax.softmax_cross_entropy_with_integer_labels(out, y.astype(jnp.int32)))
        if out.shape != y.shape:
            raise ValueError(f"prediction shape {out.shape} != target shape {y.shape}")
        return jnp.mean(jnp.sum(jnp.square(out - y), axis=-1))

    def metrics(self, params: Any, x: jax.Array, y: jax.Array) -> dict[str, jax.Array]:
        out = self.apply(params, x)
        if self.task == "classification":
            y = y.astype(jnp.int32)
            return {
                "loss": jnp.mean(optax.softmax_cross_entropy_with_integer_labels(out, y)),
                "accuracy": jnp.mean((jnp.argmax(out, axis=-1) == y).astype(jnp.float32)),
            }
        sq = jnp.sum(jnp.square(out - y), axis=-1)
        return {"loss": jnp.mean(sq), "mse": jnp.mean(sq)}


def make_model(
    cfg: Mapping[str, Any], input_shape: tuple[int, ...], n_outputs: int, task: str
) -> Model:
    kwargs = dict(cfg)
    name = kwargs.pop("name")
    if name == "mlp":
        net = MLP(n_out=n_outputs, **kwargs)
    elif name == "cnn":
        net = CNN(n_out=n_outputs, **kwargs)
    else:
        raise ValueError(f"unknown model {name!r}; expected mlp or cnn")
    return Model(net, tuple(input_shape), task)
