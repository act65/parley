"""The dataset protocol shared by every federated dataset.

A federated dataset is a fixed partition of data into ``n_silos`` silos (one per client/node).
Each silo has its own train split and its own held-out test split, so a node can report a
metric on data it did not train on. ``central_test`` is a pooled held-out set used to score a
global (or consensus) model.

Arrays are numpy (host memory); batching moves them to device. Inputs are float32, labels are
int32 for classification and float32 of shape ``(n, n_outputs)`` for regression.
"""
from __future__ import annotations

import dataclasses
from typing import Iterator, Literal, Protocol

import jax
import numpy as np


@dataclasses.dataclass(frozen=True)
class Silo:
    """One client's data."""

    x_train: np.ndarray
    """Inputs, shape (n_train, *input_shape), float32."""
    y_train: np.ndarray
    """Labels, int32 (n_train,) for classification; float32 (n_train, n_outputs) for regression."""
    x_test: np.ndarray
    """Held-out inputs from the same client distribution."""
    y_test: np.ndarray
    """Held-out labels."""

    @property
    def n_train(self) -> int:
        return len(self.x_train)


class FederatedDataset(Protocol):
    n_silos: int
    """Number of silos (clients)."""
    input_shape: tuple[int, ...]
    """Shape of a single input, e.g. (28, 28, 1)."""
    n_outputs: int
    """Number of classes (classification) or output dimension (regression)."""
    task: Literal["classification", "regression"]

    def silo(self, i: int) -> Silo:
        """Data of silo ``i`` (0 <= i < n_silos). Deterministic: same object/values every call."""
        ...

    def central_test(self) -> tuple[np.ndarray, np.ndarray]:
        """Pooled held-out (x, y) over all silos, for scoring a global model."""
        ...


def batches(
    key: jax.Array, x: np.ndarray, y: np.ndarray, batch_size: int
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Infinite stream of shuffled minibatches; reshuffles each epoch using ``key``.

    Every batch has exactly ``batch_size`` rows (the last partial batch of an epoch is dropped),
    so jitted steps never recompile. Requires ``len(x) >= batch_size``.
    """
    n = len(x)
    if n < batch_size:
        raise ValueError(f"silo has {n} examples, fewer than batch_size={batch_size}")
    while True:
        key, sub = jax.random.split(key)
        perm = np.asarray(jax.random.permutation(sub, n))
        for i in range(0, n - batch_size + 1, batch_size):
            idx = perm[i : i + batch_size]
            yield x[idx], y[idx]
