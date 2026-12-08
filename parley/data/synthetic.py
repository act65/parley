"""Synthetic federated datasets (regression), ports of the 2025 prototype's ``SimpleDataset`` and
``FeSimple`` to the ``FederatedDataset`` protocol in ``base.py``.

Builds
    ``Simple``   IID linear regression, y = sum_d (2 x_d + 1), x ~ N(0, I). Every silo has the
                 same distribution; a control for "heterogeneity matters".
    ``FeSimple`` heterogeneous regression. Inputs come from a shared Gaussian mixture, but each
                 silo has its own mixture weights (Dirichlet(alpha), small alpha = each silo
                 sees mostly one cluster), its own size, and a silo-specific label shift
                 (w_s, b_s). The target is ``y = sum_d (2 w_s g(x_d) + 1 + b_s)`` with
                 g = identity ("linear", the legacy target) or g = sin ("sine", which a model
                 trained on one cluster cannot extrapolate to the others).

Both are fully determined by their constructor arguments (``seed`` included): ``silo(i)`` returns
the same arrays every call. This fixes the legacy bug where ``FeSimple`` re-sampled its cluster
centres, mixture weights and label noise on every epoch (legacy ``load_data`` drew them from the
per-epoch key). Each silo's examples are split once into train and held-out test.
"""
from __future__ import annotations

from typing import Literal

import numpy as np

from parley.data.base import Silo

__all__ = ["Simple", "FeSimple"]


def _split(x: np.ndarray, y: np.ndarray, n_test: int) -> Silo:
    return Silo(
        x_train=x[n_test:], y_train=y[n_test:], x_test=x[:n_test], y_test=y[:n_test]
    )


class _Pooled:
    """Mixin: ``central_test`` pools the silos' held-out splits, in silo order."""

    n_silos: int
    _silos: list[Silo]

    def silo(self, i: int) -> Silo:
        if not 0 <= i < self.n_silos:
            raise IndexError(f"silo {i} out of range [0, {self.n_silos})")
        return self._silos[i]

    def central_test(self) -> tuple[np.ndarray, np.ndarray]:
        xs = np.concatenate([s.x_test for s in self._silos])
        ys = np.concatenate([s.y_test for s in self._silos])
        return xs, ys


class Simple(_Pooled):
    """IID linear regression: x ~ N(0, I_dims), y = sum(2 x + 1), shape (n, 1).

    Args:
        n_silos: number of silos.
        n_train: training examples per silo.
        n_test: held-out examples per silo.
        dims: input dimension.
        seed: determines every array.
    """

    task: Literal["regression"] = "regression"
    n_outputs = 1

    def __init__(
        self, n_silos: int = 2, n_train: int = 200, n_test: int = 50, dims: int = 4, seed: int = 0
    ):
        self.n_silos = n_silos
        self.input_shape = (dims,)
        self._silos = []
        for i in range(n_silos):
            rng = np.random.default_rng([seed, i])
            x = rng.standard_normal((n_train + n_test, dims)).astype(np.float32)
            y = np.sum(2 * x + 1, axis=1, keepdims=True).astype(np.float32)
            self._silos.append(_split(x, y, n_test))


class FeSimple(_Pooled):
    """Heterogeneous regression: shared Gaussian-mixture inputs, per-silo mixture weights,
    sizes and label shift. See the module docstring for the generative model.

    Args:
        n_silos: number of silos.
        n_components: mixture components shared by all silos.
        dims: input dimension.
        alpha: Dirichlet concentration of each silo's mixture weights. Small (0.1) = each silo
            sees mostly one component; large (100) = nearly IID.
        min_size, max_size: each silo's total size (train + test) is uniform in this range.
        test_fraction: fraction of each silo held out.
        component_scale: std of the component means (legacy: 2).
        std_range: per-component, per-dim std is uniform in this range (legacy: (0.5, 3)).
        label_shift: w_s = 1 + U(-label_shift, label_shift), b_s = label_shift * N(0, 1).
            0 means every silo has the same labelling function (pure covariate shift).
        target: "linear" (legacy) or "sine".
        noise_std: std of additive Gaussian label noise.
        seed: determines every array.
    """

    task: Literal["regression"] = "regression"
    n_outputs = 1

    def __init__(
        self,
        n_silos: int = 4,
        n_components: int = 3,
        dims: int = 4,
        alpha: float = 0.3,
        min_size: int = 100,
        max_size: int = 500,
        test_fraction: float = 0.25,
        component_scale: float = 2.0,
        std_range: tuple[float, float] = (0.5, 1.0),
        label_shift: float = 0.1,
        target: Literal["linear", "sine"] = "linear",
        noise_std: float = 0.0,
        seed: int = 0,
    ):
        if target not in ("linear", "sine"):
            raise ValueError(f"target must be 'linear' or 'sine', got {target!r}")
        if not 0 < test_fraction < 1:
            raise ValueError(f"test_fraction must be in (0, 1), got {test_fraction}")
        self.n_silos = n_silos
        self.input_shape = (dims,)
        self.target = target

        shared = np.random.default_rng([seed, 2**31 - 1])
        self.component_means = shared.normal(0, component_scale, (n_components, dims))
        self.component_stds = shared.uniform(*std_range, (n_components, dims))
        self.mixture_weights = shared.dirichlet(np.full(n_components, alpha), size=n_silos)
        self.sizes = shared.integers(min_size, max_size + 1, size=n_silos)
        self.w = 1 + shared.uniform(-label_shift, label_shift, size=n_silos)
        self.b = label_shift * shared.standard_normal(n_silos)

        self._silos = []
        for i in range(n_silos):
            rng = np.random.default_rng([seed, i])
            n = int(self.sizes[i])
            comp = rng.choice(n_components, size=n, p=self.mixture_weights[i])
            x = self.component_means[comp] + rng.standard_normal((n, dims)) * self.component_stds[comp]
            y = self.labelling_function(i, x) + noise_std * rng.standard_normal((n, 1))
            n_test = max(1, int(round(test_fraction * n)))
            self._silos.append(_split(x.astype(np.float32), y.astype(np.float32), n_test))

    def labelling_function(self, i: int, x: np.ndarray) -> np.ndarray:
        """Noise-free target of silo ``i``: sum_d (2 w_i g(x_d) + 1 + b_i), shape (n, 1)."""
        g = np.sin(x) if self.target == "sine" else x
        return np.sum(2 * self.w[i] * g + 1 + self.b[i], axis=1, keepdims=True)
