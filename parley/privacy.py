"""Differential privacy for outgoing updates: clip-then-noise Gaussian mechanism + RDP accountant.

Mechanism (applied by ``runtime.py`` to every outgoing message of a data-holding node, R7):

    u  = params - anchor                      (the node's update this round, a pytree)
    u' = u * min(1, C / ||u||_2)              (clip the GLOBAL L2 norm over all leaves to C)
    m  = u' + N(0, (sigma C)^2 I)             (one fresh noise draw per message)

The same noisy ``m`` is sent to every out-neighbour; noise is never re-drawn per neighbour
(otherwise colluding neighbours could average it away).

What the guarantee covers (read this before quoting a number)
------------------------------------------------------------
* Adjacency: two local datasets D, D' of ONE node that differ arbitrarily (any number of records,
  including all of them). Because the whole update is clipped, ||u'(D) - u'(D')|| <= 2C, so each
  release is a Gaussian mechanism with L2 sensitivity 2C and noise std sigma*C, i.e. effective
  noise multiplier z = sigma / 2. ``epsilon()`` uses this (``sensitivity=2.0``) by default.
  This is node-level ("user-level" when a node is one user) DP, which implies record-level DP
  with the same (epsilon, delta). It is conservative: under add/remove-one-record adjacency with
  a sensitivity argument specific to the training procedure it could be tighter; we do not claim
  that.
* Observer: anyone who sees the node's messages (its neighbours, the server, a network
  eavesdropper), over T rounds, even if they adapt what they send back (adaptive composition of
  RDP). The bound holds for every fixed value of the non-noise randomness (init, batch order).
* Not covered: ``n_samples`` (sent in clear; reveals the silo size), message timing, anything a
  node logs or writes to its results file (metrics on local data), the node's final local
  params, and nodes with privacy disabled. Messages of kind "params" are refused when privacy is
  on, because params = anchor + noisy update would leak the anchor when the anchor depends on
  unreleased local state. Floating-point sampling is assumed ideal (cf. Mironov, CCS 2012).
* There is no subsampling amplification: every node uses all its data every round.

Accountant: Renyi DP of the Gaussian mechanism with noise multiplier z (std / sensitivity) is
alpha / (2 z^2) at order alpha (Mironov 2017, Prop. 7); T releases compose to T alpha / (2 z^2);
conversion to (epsilon, delta): epsilon = min_alpha [T alpha / (2 z^2) + log(1/delta)/(alpha-1)]
(Mironov 2017, Prop. 3). Minimising over continuous alpha gives the closed form
epsilon = T/(2 z^2) + sqrt(2 T log(1/delta)) / z, which ``epsilon_closed_form`` returns.
"""
from __future__ import annotations

import dataclasses
import math

import jax
import jax.numpy as jnp
import numpy as np

from parley.types import PyTree

__all__ = [
    "PrivacyConfig",
    "global_l2_norm",
    "clip_by_global_norm",
    "gaussian_mechanism",
    "rdp_gaussian",
    "rdp_to_epsilon",
    "epsilon",
    "epsilon_closed_form",
    "DEFAULT_ORDERS",
]


@dataclasses.dataclass(frozen=True)
class PrivacyConfig:
    enabled: bool = False
    """Apply clip-then-noise to every outgoing message of data-holding nodes."""
    clip_norm: float = 1.0
    """C: global L2 clipping norm of the update."""
    noise_multiplier: float = 1.0
    """sigma: noise std is sigma * C."""
    delta: float = 1e-5
    """Target delta for the reported epsilon."""


def global_l2_norm(tree: PyTree) -> jax.Array:
    leaves = jax.tree.leaves(tree)
    return jnp.sqrt(sum(jnp.sum(jnp.square(x.astype(jnp.float32))) for x in leaves))


def clip_by_global_norm(tree: PyTree, clip_norm: float) -> tuple[PyTree, jax.Array]:
    """Scale ``tree`` so its global L2 norm is at most ``clip_norm``. Returns (clipped, norm)."""
    norm = global_l2_norm(tree)
    scale = jnp.minimum(1.0, clip_norm / jnp.maximum(norm, 1e-30))
    return jax.tree.map(lambda x: (x * scale).astype(x.dtype), tree), norm


def gaussian_mechanism(
    key: jax.Array, update: PyTree, clip_norm: float, noise_multiplier: float
) -> PyTree:
    """Clip ``update`` to global L2 norm ``clip_norm``, then add N(0, (noise_multiplier*clip_norm)^2)."""
    if clip_norm <= 0 or noise_multiplier < 0:
        raise ValueError(f"need clip_norm > 0 and noise_multiplier >= 0, got {clip_norm}, {noise_multiplier}")
    clipped, _ = clip_by_global_norm(update, clip_norm)
    leaves, treedef = jax.tree.flatten(clipped)
    keys = jax.random.split(key, len(leaves))
    std = noise_multiplier * clip_norm
    noisy = [x + std * jax.random.normal(k, x.shape, x.dtype) for x, k in zip(leaves, keys)]
    return jax.tree.unflatten(treedef, noisy)


DEFAULT_ORDERS = 1.0 + np.exp(np.linspace(np.log(1e-3), np.log(1e4), 4000))
"""Renyi orders alpha searched by ``epsilon`` (log-spaced in alpha - 1 from 1e-3 to 1e4)."""


def rdp_gaussian(alpha: np.ndarray | float, z: float) -> np.ndarray:
    """RDP of one Gaussian mechanism with noise multiplier z (std / L2 sensitivity) at order alpha."""
    return np.asarray(alpha, dtype=np.float64) / (2.0 * z**2)


def rdp_to_epsilon(rdp: np.ndarray, alpha: np.ndarray, delta: float) -> np.ndarray:
    """Mironov (2017) Prop. 3: (alpha, rdp)-RDP implies (rdp + log(1/delta)/(alpha-1), delta)-DP."""
    alpha = np.asarray(alpha, dtype=np.float64)
    return rdp + math.log(1.0 / delta) / (alpha - 1.0)


def epsilon(
    noise_multiplier: float,
    steps: int,
    delta: float,
    sensitivity: float = 2.0,
    orders: np.ndarray = DEFAULT_ORDERS,
) -> tuple[float, float]:
    """(epsilon, best alpha) for ``steps`` releases of ``gaussian_mechanism``.

    ``noise_multiplier`` is sigma (noise std = sigma C); ``sensitivity`` is the L2 sensitivity in
    units of C (2 for the node-level adjacency described in the module docstring).
    """
    if not 0 < delta < 1:
        raise ValueError(f"delta must be in (0, 1), got {delta}")
    if steps == 0:
        return 0.0, float("nan")
    if noise_multiplier <= 0:
        return math.inf, float("nan")
    z = noise_multiplier / sensitivity
    eps = rdp_to_epsilon(steps * rdp_gaussian(orders, z), orders, delta)
    i = int(np.argmin(eps))
    return float(eps[i]), float(orders[i])


def epsilon_closed_form(z: float, steps: int, delta: float) -> float:
    """Continuous-alpha minimum of the RDP bound: T/(2 z^2) + sqrt(2 T log(1/delta)) / z.

    ``z`` is the effective noise multiplier (std / sensitivity). Valid when the optimal
    alpha = 1 + z sqrt(2 log(1/delta) / T) lies inside the searched orders.
    """
    return steps / (2 * z**2) + math.sqrt(2 * steps * math.log(1 / delta)) / z
