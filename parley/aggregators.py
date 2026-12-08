"""Aggregators: pure functions ``aggregate(updates, weights) -> pytree``.

Interface (every aggregator, robust ones included):

    aggregate(updates: Sequence[PyTree], weights: jax.Array | None) -> PyTree

``updates`` is a non-empty list of pytrees with identical structure (params or deltas);
``weights`` is a 1-D array of non-negative per-update weights (e.g. sample counts), or None.
Aggregators that ignore weights must still accept the argument. Weights need not sum to 1.

Registry: ``AGGREGATORS[name]``; ``make_aggregator(name, **kwargs)`` binds keyword options
(config: ``algorithm.aggregator`` and ``algorithm.aggregator_kwargs``).

Robust aggregators (R4). n = number of updates, k = number of Byzantine (arbitrary) updates.

    name               kwargs                    output bounded for (k arbitrary outliers)
    median             -                         k < n/2          (coordinate-wise)
    trimmed_mean       trim (int count per side, k <= b         b = trim, or floor(trim * n) for a float
                       or float fraction < 0.5)
    krum               f, m=1 (m > 1: Multi-Krum) k <= f, needs n >= 2f + 3 (Blanchard et al. 2017)
    geometric_median   nu, max_iter, tol         k < n/2          Weiszfeld + Vardi-Zhang step (RFA, Pillutla et al. 2022)
    centered_clipping  tau, n_iter=1             any k per call: |out - centre| <= n_iter * tau;
                                                 the fixed point (n_iter -> inf) has breakdown 1/2
                                                 (Karimireddy, He & Jaggi 2021)

Distances (Krum, geometric median, clipping) use the global L2 norm of the whole flattened
pytree, never per leaf. Coordinate-wise rules act on every scalar of every leaf.

**Weight policy: robust aggregators IGNORE ``weights``.** The weight is the sender's reported
``n_samples``, which a Byzantine node controls (``attacks.py``: ``report_n_samples``). Any rule
that trusts it can be hijacked by one node (``weighted_mean`` is: see
``tests/numerical/test_robust_aggregators.py::test_lying_n_samples_hijacks_weighted_mean``), and
capping needs a trusted per-node bound that the protocol does not have. The breakdown points
above are stated in numbers of nodes, which is what unweighted rules give. Use ``mean`` /
``weighted_mean`` only when every node is trusted.

**Stateful aggregators.** ``centered_clipping`` needs the previous aggregate as its centre. It is
a ``CenteredClipping`` object with ``stateful = True`` and a ``center=`` keyword. Algorithms call
every aggregator through ``aggregate_with_state(aggregator, updates, weights, extras)``, which
for stateful ones reads the centre from ``NodeState.extras[CENTER_KEY]`` (zeros in the first
round, as in the paper's v_0 = 0) and stores the new aggregate there. So the state lives in the
aggregating node's own ``NodeState``: one per node, which also holds for gossip (R3).

**Too few updates: fall back to the median.** ``trimmed_mean`` needs ``n > 2b`` and ``krum``
needs ``n >= 2f + 3`` (and ``m <= n - f``). Under message drops (``delivery.drop_prob``) or dead
peers a server can receive fewer. Then the rule returns the coordinate-wise ``median`` of what
arrived instead of raising, logs a warning, and increments ``FALLBACK_COUNTS[name]`` (a
process-wide ``collections.Counter``; ``reset_fallback_counts()`` clears it). The median is the
robust rule with no minimum n (breakdown k < n/2). Invalid kwargs (negative f, trim fraction
>= 0.5, m < 1) still raise. Under jit the check runs at trace time (it depends only on n), so
the warning and the count are per trace, not per call.

All aggregators here are jit-compatible (``jax.jit(lambda u: agg(u, None))(updates)``) given
static kwargs; argument checks depend only on ``len(updates)``.
"""
from __future__ import annotations

import collections
import dataclasses
import functools
import logging
import numbers
from typing import Any, Callable, Sequence

import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree

from parley.types import PyTree

Aggregator = Callable[[Sequence[PyTree], "jax.Array | None"], PyTree]

log = logging.getLogger(__name__)

FALLBACK_COUNTS: collections.Counter = collections.Counter()
"""Number of calls (per aggregator name) that fell back to the median for lack of updates."""


def reset_fallback_counts() -> None:
    FALLBACK_COUNTS.clear()


def _fallback_to_median(name: str, reason: str, updates: Sequence[PyTree]) -> PyTree:
    FALLBACK_COUNTS[name] += 1
    log.warning("%s: %s; falling back to the coordinate-wise median of the %d updates received",
                name, reason, len(updates))
    return median(updates)

__all__ = [
    "Aggregator",
    "mean",
    "weighted_mean",
    "median",
    "trimmed_mean",
    "krum",
    "geometric_median",
    "CenteredClipping",
    "centered_clipping",
    "aggregate_with_state",
    "CENTER_KEY",
    "AGGREGATORS",
    "make_aggregator",
    "FALLBACK_COUNTS",
    "reset_fallback_counts",
    "stack",
    "flatten_updates",
]


def stack(updates: Sequence[PyTree]) -> PyTree:
    """Stack a list of pytrees leafwise along a new leading axis."""
    if len(updates) == 0:
        raise ValueError("cannot aggregate an empty list of updates")
    return jax.tree.map(lambda *xs: jnp.stack(xs), *updates)


def flatten_updates(updates: Sequence[PyTree]) -> tuple[jax.Array, Callable[[jax.Array], PyTree]]:
    """(n, d) matrix of the flattened updates and the function mapping a (d,) row back to a pytree."""
    if len(updates) == 0:
        raise ValueError("cannot aggregate an empty list of updates")
    _, unravel = ravel_pytree(updates[0])
    return jnp.stack([ravel_pytree(u)[0] for u in updates]), unravel


def mean(updates: Sequence[PyTree], weights: jax.Array | None = None) -> PyTree:
    """Unweighted mean; ``weights`` is ignored."""
    return jax.tree.map(lambda x: jnp.mean(x, axis=0), stack(updates))


def weighted_mean(updates: Sequence[PyTree], weights: jax.Array | None = None) -> PyTree:
    """sum_i w_i u_i / sum_i w_i. ``weights=None`` gives the plain mean. NOT robust: one sender
    reporting a huge weight moves the output to its own update."""
    if weights is None:
        return mean(updates)
    w = jnp.asarray(weights, dtype=jnp.float32)
    if w.shape != (len(updates),):
        raise ValueError(f"weights shape {w.shape} != ({len(updates)},)")
    if bool(jnp.any(w < 0)) or not float(jnp.sum(w)) > 0:
        raise ValueError(f"weights must be non-negative with a positive sum, got {w}")
    w = w / jnp.sum(w)
    return jax.tree.map(lambda x: jnp.tensordot(w, x, axes=1).astype(x.dtype), stack(updates))


# ---- coordinate-wise rules -------------------------------------------------------------------


def median(updates: Sequence[PyTree], weights: jax.Array | None = None) -> PyTree:
    """Coordinate-wise median (mean of the two middle values for even n). Ignores ``weights``."""
    return jax.tree.map(lambda x: jnp.median(x, axis=0).astype(x.dtype), stack(updates))


def _trim_b(trim: int | float, n: int) -> int:
    """``trim`` validated: the count per side (int), or ``floor(trim * n)`` for a fraction."""
    if isinstance(trim, bool) or not isinstance(trim, (numbers.Integral, float)):
        raise ValueError(f"trim must be an int count or a float fraction, got {trim!r}")
    if not isinstance(trim, numbers.Integral):
        if not 0.0 <= trim < 0.5:
            raise ValueError(f"trim fraction must be in [0, 0.5), got {trim}")
        return int(trim * n)
    if trim < 0:
        raise ValueError(f"trim count must be >= 0, got {trim}")
    return int(trim)


def trim_count(trim: int | float, n: int) -> int:
    """Number of values dropped from EACH side: ``trim`` if int, else ``floor(trim * n)``.
    Raises if ``n <= 2b`` (``trimmed_mean`` itself falls back to the median then)."""
    b = _trim_b(trim, n)
    if n <= 2 * b:
        raise ValueError(f"trimmed mean needs n > 2 * trim, got n={n}, trim={b} per side")
    return b


def trimmed_mean(updates: Sequence[PyTree], weights: jax.Array | None = None, *, trim: int | float = 0.1) -> PyTree:
    """Coordinate-wise trimmed mean: per scalar, drop the ``b`` largest and ``b`` smallest values and
    average the remaining ``n - 2b`` (Yin et al. 2018). ``trim``: int = b, float = fraction of n
    per side (b = floor(trim * n)). Ignores ``weights``. Bounded for at most b outliers.
    With ``n <= 2b`` updates: the median (logged, counted; module docstring)."""
    n = len(updates)
    b = _trim_b(trim, n)
    if n <= 2 * b:
        return _fallback_to_median("trimmed_mean", f"needs n > 2 * trim, got n={n}, trim={b} per side", updates)

    def leaf(x):
        s = jnp.sort(x, axis=0)
        return jnp.mean(s[b : n - b], axis=0).astype(x.dtype)

    return jax.tree.map(leaf, stack(updates))


# ---- distance-based rules (global L2 over the flattened pytree) ------------------------------


def _sq_dists(x: jax.Array) -> jax.Array:
    """(n, n) squared Euclidean distances, computed from differences (no cancellation)."""
    diff = x[:, None, :] - x[None, :, :]
    return jnp.sum(diff * diff, axis=-1)


def krum_scores(x: jax.Array, f: int) -> jax.Array:
    """Krum score of each row: sum of squared distances to its n - f - 2 nearest other rows."""
    n = x.shape[0]
    d = _sq_dists(x)
    d = d + jnp.diag(jnp.full((n,), jnp.inf, d.dtype))  # exclude self
    nearest = jnp.sort(d, axis=1)[:, : n - f - 2]
    return jnp.sum(nearest, axis=1)


def krum(updates: Sequence[PyTree], weights: jax.Array | None = None, *, f: int, m: int = 1) -> PyTree:
    """Krum (m=1) / Multi-Krum (m>1) of Blanchard et al. 2017. Each update is scored by the sum of
    squared global-L2 distances to its n - f - 2 nearest neighbours; the output is the mean of
    the m lowest-scoring updates (ties: lowest index). Krum returns one of the inputs exactly.
    Requires n >= 2f + 3 (the paper's condition) and 1 <= m <= n - f; with fewer updates it
    returns the median (logged, counted; module docstring). Ignores ``weights``."""
    n = len(updates)
    if f < 0 or m < 1:
        raise ValueError(f"krum needs f >= 0 and m >= 1, got f={f}, m={m}")
    if n < 2 * f + 3:
        return _fallback_to_median("krum", f"needs n >= 2f + 3, got n={n}, f={f}", updates)
    if m > n - f:
        return _fallback_to_median("krum", f"multi-krum needs m <= n - f, got m={m}, n={n}, f={f}", updates)
    x, unravel = flatten_updates(updates)
    idx = jnp.argsort(krum_scores(x, f), stable=True)[:m]
    return unravel(jnp.mean(x[idx], axis=0))


def _weiszfeld(x: jax.Array, nu: float, max_iter: int, tol: float) -> jax.Array:
    """Weiszfeld's iteration with the Vardi & Zhang (2000) step at data points, started at the mean:

        w_i = 1 / |v - x_i| for inputs farther than nu from v (others "coincide" with v, eta of them)
        T = sum_i w_i x_i / sum_i w_i,   r = |sum_i w_i (x_i - v)|,   g = min(1, eta / r)
        v <- (1 - g) T + g v

    With eta = 0 this is plain Weiszfeld. The smoothed step of RFA, w_i = 1 / max(nu, |v - x_i|),
    stalls when an iterate lands on an input (weight 1/nu): an attacker who sends the mean of the
    others sits exactly at the start point (ALIE with z = 0 does). Vardi-Zhang leaves a data point
    unless it is the median (r <= eta). Stops when the step is < tol * (1 + |v|) or after max_iter."""

    def step(v):
        dist = jnp.sqrt(jnp.sum((x - v) ** 2, axis=1))
        far = dist > nu
        w = jnp.where(far, 1.0 / jnp.where(far, dist, 1.0), 0.0)
        sw = jnp.sum(w)
        t = jnp.where(sw > 0, (w @ x) / jnp.where(sw > 0, sw, 1.0), v)
        r = jnp.sqrt(jnp.sum((w @ (x - v)) ** 2))
        eta = jnp.sum(~far).astype(x.dtype)
        g = jnp.where(r > 0, jnp.minimum(1.0, eta / jnp.where(r > 0, r, 1.0)), 1.0)
        return (1.0 - g) * t + g * v

    def cond(c):
        i, _, moving = c
        return (i < max_iter) & moving

    def body(c):
        i, v, _ = c
        v_new = step(v)
        moved = jnp.sqrt(jnp.sum((v_new - v) ** 2))
        return i + 1, v_new, moved > tol * (1.0 + jnp.sqrt(jnp.sum(v_new**2)))

    _, v, _ = jax.lax.while_loop(cond, body, (0, jnp.mean(x, axis=0), jnp.asarray(True)))
    return v


def geometric_median(
    updates: Sequence[PyTree],
    weights: jax.Array | None = None,
    *,
    nu: float = 1e-6,
    max_iter: int = 500,
    tol: float = 1e-6,
) -> PyTree:
    """Geometric median argmin_v sum_i |v - u_i| (global L2) by Weiszfeld's algorithm, as in RFA
    (Pillutla, Kakade & Harchaoui 2022) with uniform alphas: ``weights`` are ignored (see the
    module's weight policy). ``nu``: inputs closer than nu to the iterate count as coinciding
    with it (Vardi-Zhang step; see ``_weiszfeld`` for why not RFA's smoothing). Breakdown 1/2."""
    x, unravel = flatten_updates(updates)
    return unravel(_weiszfeld(x, nu, max_iter, tol))


CENTER_KEY = "aggregator_center"
"""Key in ``NodeState.extras`` (a dict) under which a stateful aggregator's centre is kept."""


@dataclasses.dataclass(frozen=True)
class CenteredClipping:
    """Centred clipping (Karimireddy, He & Jaggi 2021, "Learning from History"):

        v <- v + (1/n) sum_i clip_tau(u_i - v),   clip_tau(z) = z * min(1, tau / |z|),

    repeated ``n_iter`` times from ``v = center`` (global L2). Each iteration moves v by at most
    tau, so |out - center| <= n_iter * tau whatever the inputs. Stateful: the centre is the
    previous aggregate (``aggregate_with_state``); ``center=None`` means zeros. Ignores ``weights``.
    """

    tau: float
    n_iter: int = 1
    stateful = True

    def __post_init__(self):
        if not self.tau > 0 or self.n_iter < 1:
            raise ValueError(f"centered_clipping needs tau > 0 and n_iter >= 1, got {self.tau}, {self.n_iter}")

    def __call__(
        self, updates: Sequence[PyTree], weights: jax.Array | None = None, center: PyTree | None = None
    ) -> PyTree:
        x, unravel = flatten_updates(updates)
        v = jnp.zeros(x.shape[1], x.dtype) if center is None else ravel_pytree(center)[0].astype(x.dtype)
        tau = jnp.asarray(self.tau, x.dtype)

        def body(_, v):
            z = x - v
            norm = jnp.sqrt(jnp.sum(z * z, axis=1, keepdims=True))
            scale = jnp.minimum(1.0, tau / jnp.maximum(norm, jnp.finfo(x.dtype).tiny))
            return v + jnp.mean(z * scale, axis=0)

        return unravel(jax.lax.fori_loop(0, self.n_iter, body, v))


def centered_clipping(
    updates: Sequence[PyTree], weights: jax.Array | None = None, *, tau: float, n_iter: int = 1,
    center: PyTree | None = None,
) -> PyTree:
    """Functional form of ``CenteredClipping`` with an explicit ``center`` (None = zeros)."""
    return CenteredClipping(tau, n_iter)(updates, weights, center=center)


def aggregate_with_state(
    aggregator: Aggregator, updates: Sequence[PyTree], weights: jax.Array | None, extras: Any
) -> tuple[PyTree, Any]:
    """Call ``aggregator``; for a stateful one (``aggregator.stateful``), pass the centre stored in
    ``extras[CENTER_KEY]`` and store the new aggregate there. ``extras`` must be None or a dict
    (other keys are kept). Returns ``(aggregate, extras)``; stateless aggregators leave extras as is."""
    if not getattr(aggregator, "stateful", False):
        return aggregator(updates, weights), extras
    if extras is not None and not isinstance(extras, dict):
        raise TypeError(f"stateful aggregator needs NodeState.extras to be None or a dict, got {type(extras)}")
    extras = dict(extras or {})
    out = aggregator(updates, weights, center=extras.get(CENTER_KEY))
    extras[CENTER_KEY] = out
    return out, extras


AGGREGATORS: dict[str, Callable[..., Any]] = {
    "mean": mean,
    "weighted_mean": weighted_mean,
    "median": median,
    "trimmed_mean": trimmed_mean,
    "krum": krum,
    "geometric_median": geometric_median,
    "centered_clipping": CenteredClipping,
}
"""Functions are bound with ``functools.partial(fn, **kwargs)``; classes (stateful aggregators)
are instantiated with ``cls(**kwargs)``."""


def make_aggregator(name: str, **kwargs) -> Aggregator:
    if name not in AGGREGATORS:
        raise ValueError(f"unknown aggregator {name!r}; known: {sorted(AGGREGATORS)}")
    fn = AGGREGATORS[name]
    if isinstance(fn, type):
        return fn(**kwargs)
    return functools.partial(fn, **kwargs) if kwargs else fn
