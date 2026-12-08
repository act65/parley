"""Communication graphs: who sends to whom, which nodes hold data, and mixing weights.

Builds a ``Topology`` (directed adjacency ``A[i, j] = True`` iff node i sends to node j, plus the
set of data-less "server" nodes) with factories:

    star(n, server=0)             server 0 <-> every client; clients do not talk to each other
    ring(n)                       i <-> i +/- 1 (mod n)
    complete(n)                   everyone <-> everyone
    random_regular(n, degree, seed)  uniform-ish random d-regular connected graph, deterministic in seed
    make_topology(name, n_nodes, **kwargs)

Interface used by the rest of the package:
    topo.n_nodes, topo.out_neighbours(i), topo.in_neighbours(i), topo.has_data(i),
    topo.data_nodes(), topo.silo_index(i), topo.mixing_weights()

``mixing_weights()`` returns the Metropolis-Hastings matrix of the (undirected) graph over all
nodes: W[i, j] = 1 / (1 + max(d_i, d_j)) on edges,
W[i, i] = 1 - sum_j W[i, j]. It is symmetric and doubly stochastic, so repeated mixing
x <- W x converges to the plain average on a connected graph (the gossip hook, R3).
"""
from __future__ import annotations

import dataclasses

import numpy as np

__all__ = [
    "Topology",
    "star",
    "ring",
    "complete",
    "random_regular",
    "make_topology",
    "metropolis_hastings",
    "is_connected",
]


@dataclasses.dataclass(frozen=True, eq=False)
class Topology:
    name: str
    adjacency: np.ndarray
    """bool (n, n); adjacency[i, j] iff i sends to j. Diagonal is False."""
    servers: frozenset[int] = frozenset()
    """Data-less nodes. They merge what they receive before sending (see runtime.py)."""

    def __post_init__(self):
        a = np.asarray(self.adjacency, dtype=bool)
        if a.ndim != 2 or a.shape[0] != a.shape[1]:
            raise ValueError(f"adjacency must be square, got shape {a.shape}")
        if np.any(np.diag(a)):
            raise ValueError("self-loops are not allowed")
        a.setflags(write=False)
        object.__setattr__(self, "adjacency", a)
        object.__setattr__(self, "servers", frozenset(int(s) for s in self.servers))

    @property
    def n_nodes(self) -> int:
        return self.adjacency.shape[0]

    def out_neighbours(self, i: int) -> list[int]:
        return [int(j) for j in np.flatnonzero(self.adjacency[i])]

    def in_neighbours(self, i: int) -> list[int]:
        return [int(j) for j in np.flatnonzero(self.adjacency[:, i])]

    def has_data(self, i: int) -> bool:
        return i not in self.servers

    def data_nodes(self) -> list[int]:
        return [i for i in range(self.n_nodes) if self.has_data(i)]

    def silo_index(self, i: int) -> int:
        """Data-holding nodes take silos 0, 1, ... in node-id order."""
        if not self.has_data(i):
            raise ValueError(f"node {i} is a server and holds no data")
        return self.data_nodes().index(i)

    def is_symmetric(self) -> bool:
        return bool(np.array_equal(self.adjacency, self.adjacency.T))

    def mixing_weights(self) -> np.ndarray:
        return metropolis_hastings(self.adjacency)


def metropolis_hastings(adjacency: np.ndarray) -> np.ndarray:
    """Metropolis-Hastings mixing matrix of an undirected graph (float64, symmetric, doubly
    stochastic, non-negative, zero off the edge set)."""
    a = np.asarray(adjacency, dtype=bool)
    if not np.array_equal(a, a.T):
        raise ValueError("Metropolis-Hastings weights need an undirected (symmetric) graph")
    deg = a.sum(axis=1)
    w = np.where(a, 1.0 / (1.0 + np.maximum(deg[:, None], deg[None, :])), 0.0)
    w[np.diag_indices_from(w)] = 1.0 - w.sum(axis=1)
    return w


def is_connected(adjacency: np.ndarray) -> bool:
    a = np.asarray(adjacency, dtype=bool)
    a = a | a.T
    seen, frontier = {0}, [0]
    while frontier:
        i = frontier.pop()
        for j in np.flatnonzero(a[i]):
            if int(j) not in seen:
                seen.add(int(j))
                frontier.append(int(j))
    return len(seen) == a.shape[0]


def _check_n(n: int, minimum: int = 2) -> None:
    if n < minimum:
        raise ValueError(f"need at least {minimum} nodes, got {n}")


def star(n: int, server: int = 0) -> Topology:
    _check_n(n)
    a = np.zeros((n, n), dtype=bool)
    a[server, :] = True
    a[:, server] = True
    a[server, server] = False
    return Topology("star", a, frozenset({server}))


def ring(n: int) -> Topology:
    _check_n(n)
    a = np.zeros((n, n), dtype=bool)
    for i in range(n):
        a[i, (i + 1) % n] = a[i, (i - 1) % n] = True
    np.fill_diagonal(a, False)
    return Topology("ring", a)


def complete(n: int) -> Topology:
    _check_n(n)
    a = ~np.eye(n, dtype=bool)
    return Topology("complete", a)


def random_regular(n: int, degree: int, seed: int = 0, max_tries: int = 1000) -> Topology:
    """Random connected ``degree``-regular simple graph (pairing model with rejection)."""
    _check_n(n)
    if not 1 <= degree < n or (n * degree) % 2:
        raise ValueError(f"no {degree}-regular graph on {n} nodes (need 1 <= d < n, n*d even)")
    rng = np.random.default_rng(seed)
    for _ in range(max_tries):
        stubs = rng.permutation(np.repeat(np.arange(n), degree)).reshape(-1, 2)
        a = np.zeros((n, n), dtype=bool)
        ok = True
        for i, j in stubs:
            if i == j or a[i, j]:
                ok = False
                break
            a[i, j] = a[j, i] = True
        if ok and is_connected(a):
            return Topology("random_regular", a)
    raise RuntimeError(f"failed to sample a connected {degree}-regular graph on {n} nodes")


def make_topology(name: str, n_nodes: int, degree: int = 2, seed: int = 0) -> Topology:
    if name == "star":
        return star(n_nodes)
    if name == "ring":
        return ring(n_nodes)
    if name == "complete":
        return complete(n_nodes)
    if name == "random_regular":
        return random_regular(n_nodes, degree, seed)
    raise ValueError(f"unknown topology {name!r}; expected star, ring, complete, random_regular")
