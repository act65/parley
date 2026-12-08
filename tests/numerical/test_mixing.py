"""Numerical: Metropolis-Hastings mixing weights (the gossip hook, R3).

Claims: W is symmetric, non-negative, doubly stochastic, supported on edges + diagonal; repeated
mixing converges to the plain average on connected graphs. Control: naive "uniform over
neighbours + self" weights on an irregular graph (a star) are row- but not column-stochastic and
converge to a degree-weighted average, not the mean.
"""
import numpy as np
import pytest

from parley.topology import complete, metropolis_hastings, random_regular, ring, star

GRAPHS = {"ring5": ring(5), "complete4": complete(4), "star5": star(5), "rr8": random_regular(8, 3, seed=0)}


@pytest.mark.parametrize("name", GRAPHS)
def test_mh_weights_properties(name):
    t = GRAPHS[name]
    W = t.mixing_weights()
    assert np.allclose(W, W.T) and np.all(W >= -1e-15)
    assert np.allclose(W.sum(axis=0), 1) and np.allclose(W.sum(axis=1), 1)
    off = ~np.eye(t.n_nodes, dtype=bool)
    assert np.all(W[off & ~t.adjacency] == 0), "weight on a non-edge"
    assert np.all(W[t.adjacency] > 0)


@pytest.mark.parametrize("name", GRAPHS)
def test_mixing_converges_to_average(name):
    W = GRAPHS[name].mixing_weights()
    x = np.random.default_rng(0).normal(size=(W.shape[0], 3))
    y = np.linalg.matrix_power(W, 300) @ x
    np.testing.assert_allclose(y, np.broadcast_to(x.mean(axis=0), y.shape), atol=1e-6,
                               err_msg=f"gossip on {name} does not reach the average")


def test_control_uniform_weights_on_star_miss_the_average():
    a = star(5).adjacency
    U = (a + np.eye(5)) / (a.sum(axis=1, keepdims=True) + 1)
    x = np.arange(5.0)
    y = np.linalg.matrix_power(U, 300) @ x
    assert not np.allclose(y, x.mean(), atol=1e-2)
    np.testing.assert_allclose(np.linalg.matrix_power(star(5).mixing_weights(), 300) @ x, x.mean(), atol=1e-6)


def test_mh_needs_symmetric_graph():
    a = np.zeros((3, 3), bool)
    a[0, 1] = True
    with pytest.raises(ValueError):
        metropolis_hastings(a)
