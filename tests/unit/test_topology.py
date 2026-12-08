"""Unit: graph structure of each topology (neighbours, servers, silo assignment, errors)."""
import numpy as np
import pytest

from parley.topology import complete, is_connected, make_topology, random_regular, ring, star


def test_star_server_zero_talks_to_all_clients_only():
    t = star(5)
    assert t.servers == {0}
    assert t.out_neighbours(0) == [1, 2, 3, 4] and t.in_neighbours(0) == [1, 2, 3, 4]
    for i in range(1, 5):
        assert t.out_neighbours(i) == [0] and t.in_neighbours(i) == [0], f"client {i} must only talk to the server"
    assert t.data_nodes() == [1, 2, 3, 4]
    assert [t.silo_index(i) for i in range(1, 5)] == [0, 1, 2, 3], "clients take silos in id order"
    with pytest.raises(ValueError):
        t.silo_index(0)


@pytest.mark.parametrize("n", [2, 3, 6])
def test_ring_neighbours(n):
    t = ring(n)
    for i in range(n):
        assert set(t.out_neighbours(i)) == {(i - 1) % n, (i + 1) % n} - {i}
    assert t.is_symmetric() and not t.servers


def test_complete_neighbours():
    t = complete(4)
    assert all(t.out_neighbours(i) == [j for j in range(4) if j != i] for i in range(4))


@pytest.mark.parametrize("n,d", [(6, 2), (8, 3), (10, 4)])
def test_random_regular_is_regular_connected_and_seeded(n, d):
    t = random_regular(n, d, seed=1)
    assert np.all(t.adjacency.sum(axis=0) == d) and np.all(t.adjacency.sum(axis=1) == d)
    assert t.is_symmetric() and is_connected(t.adjacency)
    assert np.array_equal(t.adjacency, random_regular(n, d, seed=1).adjacency), "same seed must give the same graph"
    others = [random_regular(n, d, seed=s).adjacency for s in range(2, 8)]
    assert any(not np.array_equal(t.adjacency, o) for o in others), "seed must matter"


@pytest.mark.parametrize("n,d", [(5, 3), (4, 4), (4, 0)])
def test_random_regular_impossible_raises(n, d):
    with pytest.raises(ValueError):
        random_regular(n, d)


def test_make_topology_rejects_unknown_and_tiny():
    with pytest.raises(ValueError):
        make_topology("hypercube", 4)
    with pytest.raises(ValueError):
        star(1)


def test_adjacency_is_read_only():
    t = ring(4)
    with pytest.raises(ValueError):
        t.adjacency[0, 1] = False
