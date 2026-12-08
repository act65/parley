"""Unit + numerical: simulated delivery. Deterministic schedule; drop rate and delay distribution
match their parameters (Monte Carlo, 5-sigma tolerances); messages delivered once, not early."""
import jax
import numpy as np
import pytest

from parley.transport.memory import MemoryNetwork
from parley.types import Message


def _m(sender, r):
    return Message(payload={"x": np.zeros(1)}, sender=sender, round=r)


def test_sync_delivers_same_round_once():
    net = MemoryNetwork(3)
    net.transport(0).send(1, _m(0, 0))
    assert [m.sender for m in net.transport(1).drain()] == [0]
    assert net.transport(1).drain() == [], "a message must be delivered exactly once"


def test_delayed_message_not_delivered_early():
    net = MemoryNetwork(2, max_delay=3, key=jax.random.PRNGKey(1))
    sched = {r: net.schedule(0, 1, r) for r in range(30)}
    r, d = next((r, d) for r, d in sched.items() if d is not None and d > r)
    net.clock = r
    net.transport(0).send(1, _m(0, r))
    for c in range(r, d):
        net.clock = c
        assert net.transport(1).drain() == [], f"delivered at {c}, scheduled for {d}"
    net.clock = d
    assert len(net.transport(1).drain()) == 1


def test_schedule_is_deterministic_in_key_and_independent_of_call_order():
    a = MemoryNetwork(4, max_delay=2, drop_prob=0.3, key=jax.random.PRNGKey(5))
    b = MemoryNetwork(4, max_delay=2, drop_prob=0.3, key=jax.random.PRNGKey(5))
    triples = [(i, j, r) for i in range(4) for j in range(4) for r in range(5) if i != j]
    sa = [a.schedule(*t) for t in triples]
    sb = [b.schedule(*t) for t in reversed(triples)][::-1]
    assert sa == sb
    c = MemoryNetwork(4, max_delay=2, drop_prob=0.3, key=jax.random.PRNGKey(6))
    assert sa != [c.schedule(*t) for t in triples]


@pytest.mark.slow
def test_drop_rate_and_delay_distribution():
    p, D, n = 0.3, 2, 3000
    net = MemoryNetwork(2, max_delay=D, drop_prob=p, key=jax.random.PRNGKey(0))
    s = [net.schedule(0, 1, r) for r in range(n)]
    dropped = np.mean([x is None for x in s])
    assert abs(dropped - p) < 5 * np.sqrt(p * (1 - p) / n), f"drop rate {dropped:.3f} vs {p}"
    delays = np.array([x - r for r, x in enumerate(s) if x is not None])
    freq = np.bincount(delays, minlength=D + 1) / len(delays)
    assert delays.min() == 0 and delays.max() == D
    se = np.sqrt((1 / (D + 1)) * (1 - 1 / (D + 1)) / len(delays))
    assert np.all(np.abs(freq - 1 / (D + 1)) < 5 * se), f"delays not uniform on 0..{D}: {freq}"


def test_bad_parameters_raise():
    with pytest.raises(ValueError):
        MemoryNetwork(2, drop_prob=1.5)
    with pytest.raises(ValueError):
        MemoryNetwork(2, max_delay=-1)
