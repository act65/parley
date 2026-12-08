"""Integration (network): HttpTransport on localhost. Delivery, late-starting peers (retry with
backoff), dead peers (bounded give-up, no hang), concurrency (no lost or duplicated messages under
the inbox lock), rejection of hostile payloads, clean shutdown (port released, daemon threads)."""
import os
import pickle
import socket
import threading
import time

import jax.numpy as jnp
import numpy as np
import pytest
import requests

from parley.launch import free_ports
from parley.transport.http import HttpTransport, parse_address
from parley.types import Message

pytestmark = pytest.mark.network

TEMPLATE = {"w": jnp.zeros((5,), jnp.float32), "b": {"c": jnp.zeros((2, 2), jnp.float32)}}


def _msg(sender, r=0, val=1.0):
    return Message(payload={"w": np.full(5, val, np.float32), "b": {"c": np.full((2, 2), val, np.float32)}},
                   sender=sender, round=r, n_samples=3.0, kind="params")


def _pair(**kw):
    ports = free_ports(3)
    addrs = [f"127.0.0.1:{p}" for p in ports]
    kw = {"send_deadline": 5.0, "request_timeout": 2.0, "max_backoff": 0.5, **kw}
    return addrs, [HttpTransport(i, addrs, TEMPLATE, bind_host="127.0.0.1", **kw) for i in range(2)]


def _wait_drain(t, n, timeout=10.0):
    got, deadline = [], time.monotonic() + timeout
    while len(got) < n and time.monotonic() < deadline:
        got += t.drain()
        time.sleep(0.01)
    return got


def test_parse_address():
    assert parse_address("10.0.0.1:8000") == ("10.0.0.1", 8000)
    assert parse_address("node-3:5000") == ("node-3", 5000)
    for bad in ("nohost", ":80", "host:", "host:abc"):
        with pytest.raises(ValueError):
            parse_address(bad)


def test_send_and_receive_roundtrip():
    _, (a, b) = _pair()
    a.start(), b.start()
    try:
        assert a.send(1, _msg(0, r=4, val=2.5)).result(timeout=10) is True
        got = _wait_drain(b, 1)
        assert len(got) == 1 and got[0].sender == 0 and got[0].round == 4
        np.testing.assert_array_equal(got[0].payload["b"]["c"], np.full((2, 2), 2.5, np.float32))
    finally:
        a.close(), b.close()


def test_peer_that_starts_late_still_receives():
    addrs = [f"127.0.0.1:{p}" for p in free_ports(2)]
    a = HttpTransport(0, addrs, TEMPLATE, bind_host="127.0.0.1", send_deadline=20.0, max_backoff=0.5).start()
    b = None
    try:
        fut = a.send(1, _msg(0))
        time.sleep(1.5)
        assert not fut.done(), "send should still be retrying while the peer is down"
        assert a.stats["delivered"] == 0
        b = HttpTransport(1, addrs, TEMPLATE, bind_host="127.0.0.1").start()
        assert fut.result(timeout=20) is True
        assert len(_wait_drain(b, 1)) == 1
    finally:
        a.close()
        if b is not None:
            b.close()


def test_dead_peer_gives_up_within_deadline_and_close_is_prompt():
    _, (a, b) = _pair(send_deadline=1.5)
    b.close()  # never serves
    a.start()
    t0 = time.monotonic()
    try:
        assert a.send(1, _msg(0)).result(timeout=15) is False
        assert time.monotonic() - t0 < 10, "give-up took far longer than send_deadline"
        assert a.stats["failed"] == 1
        a.send_deadline = 60.0
        fut = a.send(1, _msg(0))  # a second, long-retrying send...
    finally:
        t1 = time.monotonic()
        a.close()  # ...must be aborted by close()
    assert time.monotonic() - t1 < 5
    assert fut.cancelled() or fut.result(timeout=1) is False


def test_concurrent_senders_no_loss_no_duplicates():
    _, (a, b) = _pair()
    a.start(), b.start()
    n_threads, per = 4, 25
    try:
        def worker(k):
            for j in range(per):
                a.send(1, _msg(0, r=k * per + j))
        ths = [threading.Thread(target=worker, args=(k,)) for k in range(n_threads)]
        [t.start() for t in ths]
        [t.join() for t in ths]
        assert a.flush(timeout=30)
        got = _wait_drain(b, n_threads * per)
        rounds = sorted(m.round for m in got)
        assert rounds == list(range(n_threads * per)), "messages lost or duplicated"
    finally:
        a.close(), b.close()


def test_hostile_and_disallowed_payloads_rejected(tmp_path):
    addrs, (a, b) = _pair(allowed_senders=[0])
    b.start()
    url = f"http://{addrs[1]}/message"
    marker = tmp_path / "pwned"

    class Evil:
        def __reduce__(self):
            return (open, (str(marker), "w"))

    try:
        r = requests.post(url, data=pickle.dumps(Evil()), timeout=5)
        assert r.status_code == 400 and not os.path.exists(marker)
        from parley.transport.wire import encode
        r = requests.post(url, data=encode(_msg(2)), timeout=5)  # node 2 is not an allowed sender
        assert r.status_code == 403
        r = requests.post(url, data=encode(_msg(1)), timeout=5)  # claims to be the receiver itself
        assert r.status_code == 403
        assert b.drain() == [] and b.stats["rejected"] == 3
        assert requests.get(f"http://{addrs[1]}/health", timeout=5).json()["status"] == "ok"
    finally:
        a.close(), b.close()


def test_close_releases_port_and_threads_are_daemons():
    _, (a, b) = _pair()
    a.start()
    assert a._thread.daemon
    port = a.port
    a.close(), b.close()
    a.close()  # idempotent
    # Our listening socket is closed and nothing accepts on the port any more. (Re-binding the port
    # here is NOT a reliable check: on a busy host another process's outgoing connection can take
    # the freed ephemeral port as its source port between close() and bind(); seen on devbox
    # 2026-12-08 in 32/200 trials while bare werkzeug and this transport released correctly.)
    assert a._server.socket.fileno() == -1, "close() must close the listening socket"
    assert not a._thread.is_alive(), "close() must stop the server thread"
    with pytest.raises(OSError):
        socket.create_connection(("127.0.0.1", port), timeout=1).close()
