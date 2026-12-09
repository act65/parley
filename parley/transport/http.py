"""HTTP transport: one Flask (werkzeug) server per node + a thread pool of ``requests`` senders.

    t = HttpTransport(node_id, addresses, template, bind_host="0.0.0.0", ...)
    t.start()                       serve POST /message and GET /health on bind_host:<own port>
    t.send(peer_id, message)        non-blocking; returns a Future[bool] (True = delivered)
    t.drain() -> list[Message]      received since last drain (thread-safe swap under a lock)
    t.flush(timeout) -> bool        wait for outstanding sends
    t.close()                       abort retries, stop the server; idempotent

Sends retry with exponential backoff (``initial_backoff`` doubling up to ``max_backoff``) on
connection errors and 5xx until ``send_deadline`` seconds have passed, so a peer may start late;
then the send is abandoned and logged. 4xx answers are not retried (the payload is bad).
The receiver decodes with ``wire.decode`` against its own template and answers 400 on any
malformed payload, 403 if the sender is not an allowed in-neighbour.
"""
from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor, wait
from typing import Iterable

import jax
import numpy as np
import requests
from flask import Flask, Response, request
from werkzeug.serving import make_server

from parley.transport.wire import WireError, decode, encode
from parley.types import Message, PyTree

__all__ = ["HttpTransport", "parse_address"]

log = logging.getLogger(__name__)
logging.getLogger("werkzeug").setLevel(logging.WARNING)


def parse_address(address: str) -> tuple[str, int]:
    host, sep, port = str(address).rpartition(":")
    if not sep or not host or not port.isdigit():
        raise ValueError(f"address must be host:port, got {address!r}")
    return host, int(port)


class HttpTransport:
    def __init__(
        self,
        node_id: int,
        addresses: list[str],
        template: PyTree,
        *,
        bind_host: str = "0.0.0.0",
        allowed_senders: Iterable[int] | None = None,
        request_timeout: float = 10.0,
        send_deadline: float = 900.0,
        initial_backoff: float = 0.2,
        max_backoff: float = 10.0,
        max_workers: int = 8,
    ):
        self.node_id = node_id
        self.addresses = [parse_address(a) for a in addresses]
        self.template = template
        self.allowed = None if allowed_senders is None else set(allowed_senders)
        self.request_timeout = request_timeout
        self.send_deadline = send_deadline
        self.initial_backoff = initial_backoff
        self.max_backoff = max_backoff
        self.stats = {"received": 0, "rejected": 0, "delivered": 0, "failed": 0}

        self._inbox: list[Message] = []
        self._lock = threading.Lock()
        self._closing = threading.Event()
        self._futures: list[Future] = []
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix=f"send-{node_id}")
        self._session = requests.Session()

        n_params = sum(int(np.asarray(x).size) for x in jax.tree.leaves(template))
        app = Flask(f"parley-node-{node_id}")
        app.config["MAX_CONTENT_LENGTH"] = 16 * n_params + (1 << 20)
        app.add_url_rule("/message", "message", self._receive, methods=["POST"])
        app.add_url_rule("/health", "health", lambda: {"node": self.node_id, "status": "ok"})
        _, port = self.addresses[node_id]
        self._server = make_server(bind_host, port, app, threaded=True)
        self.port = self._server.server_port
        self._thread = threading.Thread(target=self._server.serve_forever, name=f"http-{node_id}", daemon=True)

    # -- server side -------------------------------------------------------------------------
    def _receive(self) -> Response | tuple:
        try:
            msg = decode(request.get_data(), self.template, n_nodes=len(self.addresses))
        except WireError as e:
            with self._lock:
                self.stats["rejected"] += 1
            log.warning("node %d rejected a message: %s", self.node_id, e)
            return {"status": "error", "reason": str(e)[:200]}, 400
        if msg.sender == self.node_id or (self.allowed is not None and msg.sender not in self.allowed):
            with self._lock:
                self.stats["rejected"] += 1
            return {"status": "error", "reason": f"sender {msg.sender} not allowed"}, 403
        with self._lock:
            self._inbox.append(msg)
            self.stats["received"] += 1
        return {"status": "ok"}

    def start(self) -> "HttpTransport":
        self._thread.start()
        return self

    def drain(self) -> list[Message]:
        with self._lock:
            out, self._inbox = self._inbox, []
        return out

    # -- client side -------------------------------------------------------------------------
    def _post(self, peer_id: int, body: bytes) -> bool:
        host, port = self.addresses[peer_id]
        url = f"http://{host}:{port}/message"
        deadline = time.monotonic() + self.send_deadline
        backoff, attempt = self.initial_backoff, 0
        while not self._closing.is_set():
            attempt += 1
            try:
                r = self._session.post(
                    url, data=body, timeout=self.request_timeout,
                    headers={"Content-Type": "application/msgpack"},
                )
                if r.status_code == 200:
                    with self._lock:
                        self.stats["delivered"] += 1
                    return True
                if 400 <= r.status_code < 500:
                    log.error("node %d -> %d: rejected (%d) %s", self.node_id, peer_id, r.status_code, r.text[:200])
                    break
                reason = f"HTTP {r.status_code}"
            except requests.RequestException as e:
                reason = type(e).__name__
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                log.error("node %d -> %d: giving up after %d attempts (%s)", self.node_id, peer_id, attempt, reason)
                break
            if attempt == 1 or attempt % 10 == 0:
                log.info("node %d -> %d: attempt %d failed (%s), retrying", self.node_id, peer_id, attempt, reason)
            self._closing.wait(min(backoff, remaining))
            backoff = min(2 * backoff, self.max_backoff)
        with self._lock:
            self.stats["failed"] += 1
        return False

    def send(self, peer_id: int, message: Message) -> Future:
        return self.send_bytes(peer_id, encode(message))

    def send_bytes(self, peer_id: int, body: bytes) -> Future:
        fut = self._executor.submit(self._post, peer_id, body)
        with self._lock:
            self._futures = [f for f in self._futures if not f.done()] + [fut]
        return fut

    def flush(self, timeout: float | None = None) -> bool:
        with self._lock:
            futures = list(self._futures)
        _, not_done = wait(futures, timeout=timeout)
        return not not_done

    def close(self) -> None:
        if self._closing.is_set():
            return
        self._closing.set()
        self._executor.shutdown(wait=True, cancel_futures=True)
        if self._thread.is_alive():
            self._server.shutdown()  # returns when serve_forever's loop ends, not when the thread does
            self._thread.join(timeout=5)
        self._server.server_close()
        self._session.close()
