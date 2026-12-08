"""Transport protocol: how messages move between nodes. Algorithms never see it.

    send(peer_id, message) -> None     non-blocking; delivery is best effort
    drain() -> list[Message]           every message received since the last drain (each once)
    close() -> None

Implementations: ``memory.py`` (in-process, deterministic, simulated delay/drop) and
``http.py`` (one process per node, msgpack over HTTP).
"""
from __future__ import annotations

from typing import Protocol

from parley.types import Message

__all__ = ["Transport"]


class Transport(Protocol):
    def send(self, peer_id: int, message: Message) -> None: ...

    def drain(self) -> list[Message]: ...

    def close(self) -> None: ...
