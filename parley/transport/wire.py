"""Wire format of a ``Message``: msgpack via ``flax.serialization`` (raw little-endian array bytes,
~4 bytes per float32 parameter). NEVER pickle: the 2025 prototype unpickled network input,
which let any peer execute code on the receiver.

    encode(message) -> bytes
    decode(data, template, n_nodes=None) -> Message      raises WireError on anything unexpected

The pytree STRUCTURE is never taken from the wire. The receiver supplies ``template`` (its own
params); the payload must have exactly the template's nested keys, shapes and dtypes, or it is
rejected. msgpack carries only maps, lists, strings, numbers and flax's ndarray extension (shape,
dtype name, raw buffer); object dtypes cannot be decoded from a buffer, so no code path runs
constructors chosen by the sender.
"""
from __future__ import annotations

from typing import Any

import jax
import numpy as np
from flax import serialization

from parley.types import Message, PyTree

__all__ = ["WIRE_VERSION", "WireError", "encode", "decode"]

WIRE_VERSION = 1
_KEYS = {"v", "sender", "round", "n_samples", "kind", "payload"}


class WireError(ValueError):
    """A received payload is malformed or does not match the expected structure."""


def encode(message: Message) -> bytes:
    payload = jax.tree.map(np.asarray, serialization.to_state_dict(message.payload))
    return serialization.msgpack_serialize(
        {
            "v": WIRE_VERSION,
            "sender": int(message.sender),
            "round": int(message.round),
            "n_samples": float(message.n_samples),
            "kind": str(message.kind),
            "payload": payload,
        }
    )


def _check_tree(template: Any, received: Any, path: str) -> None:
    if isinstance(template, dict):
        if not isinstance(received, dict):
            raise WireError(f"{path}: expected a map, got {type(received).__name__}")
        if set(received) != set(template):
            raise WireError(f"{path}: keys {sorted(map(str, received))} != expected {sorted(template)}")
        for k in template:
            _check_tree(template[k], received[k], f"{path}/{k}")
        return
    t = np.asarray(template)
    if not isinstance(received, (np.ndarray, np.generic)):
        raise WireError(f"{path}: expected an array, got {type(received).__name__}")
    r = np.asarray(received)
    if r.shape != t.shape or r.dtype != t.dtype:
        raise WireError(f"{path}: got {r.dtype}{list(r.shape)}, expected {t.dtype}{list(t.shape)}")


def decode(data: bytes, template: PyTree, n_nodes: int | None = None) -> Message:
    try:
        raw = serialization.msgpack_restore(data)
    except Exception as e:  # malformed msgpack, bad ext payloads, object dtypes, ...
        raise WireError(f"undecodable payload: {type(e).__name__}: {e}") from None
    if not isinstance(raw, dict) or set(raw) != _KEYS:
        raise WireError(f"expected a message map with keys {sorted(_KEYS)}")
    if raw["v"] != WIRE_VERSION:
        raise WireError(f"wire version {raw['v']!r} != {WIRE_VERSION}")
    sender, rnd, n_samples, kind = raw["sender"], raw["round"], raw["n_samples"], raw["kind"]
    if not isinstance(sender, int) or isinstance(sender, bool) or sender < 0:
        raise WireError(f"bad sender {sender!r}")
    if n_nodes is not None and sender >= n_nodes:
        raise WireError(f"sender {sender} out of range [0, {n_nodes})")
    if not isinstance(rnd, int) or isinstance(rnd, bool) or rnd < 0:
        raise WireError(f"bad round {rnd!r}")
    if not isinstance(n_samples, (int, float)) or not np.isfinite(n_samples) or n_samples < 0:
        raise WireError(f"bad n_samples {n_samples!r}")
    if kind not in ("params", "delta"):
        raise WireError(f"bad kind {kind!r}")
    template_sd = serialization.to_state_dict(template)
    _check_tree(template_sd, raw["payload"], "payload")
    payload = serialization.from_state_dict(template, raw["payload"])
    return Message(payload=payload, sender=sender, round=rnd, n_samples=float(n_samples), kind=kind)
