"""Unit: wire format. Bit-exact round trip; compact (~4 bytes/float32); and hostile payloads
(pickle, the legacy JSON+pickle format, object dtypes, wrong structure) are rejected without
executing anything."""
import base64
import json
import os
import pickle

import jax.numpy as jnp
import msgpack
import numpy as np
import pytest

from parley.transport.wire import WireError, decode, encode
from parley.types import Message

TEMPLATE = {"params": {"dense": {"kernel": jnp.zeros((3, 4), jnp.float32), "bias": jnp.zeros((4,), jnp.float32)}}}


def _msg(**kw):
    rng = np.random.default_rng(0)
    payload = {"params": {"dense": {"kernel": rng.normal(size=(3, 4)).astype(np.float32),
                                    "bias": rng.normal(size=(4,)).astype(np.float32)}}}
    return Message(payload=payload, **{"sender": 2, "round": 7, "n_samples": 123.0, "kind": "delta", **kw})


def test_roundtrip_is_bit_exact():
    m = _msg()
    d = decode(encode(m), TEMPLATE, n_nodes=4)
    assert (d.sender, d.round, d.n_samples, d.kind) == (2, 7, 123.0, "delta")
    for path in ("kernel", "bias"):
        a, b = m.payload["params"]["dense"][path], d.payload["params"]["dense"][path]
        assert a.dtype == b.dtype and np.array_equal(a, b), f"{path} changed on the wire"


def test_encoding_is_compact():
    big = {"w": jnp.asarray(np.random.default_rng(0).normal(size=(100_000,)), jnp.float32)}
    n = len(encode(Message(payload=big, sender=0, round=0)))
    assert n < 4 * 100_000 + 1000, f"{n} bytes for 100k float32 (JSON float lists would be ~2 MB)"


class _Evil:
    def __init__(self, path):
        self.path = path

    def __reduce__(self):
        return (open, (self.path, "w"))


def test_pickle_payload_rejected_and_not_executed(tmp_path):
    marker = tmp_path / "pwned"
    evil = pickle.dumps(_Evil(str(marker)))
    with pytest.raises(WireError):
        decode(evil, TEMPLATE)
    legacy = json.dumps({"message": {"tree_def": base64.b64encode(evil).decode(), "leaves": [[1.0]]}}).encode()
    with pytest.raises(WireError):
        decode(legacy, TEMPLATE)
    assert not os.path.exists(marker), "decoding executed attacker-controlled code"
    # control: unpickling the same bytes WOULD have executed it (so the fixture is live)
    pickle.loads(evil)
    assert os.path.exists(marker)


def _flax_ndarray_ext(dtype: bytes, shape, buf: bytes):
    # flax.serialization's ndarray extension: ExtType(1, msgpack([shape, dtype_name, buffer]))
    return msgpack.ExtType(1, msgpack.packb([list(shape), dtype, buf]))


def _raw_message(payload):
    return msgpack.packb({"v": 1, "sender": 1, "round": 0, "n_samples": 1.0, "kind": "params", "payload": payload})


def test_object_dtype_array_rejected():
    bad = {"params": {"dense": {"kernel": _flax_ndarray_ext(b"O", (3, 4), b"\x00" * 96),
                                "bias": _flax_ndarray_ext(b"<f4", (4,), b"\x00" * 16)}}}
    with pytest.raises(WireError):
        decode(_raw_message(bad), TEMPLATE)


@pytest.mark.parametrize("mutate", [
    lambda p: p["params"]["dense"].pop("bias"),
    lambda p: p["params"]["dense"].update(extra=np.zeros(1, np.float32)),
    lambda p: p["params"]["dense"].update(kernel=np.zeros((4, 3), np.float32)),
    lambda p: p["params"]["dense"].update(kernel=np.zeros((3, 4), np.float64)),
])
def test_structure_mismatch_rejected(mutate):
    m = _msg()
    mutate(m.payload)
    with pytest.raises(WireError):
        decode(encode(m), TEMPLATE)


@pytest.mark.parametrize("field,value", [("sender", 9), ("sender", -1), ("kind", "exec"), ("round", -3),
                                         ("n_samples", float("nan"))])
def test_bad_metadata_rejected(field, value):
    with pytest.raises(WireError):
        decode(encode(_msg(**{field: value})), TEMPLATE, n_nodes=4)


@pytest.mark.parametrize("data", [b"", b"\xc1", b"garbage", msgpack.packb([1, 2, 3])])
def test_garbage_rejected(data):
    with pytest.raises(WireError):
        decode(data, TEMPLATE)
