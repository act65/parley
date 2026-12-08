"""Core data types: ``Message`` (what travels between nodes) and ``NodeState`` (what a node keeps).

Both are flax ``struct.dataclass`` es, so they are immutable pytrees. In ``Message`` only
``payload`` is a pytree leaf; the metadata are static fields.
"""
from __future__ import annotations

from typing import Any, Literal

from flax import struct

PyTree = Any
MessageKind = Literal["params", "delta"]

__all__ = ["Message", "NodeState", "PyTree", "MessageKind"]


@struct.dataclass
class Message:
    """One message from ``sender``.

    payload: a pytree with the structure of the model parameters.
    sender: node id of the sender.
    round: round in which the sender produced it (the receiver computes staleness from this).
    n_samples: number of training examples the sender holds (0 for data-less nodes);
        FedAvg uses it as the aggregation weight. Sent in clear: it reveals the silo size.
    kind: "params" (absolute parameters) or "delta" (params minus the sender's round-start
        params, i.e. minus a pseudo-gradient).
    """

    payload: PyTree
    sender: int = struct.field(pytree_node=False)
    round: int = struct.field(pytree_node=False)
    n_samples: float = struct.field(pytree_node=False, default=0.0)
    kind: str = struct.field(pytree_node=False, default="params")


@struct.dataclass
class NodeState:
    """Everything a node carries between rounds (apart from its data iterator).

    params: current model parameters.
    opt_state: state of the local (inner) optimiser used for local steps.
    outer_opt_state: state of the outer optimiser that aggregating nodes apply to the aggregated
        delta (R5). Initialised for every node; only nodes that aggregate update it.
    anchor: parameters at the start of the current round's local training; deltas are
        ``params - anchor``.
    extras: free slot for algorithm extensions (e.g. gossip bookkeeping). None by default.
    """

    params: PyTree
    opt_state: PyTree
    outer_opt_state: PyTree
    anchor: PyTree
    extras: PyTree = None
