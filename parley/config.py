"""Run configuration as frozen dataclasses, built from the Hydra/omegaconf tree in ``configs/``.

``RunConfig.from_mapping(d)`` converts a nested mapping (e.g. ``OmegaConf.to_container(cfg)``)
and REJECTS unknown keys, so a typo in an override fails loudly instead of being ignored.
``data`` and ``model`` stay free-form mappings (their keys are the dataset/model kwargs).
Extension agents: add fields here with a default and a docstring line; the YAML may then set them.
"""
from __future__ import annotations

import collections.abc
import dataclasses
import typing
from typing import Any, Mapping

from parley.privacy import PrivacyConfig

__all__ = [
    "OptimizerConfig",
    "TopologyConfig",
    "AlgorithmConfig",
    "AttackConfig",
    "DeliveryConfig",
    "NodeConfig",
    "RunConfig",
    "from_mapping",
]


@dataclasses.dataclass(frozen=True)
class OptimizerConfig:
    name: str = "sgd"
    """sgd | adam"""
    learning_rate: float = 0.01
    momentum: float | None = None
    """sgd only; None = plain SGD."""


@dataclasses.dataclass(frozen=True)
class TopologyConfig:
    name: str = "star"
    """star | ring | complete | random_regular. In star, node 0 is the data-less server."""
    n_nodes: int = 4
    """Ignored by the HTTP node, which uses len(node.addresses)."""
    degree: int = 2
    """random_regular only."""
    seed: int = 0
    """random_regular only."""


@dataclasses.dataclass(frozen=True)
class AlgorithmConfig:
    name: str = "fedavg"
    """fedavg (needs star) | gossip (D-PSGD, any symmetric topology but star; see parley/gossip.py)."""
    client_message: str = "delta"
    """delta | params: what data-holding nodes send."""
    aggregator: str = "weighted_mean"
    aggregator_kwargs: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    weighted: bool = True
    """Weight updates by the senders' sample counts."""
    outer_optimizer: OptimizerConfig = OptimizerConfig(name="sgd", learning_rate=1.0)
    """sgd lr 1.0 without momentum = plain FedAvg."""


@dataclasses.dataclass(frozen=True)
class AttackConfig:
    name: str = "none"
    byzantine: tuple[int, ...] = ()
    """Node ids whose outgoing payload goes through the attack."""
    kwargs: Mapping[str, Any] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class DeliveryConfig:
    """Simulated asynchrony (simulator only; the HTTP node runs sync rounds)."""

    max_delay: int = 0
    """Each message is delayed by U{0..max_delay} rounds."""
    drop_prob: float = 0.0
    """Each message is dropped independently with this probability."""


@dataclasses.dataclass(frozen=True)
class NodeConfig:
    """The HTTP node (``python -m parley.node``)."""

    id: int = 0
    addresses: tuple[str, ...] = ()
    """``host:port`` of ALL nodes, in id order. The node binds to bind_host and its own port."""
    bind_host: str = "0.0.0.0"
    round_timeout: float = 900.0
    """Seconds to wait for the in-neighbours' messages of a round before going on without them."""
    send_deadline: float = 900.0
    """Seconds a send keeps retrying (exponential backoff) before it is abandoned and logged."""
    request_timeout: float = 10.0
    """Seconds per HTTP request."""
    max_backoff: float = 10.0
    flush_timeout: float = 120.0
    """Seconds to wait, after the last round, for outstanding sends."""
    linger: float = 2.0
    """Seconds to keep serving after the last round (lets slow peers finish sending)."""


@dataclasses.dataclass(frozen=True)
class RunConfig:
    seed: int = 0
    n_rounds: int = 10
    local_steps: int = 5
    """Optimiser steps per round on each data-holding node."""
    batch_size: int = 16
    eval_every: int = 1
    """Evaluate every k rounds (and always at the last round)."""
    results_dir: str = "results/"
    data: Mapping[str, Any] = dataclasses.field(default_factory=lambda: {"name": "fesimple"})
    model: Mapping[str, Any] = dataclasses.field(default_factory=lambda: {"name": "mlp"})
    trainer: OptimizerConfig = OptimizerConfig()
    topology: TopologyConfig = TopologyConfig()
    algorithm: AlgorithmConfig = AlgorithmConfig()
    privacy: PrivacyConfig = PrivacyConfig()
    attack: AttackConfig = AttackConfig()
    delivery: DeliveryConfig = DeliveryConfig()
    node: NodeConfig = NodeConfig()

    @classmethod
    def from_mapping(cls, d: Mapping[str, Any]) -> "RunConfig":
        return from_mapping(cls, d)

    def to_dict(self) -> dict[str, Any]:
        return _to_plain(self)


def _to_plain(x: Any) -> Any:
    if dataclasses.is_dataclass(x):
        return {f.name: _to_plain(getattr(x, f.name)) for f in dataclasses.fields(x)}
    if isinstance(x, Mapping):
        return {k: _to_plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_to_plain(v) for v in x]
    return x


def from_mapping(cls: type, d: Mapping[str, Any] | None) -> Any:
    """Build dataclass ``cls`` from mapping ``d`` (recursively); unknown keys raise ValueError."""
    if d is None:
        return cls()
    hints = typing.get_type_hints(cls)
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(d) - names
    if unknown:
        raise ValueError(f"{cls.__name__}: unknown keys {sorted(unknown)}; allowed: {sorted(names)}")
    kwargs = {}
    for k, v in d.items():
        hint = hints[k]
        if dataclasses.is_dataclass(hint):
            kwargs[k] = from_mapping(hint, v)
        elif typing.get_origin(hint) is tuple:
            kwargs[k] = tuple(v)
        elif typing.get_origin(hint) is collections.abc.Mapping:
            kwargs[k] = dict(v) if v is not None else {}
        else:
            kwargs[k] = v
    return cls(**kwargs)
