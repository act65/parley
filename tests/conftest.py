"""Shared fixtures. ``make_cfg(**overrides)`` builds a small, fast RunConfig: star of 4 nodes on a
heterogeneous synthetic dataset (unequal silo sizes, so weighted != unweighted averaging)."""
from __future__ import annotations

import copy

import jax
import pytest

from parley.config import RunConfig

SMALL = {
    "seed": 0,
    "n_rounds": 2,
    "local_steps": 3,
    "batch_size": 8,
    "eval_every": 1,
    "data": {
        "name": "fesimple", "n_components": 3, "dims": 3, "alpha": 0.1, "min_size": 40,
        "max_size": 160, "target": "sine", "label_shift": 0.1, "seed": 0,
    },
    "model": {"name": "mlp", "depth": 2, "width": 8},
    "trainer": {"name": "sgd", "learning_rate": 0.01},
    "topology": {"name": "star", "n_nodes": 4},
}


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict) and k not in ("data", "model"):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def build_cfg(**overrides) -> RunConfig:
    return RunConfig.from_mapping(_merge(SMALL, overrides))


@pytest.fixture
def make_cfg():
    return build_cfg


@pytest.fixture
def key():
    return jax.random.PRNGKey(0)
