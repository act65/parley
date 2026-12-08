"""Integration (network, slow): gossip as real ``python -m parley.node`` processes on localhost.

Claim: sync D-PSGD on a ring of 4 HTTP nodes (``topology.name=ring algorithm.name=gossip``, the
documented CLI) gives the same final parameters on every node as the in-process simulator with the
same seed, and every node receives exactly its two ring neighbours' messages each round. Nodes are
started out of order and seconds apart.
"""
import json
from pathlib import Path

import jax
import numpy as np
import pytest
from flax import serialization
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from parley.config import RunConfig
from parley.launch import launch_local
from parley.simulate import run

pytestmark = [pytest.mark.network, pytest.mark.slow]

CONFIGS = str(Path(__file__).resolve().parents[2] / "configs")
COMMON = [
    "topology.name=ring", "algorithm.name=gossip", "n_rounds=3", "local_steps=3", "batch_size=8",
    "model.depth=2", "model.width=8", "data.dims=3", "data.min_size=40", "data.max_size=160",
    "trainer.learning_rate=0.05", "node.linger=0.5", "node.flush_timeout=30",
]


def _cfg(overrides):
    with initialize_config_dir(config_dir=CONFIGS, version_base="1.3"):
        return RunConfig.from_mapping(OmegaConf.to_container(compose("config", overrides=overrides), resolve=True))


def _leaves(tree):
    return [np.asarray(x) for x in jax.tree.leaves(serialization.to_state_dict(tree))]


def test_http_gossip_ring_matches_simulator(tmp_path):
    overrides = COMMON + ["node.round_timeout=180", "node.send_deadline=180"]
    codes = launch_local(4, overrides, tmp_path, start_delays={2: 0.0, 0: 1.0, 3: 2.0, 1: 4.0}, timeout=400)
    logs = "\n".join((tmp_path / f"node-{i}.log").read_text()[-3000:] for i in range(4)
                     if (tmp_path / f"node-{i}.log").exists())
    assert codes == [0, 0, 0, 0], f"exit codes {codes}\n{logs}"

    sim = run(_cfg(COMMON + ["topology.n_nodes=4"]))
    finals = []
    for i in range(4):
        got = serialization.msgpack_restore((tmp_path / f"node-{i}.params.msgpack").read_bytes())
        a, b = _leaves(got), _leaves(sim.states[i].params)
        assert len(a) == len(b)
        for x, y in zip(a, b):
            np.testing.assert_allclose(x, y, rtol=1e-5, atol=1e-6, err_msg=f"node {i}: HTTP gossip != simulator")
        finals.append(np.concatenate([x.ravel() for x in a]))
        res = json.loads((tmp_path / f"node-{i}.json").read_text())
        assert res["role"] == "peer" and res["n_samples"] > 0
        assert [r["senders"] for r in res["rounds"]] == [sorted([(i - 1) % 4, (i + 1) % 4])] * 3
        assert all(r["missing"] == [] for r in res["rounds"])
    assert not np.allclose(finals[0], finals[2], atol=1e-4), "nodes 0 and 2 should still disagree (ring)"
