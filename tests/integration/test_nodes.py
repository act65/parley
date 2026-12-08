"""Integration (network, slow): real ``python -m parley.node`` processes on localhost.

Key claim: for sync star FedAvg with the same seed and config, the in-process simulator and
separate HTTP node processes produce the same final parameters on every node (the HTTP path runs
the same algorithm code; only the transport differs). The nodes are started out of order and
seconds apart (the server last), so the run also checks that peers tolerate late starters.
Second claim: a peer that never starts does not hang the others; they log, carry on, exit 0.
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
    "topology.name=star", "n_rounds=3", "local_steps=3", "batch_size=8", "model.depth=2", "model.width=8",
    "data.dims=3", "data.min_size=40", "data.max_size=160", "node.linger=0.2", "node.flush_timeout=30",
]


def _cfg(overrides):
    with initialize_config_dir(config_dir=CONFIGS, version_base="1.3"):
        return RunConfig.from_mapping(OmegaConf.to_container(compose("config", overrides=overrides), resolve=True))


def _leaves(tree):
    return [np.asarray(x) for x in jax.tree.leaves(serialization.to_state_dict(tree))]


def _logs(d, n):
    return "\n".join(f"--- node {i} ---\n" + (d / f"node-{i}.log").read_text()[-3000:]
                     for i in range(n) if (d / f"node-{i}.log").exists())


def test_http_nodes_match_simulator_with_staggered_starts(tmp_path):
    overrides = COMMON + ["node.round_timeout=180", "node.send_deadline=180"]
    codes = launch_local(4, overrides, tmp_path, start_delays={1: 0.0, 3: 1.0, 2: 3.0, 0: 6.0}, timeout=400)
    assert codes == [0, 0, 0, 0], f"exit codes {codes}\n{_logs(tmp_path, 4)}"

    sim = run(_cfg(COMMON))
    for i in range(4):
        got = serialization.msgpack_restore((tmp_path / f"node-{i}.params.msgpack").read_bytes())
        a, b = _leaves(got), _leaves(sim.states[i].params)
        assert len(a) == len(b)
        for x, y in zip(a, b):
            np.testing.assert_allclose(x, y, rtol=1e-5, atol=1e-6,
                                       err_msg=f"node {i}: HTTP run and simulator disagree")

    server = json.loads((tmp_path / "node-0.json").read_text())
    assert server["role"] == "server" and len(server["rounds"]) == 3
    assert all(r["n_received"] == 3 and r["missing"] == [] for r in server["rounds"])
    assert server["provenance"]["commit"] is None or len(server["provenance"]["commit"]) == 40
    assert {"utc", "python", "jax", "host"} <= set(server["provenance"])
    assert server["rounds"][-1]["central_mse"] == pytest.approx(sim.history[-1][0]["central_mse"], rel=1e-4)
    client = json.loads((tmp_path / "node-2.json").read_text())
    assert client["role"] == "client" and client["n_samples"] > 0
    assert client["rounds"][-1]["local_mse"] == pytest.approx(sim.history[-1][2]["local_mse"], rel=1e-4)
    assert client["config"]["node"]["id"] == 2


def test_dead_peer_does_not_hang_the_run(tmp_path):
    overrides = COMMON + ["n_rounds=2", "node.round_timeout=8", "node.send_deadline=4", "node.flush_timeout=6"]
    codes = launch_local(4, overrides, tmp_path, skip=[3], timeout=300)
    assert codes[:3] == [0, 0, 0], f"exit codes {codes}\n{_logs(tmp_path, 3)}"
    server = json.loads((tmp_path / "node-0.json").read_text())
    assert [r["missing"] for r in server["rounds"]] == [[3], [3]]
    assert [r["n_received"] for r in server["rounds"]] == [2, 2]
    assert server["transport"]["failed"] >= 1, "sends to the dead peer should be abandoned, and counted"
    # the second round must not wait the full timeout again for a peer already marked dead
    t = [r["elapsed_s"] for r in server["rounds"]]
    assert t[1] - t[0] < 8, f"round 1 took {t[1] - t[0]:.1f} s: waited again for the dead peer"
