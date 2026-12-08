"""Integration: deployment wrappers around the node CLI.

* The container entrypoint (deploy/docker/entrypoint.sh) maps env vars to the CLI correctly:
  run 4 copies on localhost WITHOUT docker (network, slow).
* docker compose end to end (expensive; skipped if docker is not usable here).
* The committed compose.yaml is what gen_compose.py renders (no hand edits drift).
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from parley.launch import free_ports

REPO = Path(__file__).resolve().parents[2]
DOCKER = REPO / "deploy" / "docker"


def test_committed_compose_matches_generator():
    sys.path.insert(0, str(DOCKER))
    try:
        import gen_compose
    finally:
        sys.path.pop(0)
    assert (DOCKER / "compose.yaml").read_text() == gen_compose.render(4), "regenerate compose.yaml"


@pytest.mark.network
@pytest.mark.slow
def test_entrypoint_runs_a_star_without_docker(tmp_path):
    ports = free_ports(4)
    addresses = ",".join(f"127.0.0.1:{p}" for p in ports)
    procs = []
    for i in range(4):
        env = dict(os.environ, NODE_ID=str(i), NODE_ADDRESSES=addresses, N_ROUNDS="2", PYTHON=sys.executable,
                   RESULTS_DIR=str(tmp_path), JAX_PLATFORMS="cpu",
                   EXTRA_OVERRIDES="local_steps=2 model.width=8 node.linger=0.2 node.round_timeout=120")
        log = open(tmp_path / f"node-{i}.log", "w")
        procs.append((subprocess.Popen(["sh", str(DOCKER / "entrypoint.sh")], cwd=REPO, env=env,
                                       stdout=log, stderr=subprocess.STDOUT), log))
    codes = []
    for p, log in procs:
        try:
            codes.append(p.wait(timeout=300))
        finally:
            if p.poll() is None:
                p.kill()
            log.close()
    logs = "\n".join((tmp_path / f"node-{i}.log").read_text()[-2000:] for i in range(4))
    assert codes == [0, 0, 0, 0], logs
    for i in range(4):
        res = json.loads((tmp_path / f"node-{i}.json").read_text())
        assert len(res["rounds"]) == 2 and res["config"]["local_steps"] == 2 and res["config"]["model"]["width"] == 8
        assert res["config"]["node"]["addresses"] == addresses.split(",")


def _docker_usable() -> bool:
    if shutil.which("docker") is None:
        return False
    try:
        return subprocess.run(["docker", "info"], capture_output=True, timeout=30).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


@pytest.mark.expensive
@pytest.mark.network
@pytest.mark.skipif(not _docker_usable(), reason="docker not available")
def test_docker_compose_star_end_to_end(tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    env = dict(os.environ, RESULTS_HOST_DIR=str(results), DATA_HOST_DIR=str(tmp_path), N_ROUNDS="3",
               HOST_UID=str(os.getuid()), HOST_GID=str(os.getgid()))
    cmd = ["docker", "compose", "-f", str(DOCKER / "compose.yaml"), "-p", f"parleytest{os.getpid()}"]
    try:
        r = subprocess.run([*cmd, "up", "--build"], env=env, capture_output=True, text=True, timeout=1800)
        assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:]
    finally:
        subprocess.run([*cmd, "down"], env=env, capture_output=True, timeout=300)
    for i in range(4):
        res = json.loads((results / f"node-{i}.json").read_text())
        assert len(res["rounds"]) == 3
    assert all(r["n_received"] == 3 for r in json.loads((results / "node-0.json").read_text())["rounds"])
