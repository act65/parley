"""Launch N ``parley.node`` processes on this machine (localhost ports). Used by
``scripts/launch_local.py`` and the integration tests.

    launch_local(n_nodes, overrides, results_dir, base_port=None, start_delays=None,
                 timeout=600, log_dir=None, skip=()) -> list[int]   (exit codes, None if not started)
"""
from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Mapping, Sequence

__all__ = ["free_ports", "node_command", "launch_local"]

REPO = Path(__file__).resolve().parents[1]


def free_ports(n: int) -> list[int]:
    """n currently free TCP ports on localhost (best effort; another process could grab one)."""
    socks, ports = [], []
    for _ in range(n):
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        socks.append(s)
        ports.append(s.getsockname()[1])
    for s in socks:
        s.close()
    return ports


def node_command(node_id: int, addresses: Sequence[str], overrides: Sequence[str] = ()) -> list[str]:
    return [
        sys.executable, "-m", "parley.node",
        f"node.id={node_id}",
        f"node.addresses=[{','.join(addresses)}]",
        *overrides,
    ]


def launch_local(
    n_nodes: int,
    overrides: Sequence[str],
    results_dir: str | os.PathLike,
    base_port: int | None = None,
    start_delays: Mapping[int, float] | None = None,
    timeout: float = 600.0,
    log_dir: str | os.PathLike | None = None,
    skip: Sequence[int] = (),
) -> list[int | None]:
    """Start nodes 0..n-1 (except ``skip``), node i after ``start_delays[i]`` seconds; wait for all.

    Returns each node's exit code (None for skipped nodes); kills the stragglers at ``timeout``.
    """
    ports = list(range(base_port, base_port + n_nodes)) if base_port else free_ports(n_nodes)
    addresses = [f"127.0.0.1:{p}" for p in ports]
    log_dir = Path(log_dir or results_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, JAX_PLATFORMS=os.environ.get("JAX_PLATFORMS", "cpu"))
    overrides = [*overrides, f"results_dir={results_dir}"]
    delays = dict(start_delays or {})
    order = sorted((i for i in range(n_nodes) if i not in skip), key=lambda i: delays.get(i, 0.0))
    procs: dict[int, subprocess.Popen] = {}
    logs = []
    t0 = time.monotonic()
    for i in order:
        wait = delays.get(i, 0.0) - (time.monotonic() - t0)
        if wait > 0:
            time.sleep(wait)
        f = open(log_dir / f"node-{i}.log", "w")
        logs.append(f)
        procs[i] = subprocess.Popen(
            node_command(i, addresses, overrides), cwd=REPO, env=env, stdout=f, stderr=subprocess.STDOUT
        )
    codes: list[int | None] = [None] * n_nodes
    try:
        for i, p in procs.items():
            remaining = max(0.0, timeout - (time.monotonic() - t0))
            try:
                codes[i] = p.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                p.kill()
                codes[i] = p.wait()
    finally:
        for p in procs.values():
            if p.poll() is None:
                p.kill()
        for f in logs:
            f.close()
    return codes
