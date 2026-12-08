"""Root pytest config: CPU-only JAX (set before any jax import) and the --run-expensive switch."""
import os

os.environ["JAX_PLATFORMS"] = "cpu"

import pytest  # noqa: E402


def pytest_addoption(parser):
    parser.addoption("--run-expensive", action="store_true", default=False,
                     help="run tests marked expensive (real training runs, docker)")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--run-expensive"):
        return
    skip = pytest.mark.skip(reason="expensive: pass --run-expensive")
    for item in items:
        if "expensive" in item.keywords:
            item.add_marker(skip)
