"""Integration (expensive): FedAvg on real FEMNIST in the simulator, CNN, 3 clients built from a
deterministic subsample of writers. Claim: the global model learns (pooled held-out accuracy well
above the untrained control and chance 1/62). Skips if the FEMNIST cache is missing
(get it with scripts/get_femnist.py; set FEMNIST_DIR).

Measured on devbox 2026-12-08: pooled accuracy 0.342 after 15 rounds (47 s). Thresholds are a
sanity floor (chance is 0.016), not a benchmark."""
import pytest

from parley.runtime import build_spec
from parley.simulate import run

pytestmark = pytest.mark.expensive


def test_fedavg_learns_femnist(make_cfg):
    from parley.data.femnist import cache_present

    if not cache_present():
        pytest.skip("FEMNIST cache missing (scripts/get_femnist.py, FEMNIST_DIR)")
    data = {"name": "femnist", "max_writers": 60, "seed": 0}
    cfg = make_cfg(n_rounds=15, local_steps=20, batch_size=32, eval_every=15, data=data,
                   model={"name": "cnn", "depth": 2, "width": 16}, trainer={"name": "sgd", "learning_rate": 0.05})
    res = run(cfg)
    acc = res.history[-1][0]["central_accuracy"]
    spec = build_spec(cfg)
    init = res.runtimes[0]
    control = spec.trainer.evaluate(spec.init_params, *init.central)["accuracy"]
    assert acc > 0.2, f"FedAvg pooled accuracy {acc:.3f}"
    assert acc > control + 0.15, f"FedAvg {acc:.3f} vs untrained {control:.3f}"
