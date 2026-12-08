"""Unit: run assembly (runtime.py). The star server must build without the dataset on disk
(deploy/gcp relies on it); misconfigurations fail loudly."""
import jax
import pytest

from parley.data import make_dataset
from parley.runtime import NodeRuntime, build_spec, init_key


def test_femnist_server_builds_without_data(make_cfg, monkeypatch, tmp_path):
    monkeypatch.setenv("FEMNIST_DIR", str(tmp_path / "missing"))
    cfg = make_cfg(data={"name": "femnist"}, model={"name": "cnn", "depth": 1, "width": 4})
    spec = build_spec(cfg)
    assert spec.model.input_shape == (28, 28, 1)
    rt = NodeRuntime(spec, 0, None)
    assert rt.evaluate() == {} and not rt.has_data
    m = rt.outgoing(0)
    assert m.kind == "params" and m.n_samples == 0
    with pytest.raises(Exception):  # control: a client really does need the data
        make_dataset(dict(cfg.data), 3)


def test_client_without_dataset_or_wrong_silo_count_raises(make_cfg):
    spec = build_spec(make_cfg())
    with pytest.raises(ValueError, match="holds data"):
        NodeRuntime(spec, 1, None)
    with pytest.raises(ValueError, match="silos"):
        NodeRuntime(spec, 1, make_dataset(dict(spec.cfg.data), 5))


def test_fedavg_requires_star(make_cfg):
    with pytest.raises(ValueError, match="star"):
        build_spec(make_cfg(topology={"name": "ring"}))


def test_all_nodes_share_initial_params(make_cfg):
    spec = build_spec(make_cfg())
    ds = make_dataset(dict(spec.cfg.data), 3)
    states = [NodeRuntime(spec, i, ds).state for i in range(4)]
    ref = jax.tree.leaves(spec.model.init(init_key(spec.cfg.seed)))
    for s in states:
        for a, b in zip(jax.tree.leaves(s.params), ref):
            assert (a == b).all()
