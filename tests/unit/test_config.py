"""Unit: typed config (unknown keys rejected) and the exact node CLI override syntax via Hydra."""
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from parley.config import RunConfig

CONFIGS = str(Path(__file__).resolve().parents[2] / "configs")


def _compose(overrides):
    with initialize_config_dir(config_dir=CONFIGS, version_base="1.3"):
        return RunConfig.from_mapping(OmegaConf.to_container(compose("config", overrides=overrides), resolve=True))


def test_defaults_compose_and_match_dataclass_defaults():
    cfg = _compose([])
    assert cfg.topology.name == "star" and cfg.algorithm.outer_optimizer.learning_rate == 1.0
    assert cfg.data["name"] == "fesimple" and cfg.model["name"] == "mlp"
    # the YAML and the dataclass defaults must not drift apart
    d = RunConfig()
    for section in ("trainer", "topology", "algorithm", "privacy", "attack", "delivery", "node"):
        assert getattr(cfg, section) == getattr(d, section), f"configs/config.yaml and parley/config.py disagree on {section}"


def test_node_cli_contract_parses():
    """The exact interface the GCP/docker launchers use."""
    cfg = _compose([
        "node.id=2", "node.addresses=[10.10.0.10:8000,node-1:8000,127.0.0.1:5002]", "topology.name=ring",
        "n_rounds=3", "results_dir=/tmp/x", "data=femnist", "model=cnn",
    ])
    assert cfg.node.id == 2
    assert cfg.node.addresses == ("10.10.0.10:8000", "node-1:8000", "127.0.0.1:5002")
    assert cfg.topology.name == "ring" and cfg.n_rounds == 3 and cfg.results_dir == "/tmp/x"
    assert cfg.data["name"] == "femnist" and cfg.model["name"] == "cnn"


@pytest.mark.parametrize("group", ["synthetic", "simple", "femnist"])
def test_data_groups_exist(group):
    assert _compose([f"data={group}"]).data["name"] in ("fesimple", "simple", "femnist")


def test_unknown_keys_are_rejected():
    with pytest.raises(ValueError, match="unknown keys"):
        RunConfig.from_mapping({"n_round": 3})
    with pytest.raises(ValueError, match="unknown keys"):
        RunConfig.from_mapping({"privacy": {"clip": 1.0}})


def test_lists_become_tuples_and_roundtrip():
    cfg = RunConfig.from_mapping({"attack": {"byzantine": [1, 3]}, "node": {"addresses": ["a:1", "b:2"]}})
    assert cfg.attack.byzantine == (1, 3) and cfg.node.addresses == ("a:1", "b:2")
    assert RunConfig.from_mapping(cfg.to_dict()) == cfg
