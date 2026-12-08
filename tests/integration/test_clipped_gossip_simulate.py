"""Integration: ClippedGossip through the simulator (runtime + trainer + attack hook + MemoryNetwork).

Claims:
* config ``gossip_rule=clipped, tau=inf`` gives exactly the params of ``gossip_rule=mix`` (with
  local SGD steps, delays and drops);
* a Byzantine node sending its params x 1e6 (``scaling``): honest nodes under ClippedGossip
  (fixed and adaptive tau) stay finite and within a few units of their no-attack params, and
  do not depend on the attack magnitude (1e4 vs 1e6); plain gossip is dragged to ~1e6 x or overflows to nan (control);
* no attack, sensible tau: the pooled held-out MSE of ClippedGossip is within 15% of plain gossip,
  and both beat a no-communication control.
"""
import jax
import numpy as np
import pytest

from parley.data import make_dataset
from parley.simulate import run

TOPO = {"name": "random_regular", "n_nodes": 8, "degree": 4, "seed": 0}


def _flat(t):
    return np.concatenate([np.ravel(np.asarray(x, np.float64)) for x in jax.tree.leaves(t)])


def _cfg(make_cfg, rule="mix", kwargs=None, **over):
    algorithm = {"name": "gossip", "gossip_rule": rule, "aggregator_kwargs": kwargs or {}}
    return make_cfg(topology=TOPO, algorithm=algorithm, **over)


def test_tau_inf_config_equals_plain_gossip_with_delays_and_drops(make_cfg):
    over = dict(n_rounds=4, delivery={"max_delay": 1, "drop_prob": 0.2}, trainer={"name": "sgd", "learning_rate": 0.05})
    a = run(_cfg(make_cfg, "clipped", {"tau": "inf"}, **over))
    b = run(_cfg(make_cfg, **over))
    for i, (sa, sb) in enumerate(zip(a.states, b.states)):
        assert np.array_equal(_flat(sa.params), _flat(sb.params)), f"node {i}: clipped(tau=inf) != mix"


BYZ = [3]


@pytest.mark.parametrize("kwargs", [{"tau": 1.0}, {"tau_rule": "adaptive", "delta": 0.25}])
def test_byzantine_large_params_bounded_while_plain_gossip_diverges(make_cfg, kwargs):
    over = dict(n_rounds=5, trainer={"name": "sgd", "learning_rate": 0.05})
    honest = [i for i in range(TOPO["n_nodes"]) if i not in BYZ]

    def final(rule, kw, factor):
        attack = {"name": "scaling", "byzantine": BYZ, "kwargs": {"factor": factor}} if factor else {}
        res = run(_cfg(make_cfg, rule, kw, attack=attack, **over))
        return np.stack([_flat(res.states[i].params) for i in honest])

    clean = final("clipped", kwargs, None)
    big, huge = final("clipped", kwargs, 1e4), final("clipped", kwargs, 1e6)
    assert np.isfinite(huge).all()
    gap = np.linalg.norm(huge - clean, axis=1).max()
    assert gap < 5.0, f"ClippedGossip {kwargs}: honest params moved {gap:.3g} from the no-attack run"
    assert np.linalg.norm(huge - big, axis=1).max() < 0.05 * max(gap, 1e-3) + 1e-3, \
        "honest params depend on the attack magnitude"
    plain = final("mix", {}, 1e6)
    moved = np.linalg.norm(plain - clean, axis=1)
    assert not np.isfinite(moved).all() or moved.max() > 1e4, \
        "control: plain gossip should be dragged to ~1e6 x (or overflow under local training)"


@pytest.mark.slow
def test_no_attack_clipped_close_to_plain_gossip(make_cfg):
    over = dict(n_rounds=30, local_steps=5, trainer={"name": "sgd", "learning_rate": 0.05})
    ds = make_dataset(dict(make_cfg().data), TOPO["n_nodes"])
    x, y = ds.central_test()

    def pooled_mse(cfg):
        res = run(cfg, ds)
        return float(np.mean([res.runtimes[i].spec.trainer.evaluate(s.params, x, y)["loss"]
                              for i, s in enumerate(res.states)]))

    plain = pooled_mse(_cfg(make_cfg, **over))
    clipped = pooled_mse(_cfg(make_cfg, "clipped", {"tau_rule": "adaptive", "delta": 0.0}, **over))
    alone = pooled_mse(_cfg(make_cfg, delivery={"drop_prob": 1.0}, **over))
    assert clipped <= 1.15 * plain, f"no attack: ClippedGossip pooled MSE {clipped:.4g} vs gossip {plain:.4g}"
    assert plain < alone and clipped < alone, f"control: training alone {alone:.4g} should be worse"
