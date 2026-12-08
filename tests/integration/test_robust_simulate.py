"""Integration: robust aggregation and attacks in the simulator (R4) - the omniscient two-phase
hook, the n_samples lie on the wire, centred-clipping state across rounds, and the end-to-end
claim that robust rules keep FedAvg close to the no-attack run where plain FedAvg is wrecked."""
import jax
import numpy as np
import pytest

from parley.aggregators import CENTER_KEY
from parley.attacks import alie_z
from parley.data import make_dataset
from parley.runtime import NodeRuntime, build_spec
from parley.simulate import build_runtimes, run, simulate
from parley.transport.memory import MemoryNetwork


def _flat(t):
    return np.concatenate([np.ravel(np.asarray(x, np.float64)) for x in jax.tree.leaves(t)])


def _messages(cfg):
    """Run the simulator and record every message by (sender, round)."""
    spec = build_spec(cfg)
    net = MemoryNetwork(spec.topology.n_nodes)
    sent, post = {}, net.post

    def spy(s, r, m):
        sent[(s, m.round)] = m
        post(s, r, m)

    net.post = spy
    return simulate(build_runtimes(spec), cfg.n_rounds, net), sent


STAR5 = {"topology": {"name": "star", "n_nodes": 5}}  # server + 4 clients


def test_omniscient_alie_sees_exactly_the_honest_payloads_of_the_round(make_cfg):
    """Byzantine node 2 sends mu - z sigma of what nodes 1, 3, 4 sent in the SAME round, and the
    two-phase send order leaves the honest messages unchanged (vs the no-attack run, round 0)."""
    base_res, base = _messages(make_cfg(n_rounds=2, **STAR5))
    res, sent = _messages(make_cfg(n_rounds=2, attack={"name": "alie", "byzantine": [2], "kwargs": {"z": 1.5}}, **STAR5))
    for i in (1, 3, 4):
        np.testing.assert_array_equal(_flat(sent[(i, 0)].payload), _flat(base[(i, 0)].payload))
    for r in (0, 1):
        h = np.stack([_flat(sent[(i, r)].payload) for i in (1, 3, 4)])
        np.testing.assert_allclose(_flat(sent[(2, r)].payload), h.mean(0) - 1.5 * h.std(0), rtol=1e-5, atol=1e-7,
                                   err_msg=f"round {r}: ALIE did not use the honest payloads of that round")
    assert res.history[0][0]["senders"] == [1, 2, 3, 4]


def test_alie_default_z_uses_run_counts(make_cfg):
    _, sent = _messages(make_cfg(n_rounds=1, attack={"name": "alie", "byzantine": [1, 2]}, **STAR5))
    h = np.stack([_flat(sent[(i, 0)].payload) for i in (3, 4)])
    np.testing.assert_allclose(_flat(sent[(1, 0)].payload), h.mean(0) - alie_z(4, 2) * h.std(0), rtol=1e-5, atol=1e-7)


def test_omniscient_attack_refused_on_the_http_path(make_cfg):
    """node.py calls ``rt.outgoing(r)`` with no honest payloads: an omniscient attack must refuse
    rather than silently run without its information."""
    cfg = make_cfg(attack={"name": "ipm", "byzantine": [1]})
    rt = NodeRuntime(build_spec(cfg), 1, make_dataset(dict(cfg.data), 3))
    rt.local_phase(0)
    with pytest.raises(ValueError, match="simulator"):
        rt.outgoing(0)


def test_n_samples_lie_reaches_the_server_and_hijacks_weighted_fedavg(make_cfg):
    lie = {"name": "sign_flip", "byzantine": [2], "kwargs": {"scale": 1.0, "report_n_samples": 1e9}}
    res, sent = _messages(make_cfg(n_rounds=1, attack=lie))
    _, honest_sent = _messages(make_cfg(n_rounds=1))
    assert sent[(2, 0)].n_samples == 1e9
    for i in (1, 3):
        assert sent[(i, 0)].n_samples == honest_sent[(i, 0)].n_samples > 0, "honest counts must be untouched"
    init = _flat(build_spec(make_cfg()).init_params)
    np.testing.assert_allclose(_flat(res.states[0].params), init + _flat(sent[(2, 0)].payload), rtol=1e-4, atol=1e-6,
                               err_msg="server should have moved by the Byzantine update alone")
    # policy: the median ignores the lie (same server params as with a truthful Byzantine count)
    med = {"aggregator": "median"}
    a = run(make_cfg(n_rounds=1, algorithm=med, attack=lie)).states[0].params
    b = run(make_cfg(n_rounds=1, algorithm=med, attack=dict(lie, kwargs={"scale": 1.0}))).states[0].params
    np.testing.assert_array_equal(_flat(a), _flat(b))


def test_centered_clipping_state_is_the_previous_aggregate(make_cfg):
    """With outer SGD lr 1, the server moves by exactly the aggregate, so after round r the stored
    centre must equal params_r - params_{r-1}. Run 2 rounds; the round-1 aggregate must depend
    on the round-0 centre (control: a stateless call from centre 0 differs)."""
    cc = {"aggregator": "centered_clipping", "aggregator_kwargs": {"tau": 0.05, "n_iter": 1}}
    one = run(make_cfg(n_rounds=1, algorithm=cc))
    two = run(make_cfg(n_rounds=2, algorithm=cc))
    init = _flat(build_spec(make_cfg()).init_params)
    p0, p1 = _flat(one.states[0].params), _flat(two.states[0].params)
    np.testing.assert_allclose(_flat(one.states[0].extras[CENTER_KEY]), p0 - init, rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(_flat(two.states[0].extras[CENTER_KEY]), p1 - p0, rtol=1e-4, atol=1e-6)
    assert np.linalg.norm(p0 - init) <= 0.05 + 1e-6, "first round: |aggregate| <= tau from centre 0"
    assert np.linalg.norm((p1 - p0) - (p0 - init)) <= 0.05 + 1e-6, "second round: within tau of the previous aggregate"
    assert all(s.extras is None for s in two.states[1:]), "clients do not aggregate; no state"


# ---- end to end: robust rules vs plain FedAvg under attack -----------------------------------

E2E_DATA = {"name": "fesimple", "n_components": 3, "dims": 4, "alpha": 10.0, "target": "sine",
            "label_shift": 0.0, "min_size": 100, "max_size": 300, "seed": 0}


def _final_mse(make_cfg, seed, aggregator, kwargs, attack):
    cfg = make_cfg(seed=seed, n_rounds=15, local_steps=10, batch_size=16, eval_every=15, data=dict(E2E_DATA, seed=seed),
                   model={"name": "mlp", "depth": 2, "width": 32}, trainer={"name": "sgd", "learning_rate": 0.02},
                   topology={"name": "star", "n_nodes": 8},
                   algorithm={"aggregator": aggregator, "aggregator_kwargs": kwargs}, attack=attack)
    res = run(cfg)
    rt = res.runtimes[0]
    untrained = rt.spec.trainer.evaluate(rt.spec.init_params, *rt.central)["mse"]
    return res.history[-1][0]["central_mse"], untrained


@pytest.mark.slow
@pytest.mark.parametrize("seed", [0, 1])
def test_robust_rules_stay_near_no_attack_while_fedavg_degrades(make_cfg, seed):
    """Star, 7 clients, f = 2 Byzantine (nodes 1 and 5) on a near-iid synthetic task (alpha = 10;
    with strongly non-iid silos the median is biased even without attack). No-attack FedAvg is the
    reference. Under sign flip (x4) and scaling (x50), plain weighted FedAvg must diverge or be
    > 3x worse (the control), while the median and the trimmed mean (b = 2) stay within 1.5x.

    Measured on devbox 2026-12-08, seeds 0-3, robust / reference central MSE: sign flip 1.21-1.32,
    scaling 0.89-0.99; FedAvg non-finite in all 8 runs. (Gaussian std 1: FedAvg 2.5-3.4x, robust
    0.98-1.11x.)"""
    ref, untrained = _final_mse(make_cfg, seed, "weighted_mean", {}, {"name": "none"})
    assert ref < 0.5 * untrained, f"no-attack FedAvg {ref:.3f} vs untrained {untrained:.3f}: nothing learned"
    for attack in ({"name": "sign_flip", "kwargs": {"scale": 4.0}}, {"name": "scaling", "kwargs": {"factor": 50.0}}):
        atk = dict(attack, byzantine=[1, 5])
        fedavg = _final_mse(make_cfg, seed, "weighted_mean", {}, atk)[0]
        med = _final_mse(make_cfg, seed, "median", {}, atk)[0]
        trim = _final_mse(make_cfg, seed, "trimmed_mean", {"trim": 2}, atk)[0]
        msg = f"{attack['name']}: central MSE no attack {ref:.4f}, FedAvg {fedavg:.4g}, median {med:.4f}, trimmed {trim:.4f}"
        assert not np.isfinite(fedavg) or fedavg > 3 * ref, "control: FedAvg should be wrecked; " + msg
        assert med < 1.5 * ref and trim < 1.5 * ref, msg
