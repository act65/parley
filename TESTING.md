# Testing

## Commands

```bash
uv sync --extra dev
uv run pytest -q -m "not expensive"                       # everyday suite
uv run pytest -q -m "not expensive" -n 4 --dist loadfile  # same, parallel
uv run pytest -q -m "not slow and not network and not expensive"   # inner loop
uv run pytest -q --run-expensive                          # + FEMNIST training, docker compose
```

`JAX_PLATFORMS=cpu` is set by the root `conftest.py` before JAX is imported. Name the test
directory on the command line if you add other top-level directories.

## Measured wall-clock (devbox, e2-standard-8, 2026-12-08, shared and loaded: load average 14-25)

| command | tests | wall |
|---|---|---|
| `-m "not expensive"` | 166 passed, 7 deselected | 116-147 s |
| `-m "not expensive" -n 4 --dist loadfile` | 166 passed | 86 s |
| same, after R4 robust aggregation + attacks (load average ~20-30) | 272 passed | 144 s |
| `-m "not slow and not network and not expensive"` | 152 passed | 50 s |
| `test_femnist_fedavg.py --run-expensive` (FEMNIST cache in `$FEMNIST_DIR`) | 1 | 47 s |

The slowest tests are the real multi-process runs (`tests/integration/test_nodes.py`, 20-27 s each:
four Python processes importing JAX) and the container-entrypoint run (17 s). Expect them to be
faster on an idle machine. The docker compose test skips where docker is missing (it was never
run by the author: devbox has no docker).

## Markers

- `slow`: more than a few seconds.
- `network`: opens localhost sockets or spawns node processes (ports are picked free at run time).
- `expensive`: skipped unless `--run-expensive` (FEMNIST training; docker compose).

## Tiers

- `tests/unit/`: one module at a time (contracts, errors, closed-form checks on hand-made inputs).
- `tests/numerical/`: numbers against independent oracles (privacy accountant vs quadrature, closed
  form and the exact Gaussian privacy profile; FedAvg rounds vs hand-written SGD + weighted mean;
  mixing matrices vs power iteration).
- `tests/integration/`: the assembled pipeline (simulator, HTTP transport, real node processes,
  the docker entrypoint, learning sanity on synthetic data and on FEMNIST).
- `tests/test_femnist.py`: the FEMNIST loader (owned by the data module).

## Claims and where they are tested

| claim | test |
|---|---|
| sync star FedAvg == sum_i n_i p_i / sum_i n_i after K local SGD steps (delta and params messages) | `numerical/test_fedavg_rounds.py::test_sync_star_fedavg_matches_oracle` |
| outer SGD lr 1.0 reproduces FedAvg; other lr / momentum follow their closed forms; state persists | `unit/test_fedavg_merge.py`, `numerical/test_fedavg_rounds.py::test_outer_lr_other_than_one_is_not_fedavg` |
| HTTP processes == simulator (same seed), with peers started seconds apart | `integration/test_nodes.py::test_http_nodes_match_simulator_with_staggered_starts` |
| a dead peer does not hang the run; it is not waited for twice | `integration/test_nodes.py::test_dead_peer_does_not_hang_the_run` |
| clip global L2 norm, then add N(0, (sigma C)^2); one draw per message, fresh per round and node | `numerical/test_privacy.py`, `integration/test_simulate.py::test_privacy_*`, `numerical/test_fedavg_rounds.py::test_one_message_object_per_sender_and_round` |
| RDP accountant: formula vs quadrature, grid vs closed form, valid vs exact privacy profile | `numerical/test_privacy.py` |
| no pickle on the wire; hostile payloads rejected, nothing executed | `unit/test_wire.py`, `integration/test_http_transport.py::test_hostile_and_disallowed_payloads_rejected` |
| attack hook only on Byzantine nodes; server sees the attacked update | `integration/test_simulate.py::test_attack_applied_only_to_byzantine_and_server_sees_it` |
| async: drops / delays deterministic in the key, at the stated rates; merge takes 0..k stale messages | `unit/test_memory_transport.py`, `integration/test_simulate.py::test_all_dropped_*`, `::test_delays_*` |
| FedAvg beats every silo trained alone on the pooled held-out set; untrained control far worse | `integration/test_simulate.py::test_fedavg_beats_every_silo_alone_on_pooled_heldout` |
| synthetic data fixed across calls (legacy re-sampled each epoch), held-out disjoint | `unit/test_data_synthetic.py` |
| jitted local update == manual SGD; no retrace with new data | `unit/test_models_trainer.py` |
| MH mixing weights doubly stochastic, gossip converges to the mean (control: naive weights do not) | `numerical/test_mixing.py` |
| robust aggregators: permutation invariant, identical inputs -> that input, jit == eager, global (not per-leaf) L2 on pytrees, weights ignored | `unit/test_robust_contracts.py` |
| within its breakdown point (median k<n/2, trimmed mean k<=b, Krum k<=f, geometric median k<n/2) the output stays inside a stated M-independent bound as outliers grow to 1e6 (coordinate range / an honest input / Minsker's C_alpha); control: the mean moves ~kM/n | `numerical/test_robust_aggregators.py::test_bounded_within_breakdown_point_while_mean_diverges` |
| one clustered outlier past the breakdown point (median 6/11, trimmed b+1, Krum n-f-1, geometric median 6/11) and the rule follows the outliers | `numerical/test_robust_aggregators.py::test_breaks_just_beyond_breakdown_point` |
| centred clipping: norm(out - centre) <= n_iter tau; fixed point bounded and M-independent for k<n/2 (bound derived in the test); drifts at (2k-n) tau/n per step for k>n/2 | `numerical/test_robust_aggregators.py::test_centered_clipping_*` |
| trimmed mean, median, Krum scores / Multi-Krum vs brute-force references; Weiszfeld vs grid-search geometric median in 2-D (incl. optimum at a data point) | `numerical/test_robust_aggregators.py` |
| Krum returns an honest input (Multi-Krum m=n-f: exactly the honest mean) when honest updates cluster, for far, colluding-near and IPM-like Byzantines | `numerical/test_robust_aggregators.py::test_krum_picks_an_honest_update_when_honest_are_clustered` |
| a lying n_samples (1e9) hijacks weighted_mean, in the aggregator and in the simulator; the median ignores it | `numerical/...::test_lying_n_samples_hijacks_weighted_mean`, `integration/test_robust_simulate.py::test_n_samples_lie_*` |
| attacks: sign flip / scaling exact; Gaussian std, independence of payload, fresh per key and per leaf; ALIE = mu - z sigma (inside the z-sigma band), default z = Baruch z_max; IPM = -eps mu | `unit/test_attacks.py` |
| omniscient attacks see exactly the honest payloads of the same round; honest messages unchanged by the two-phase order; refused on the HTTP call path | `integration/test_robust_simulate.py` |
| centred-clipping centre persists in NodeState.extras = previous aggregate | `integration/test_robust_simulate.py::test_centered_clipping_state_is_the_previous_aggregate` |
| f=2 of 7 under sign flip x4 / scaling x50: median and trimmed mean within 1.5x of no-attack MSE; plain FedAvg diverges (control) | `integration/test_robust_simulate.py::test_robust_rules_stay_near_no_attack_while_fedavg_degrades` (slow) |

What was measured rather than assumed, for the learning test: with the legacy *linear* target a
single silo extrapolates and beats FedAvg, and at Dirichlet alpha=0.1 one seed in five gave
FedAvg / best-silo = 1.02. The test therefore uses the sine target and alpha=0.05 (ratios 0.14-0.72
over seeds 0-4); see its docstring.

## Mutation check (2026-12-08)

Each mutation was applied alone; at least the listed test failed (script kept out of the repo;
re-create from this table).

| mutation | killed by |
|---|---|
| aggregation ignores weights | `test_aggregators::test_weighted_mean_matches_numpy_on_pytree` |
| noise added before clipping | `test_privacy::test_noise_after_clip_has_claimed_std` |
| per-element clipping (legacy) | `test_privacy::test_clip_bounds_global_norm_and_keeps_direction` |
| RDP missing the factor 2 | `test_privacy::test_rdp_formula_against_quadrature` |
| sensitivity C instead of 2C | `test_privacy::test_sensitivity_convention_and_monotonicity` |
| pseudo-gradient sign flipped | `test_fedavg_merge::test_server_merge_is_weighted_fedavg` |
| client adopts the oldest server message | `test_fedavg_merge::test_client_adopts_newest_server_params` |
| privacy noise key not folded with the round | `test_simulate::test_privacy_noise_fresh_each_round_and_independent_across_nodes` |
| attack applied to every node | `test_simulate::test_attack_applied_only_to_byzantine_and_server_sees_it` |
| anchor not reset at round start | `test_fedavg_rounds::test_sync_star_fedavg_matches_oracle` |
| server merges after clients (wrong round order) | `test_fedavg_rounds::test_sync_star_fedavg_matches_oracle` |
| wire decoder skips the shape/dtype check | `test_wire::test_structure_mismatch_rejected` |
| drop probability ignored | `test_memory_transport::test_drop_rate_and_delay_distribution` |
| unweighted FedAvg by default | `test_fedavg_rounds::test_sync_star_fedavg_matches_oracle` |

A test bug found this way: the noise-freshness test first used a 41-parameter model, where a
null correlation of 0.29 is within 2 standard errors. It now uses ~640 parameters and a 5 se bound.

## Mutation check, R4 robust aggregation and attacks (2026-12-08)

Each mutation applied alone to a copy; the R4 tests plus `test_aggregators.py` / `test_simulate.py`
run against it (`-m "not slow"`). Script kept out of the repo; re-create from this table.

| mutation | killed by |
|---|---|
| median is the mean | `test_robust_aggregators::test_bounded_within_breakdown_point_while_mean_diverges[median-*]` |
| trimmed mean keeps one extra top value | `...::test_bounded_within_breakdown_point_while_mean_diverges[trimmed_mean_b3-clustered]` |
| Krum scores over all neighbours (not n-f-2) | `...::test_krum_matches_bruteforce` |
| Krum counts itself as a neighbour | `...::test_krum_survives_k_between_f_and_n_minus_f_minus_2` |
| Krum picks the worst score | `...::test_bounded_within_breakdown_point_while_mean_diverges[krum_f4-*]` |
| Weiszfeld weights 1/d^2 | `...::test_weiszfeld_matches_bruteforce_geometric_median_2d` |
| Weiszfeld never iterates (returns the mean) | `...::test_bounded_within_breakdown_point_while_mean_diverges[geometric_median-*]` |
| RFA's smoothed step 1/max(nu, d) instead of Vardi-Zhang (the shipped code before fc233e9) | `...::test_weiszfeld_matches_bruteforce_geometric_median_2d[points4]` (an input at the start point) |
| clipping ignores the centre | `test_robust_contracts::test_centered_clipping_matches_numpy_loop` |
| clipping never clips | `test_robust_contracts::test_per_leaf_clipping_would_differ_on_this_fixture` (and others) |
| centre not stored in `NodeState.extras` | `test_robust_contracts::test_aggregate_with_state_threads_the_centre_through_extras` |
| a robust rule uses the weights (median -> weighted_mean) | `test_robust_simulate::test_n_samples_lie_reaches_the_server_and_hijacks_weighted_fedavg` |
| ALIE with sample std (ddof=1) / plus instead of minus | `test_attacks::test_alie_is_mean_minus_z_std_per_coordinate` |
| ALIE z_max off by one in s | `test_attacks::test_alie_default_z_is_baruch_z_max` |
| IPM sign | `test_attacks::test_ipm_is_negative_inner_product_with_honest_mean` |
| Gaussian attack reuses one key per leaf | `test_attacks::test_gaussian_draws_each_leaf_independently` |
| `report_n_samples` ignored by the runtime | `test_robust_simulate::test_n_samples_lie_reaches_the_server_and_hijacks_weighted_fedavg` |
| omniscient view not reset per round (stale honest payloads) | `test_robust_simulate::test_omniscient_alie_sees_exactly_the_honest_payloads_of_the_round` |

Survivors: "Byzantine payloads included in the honest list" is an equivalent mutant (with an
omniscient attack the Byzantine nodes do not send in the first phase, so nothing is added);
"Vardi-Zhang step replaced by the plain Weiszfeld step that skips coinciding inputs" also escapes
the data point and converges, so no fixture separates it within 500 iterations.

The FEMNIST grid found the bug fixed in fc233e9: under ALIE with z = 0 (f = 1 of 10) the attacker
sends the honest mean, which is where Weiszfeld starts, and the smoothed step stayed there.

