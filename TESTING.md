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
| same, with gossip (+41 tests), 2026-12-08, load average 13-19 | 207 passed | 119 s |
| `-m "not slow and not network and not expensive"` | 152 passed | 50 s |
| `test_femnist_fedavg.py --run-expensive` (FEMNIST cache in `$FEMNIST_DIR`) | 1 | 47 s |

At load average ~50 on devbox, `test_nodes.py::test_dead_peer_does_not_hang_the_run` failed once
(clients did not reach the server within its 8 s round timeout: `missing == [1, 2, 3]`); it passed
on rerun at load ~15. It is timing-sensitive by design. The slowest tests are the real multi-process runs (`tests/integration/test_nodes.py`, 20-27 s each:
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
| gossip merge = sum_j W_ij x_j; missing weight on self; newest message per sender; opt_state untouched; star / privacy refused | `unit/test_gossip.py` |
| gossip, no local steps: network mean preserved to 1e-12 (ring, random-regular, complete, irregular path); control: row-stochastic weights drift | `numerical/test_gossip_mixing.py::test_pure_averaging_*`, `::test_control_row_stochastic_*` |
| disagreement contracts at lambda_2 = 2nd-largest \|eig(W)\| (numpy oracle): bound every round, asymptotic rate, exact on an eigenvector; complete graph: one round | `numerical/test_gossip_mixing.py::test_disagreement_*`, `::test_eigenvector_*`, `::test_complete_graph_*` |
| D-PSGD on a heterogeneous quadratic -> closed-form fixed point, mean within O(eta) of the global optimum (not mean of local optima); control: no communication -> local optima | `numerical/test_gossip_mixing.py::test_dpsgd_*`, `::test_control_no_communication_*` |
| complete-graph gossip == unweighted FedAvg aggregate (not weighted) | `numerical/test_gossip_mixing.py::test_complete_graph_gossip_equals_*`, `integration/test_gossip_simulate.py::test_sync_gossip_matches_dpsgd_oracle[complete-None]` |
| drops: symmetric drops preserve the mean exactly; one-way delivery j->i shifts it by exactly W_ij (x_j - x_i)/n (pure and through the simulator's drop log); renormalising would drift (control); updates stay in the convex hull | `numerical/test_gossip_mixing.py::test_symmetric_drops_*`, `::test_one_way_*`, `::test_control_renormalising_*`, `::test_updates_stay_*`, `integration/test_gossip_simulate.py::test_dropped_*` |
| simulated sync D-PSGD == hand-written oracle (K SGD steps + W mixing) on ring and complete, with momentum persisting across rounds | `integration/test_gossip_simulate.py::test_sync_gossip_matches_dpsgd_oracle` |
| delays + drops: stale params mixed, consensus still reached, values stay in the hull | `integration/test_gossip_simulate.py::test_delays_and_drops_*` |
| HTTP gossip ring (4 processes, staggered starts) == simulator; each node hears exactly its 2 neighbours | `integration/test_gossip_nodes.py` |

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

Gossip (2026-12-08, `parley/gossip.py`, 9 mutations, all killed; run on the three gossip test files):

| mutation | killed by |
|---|---|
| renormalise over the messages that arrived (instead of missing weight on self) | `test_gossip::test_missing_neighbour_weight_goes_to_self`, `test_gossip_mixing::test_symmetric_drops_*`, `::test_one_way_*`, `test_gossip_simulate::test_dropped_*` |
| self weight W_ii only (missing weight lost: rows no longer sum to 1) | the above + `test_gossip_mixing::test_updates_stay_in_convex_hull_under_drops`, `test_gossip_simulate::test_delays_*` |
| oldest message per sender instead of newest | `test_gossip::test_newest_message_per_sender_supersedes_older` (only; the delay test cannot see it) |
| uniform 1/(deg+1) weights instead of `ctx.mixing_weights` | `test_gossip_mixing::test_pure_averaging_preserves_mean_exactly[path5]`, `test_gossip::test_full_merge_is_weighted_mix` |
| weights paired with the wrong senders | `test_gossip::test_full_merge_is_weighted_mix` |
| own term uses the round-start anchor | `test_gossip_simulate::test_sync_gossip_matches_dpsgd_oracle` |
| outgoing sends the anchor (pre-local-step params) | `test_gossip_simulate::test_sync_gossip_matches_dpsgd_oracle` |
| inner optimiser state reset at merge | `test_gossip_simulate::test_sync_gossip_matches_dpsgd_oracle[ring-0.9]`, `test_gossip::test_merge_does_not_touch_*` |
| zero messages zero the params | `test_gossip::test_zero_messages_keep_state`, drop tests |

A test bug found this way: the noise-freshness test first used a 41-parameter model, where a
null correlation of 0.29 is within 2 standard errors. It now uses ~640 parameters and a 5 se bound.
