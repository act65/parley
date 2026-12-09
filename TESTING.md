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
| `-m "not expensive" -n 4 --dist loadfile`, after R5 (2026-12-08, load 38, FEMNIST experiment running alongside) | 227 passed | 272 s |
| same, with gossip (+41 tests), 2026-12-08, load average 13-19 | 207 passed | 119 s |
| after merging R3 + R5 and wiring gossip x outer optimiser (2026-12-08) | 270 passed | 155 s |
| R4 branch alone, after robust aggregation + attacks (load average ~20-30) | 272 passed | 144 s |
| ClippedGossip + fallback branch (2026-12-08, load average 50-56) | 428 passed | 258 s |
| after merging R3 + R4 + R5 (2026-12-08) | 375 passed, 1 failed (port-reuse race in a test; fixed, see test_close_releases_port_*) | 113 s |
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
| R5 outer SGD lr 1 == FedAvg for every inner optimiser (sgd, momentum, nesterov, adam, adamw) x inner state keep/reset, vs hand-written optimisers; keep != reset (control) | `numerical/test_outer_rounds.py` |
| R5 outer Nesterov == `b = mu b + g; x -= lr (g + mu b)` over 6 rounds, unequal weights; momentum persists (memoryless control differs) | `numerical/test_outer_optimizers.py::test_outer_nesterov_*`, `::test_outer_momentum_lost_*` |
| R5 FedAdam / FedYogi == Reddi et al. 2021 Alg. 2 in numpy (Yogi sign takes both values); != optax.adam (bias correction) | `numerical/test_outer_optimizers.py::test_fed_adaptive_*` |
| R5 staleness f(s) by hand; server step = sum n_i f(s_i) d_i / sum n_i; all fresh -> bitwise plain FedAvg; lone stale message not re-normalised | `unit/test_outer.py`, `numerical/test_outer_optimizers.py::test_stale_*`, `::test_all_fresh_*`, `::test_single_stale_*`, `integration/test_outer_simulate.py::test_async_*`, `::test_sync_staleness_*` |
| R5 gossip hook `NodeOuterStep`: sgd(1) == base; Nesterov == per-node recursion on a 3-node path with MH weights | `numerical/test_outer_optimizers.py::test_gossip_*` |
| R5 config -> DiLoCo (adamw inner, Nesterov outer) in the simulator == replay of the server's messages; inner AdamW count keeps growing (keep) / is 0 (reset) | `integration/test_outer_simulate.py` |
| R5 heterogeneous quadratics, K=50, eta=0.01: outer Nesterov reaches the target in <= 0.67x FedAvg's rounds (seeds 0-3); boundary pinned: at eta=0.5 it does not help; dead control (lr 0) never reaches it | `numerical/test_outer_quadratic.py` |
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
| ClippedGossip merge == `x_i + sum_j W_ij clip(x_j - x_i, tau)` on flat numpy (global L2; per-leaf clipping would differ on the fixture) | `numerical/test_clipped_gossip.py::test_merge_equals_paper_form`, `::test_per_leaf_*` |
| ClippedGossip tau = inf == plain gossip bit for bit (pure merges with drops; config `tau=inf` through the simulator with delays + drops) | `numerical/test_clipped_gossip.py::test_tau_inf_*`, `integration/test_clipped_gossip_simulate.py::test_tau_inf_*` |
| one merge moves a node by <= tau_i sum_{received} W_ij with neighbours at 1e6 (fixed and adaptive tau) | `numerical/test_clipped_gossip.py::test_one_merge_moves_*` |
| f = 2 Byzantine nodes sending params of size M: honest nodes stay within R tau over R rounds and are M-independent (1e3 vs 1e6); plain gossip dragged > 1e4 (control); same through the simulator with local SGD and `scaling` x1e6 (plain gossip overflows) | `numerical/test_clipped_gossip.py::test_byzantine_*`, `integration/test_clipped_gossip_simulate.py::test_byzantine_*` |
| network mean: preserved to 1e-12 with one fixed tau while clipping is active (clip is odd, W symmetric), also under symmetric drops; adaptive per-node radii shift it by exactly (1/n) sum_{i<j} W_ij (s_ij - s_ji)(x_j - x_i) (non-zero on the fixture); one-way delivery shifts it by W_ij clip(x_j - x_i)/n | `numerical/test_clipped_gossip.py::test_fixed_tau_preserves_*`, `::test_adaptive_tau_mean_shift_*`, `::test_one_way_*` |
| adaptive tau == threshold oracle (largest r with weight of {self} + {d_j <= r} <= 1 - delta) and a hand example | `numerical/test_clipped_gossip.py::test_adaptive_tau_*` |
| no attack, adaptive tau: pooled MSE within 15% of plain gossip; both beat training alone (control) | `integration/test_clipped_gossip_simulate.py::test_no_attack_*` (slow) |
| config surface `gossip_rule=clipped` + `aggregator_kwargs.{tau, tau_rule, delta}`; bad values raise; `relative_to_anchor` sends anchor + fn(x - anchor), refused for delta / omniscient; runtime passes the round-start params | `unit/test_clipped_gossip_config.py` |
| krum (n < 2f+3, m > n-f) and trimmed mean (n <= 2b) with too few updates == numpy median, warned and counted once per call (once per trace under jit); from the minimum on, no fallback; star FedAvg with drop_prob 0.3: fallback count == rounds with 1..min-1 messages | `numerical/test_aggregator_fallback.py` |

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

## Mutation check, R5 outer optimisers (2026-12-08)

Each applied alone to `parley/outer.py` / `parley/algorithms.py`; the outer test files were run.
15 of 16 killed; the survivor is an equivalent mutant.

| mutation | killed by |
|---|---|
| FedAdam bias-corrected (optax-style) | `test_outer_optimizers::test_fed_adaptive_matches_paper_equations[fedadam]` |
| Yogi sign flipped | `::test_fed_adaptive_matches_paper_equations[fedyogi]` |
| v0 = 0 instead of tau^2 | `::test_fed_adaptive_matches_paper_equations[fedadam]` |
| tau inside the sqrt | `::test_fed_adaptive_matches_paper_equations[fedadam]` |
| staleness factors ignored | `::test_stale_server_step_is_scaled_weighted_mean`, `::test_single_stale_message_is_not_renormalised` |
| staleness on the weights (re-normalised) | `::test_stale_server_step_is_scaled_weighted_mean[hinge-2.0-0]`, `::test_single_stale_*` |
| polynomial (s)^-a instead of (1+s)^-a | `test_outer::test_staleness_values_by_hand` |
| hinge `s < b` instead of `s <= b` | survived: equivalent (both branches give 1 at s = b) |
| inner_state=reset ignored | `test_outer_rounds::...[momentum-reset]` (and nesterov, adam, adamw) |
| inner state always reset | `test_outer_rounds::...[momentum-keep]` |
| gossip pseudo-gradient sign | `test_outer::test_outer_step_sgd1_returns_target` |
| gossip outer step from mixed, not anchor | `test_outer::test_node_outer_step_contract` |
| gossip outer state not persisted | `test_outer_optimizers::test_gossip_outer_nesterov_matches_per_node_recursion` |
| nesterov flag dropped from config | `test_outer::test_nesterov_flag_reaches_optax` |
| adamw weight decay dropped | `test_outer::test_adamw_applies_decoupled_weight_decay` |
| server outer state re-initialised every round | `test_outer_optimizers::test_outer_nesterov_matches_hand_recursion_over_rounds` |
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


## Known flakiness (2026-12-08)

- `integration/test_http_transport.py::test_close_releases_port_and_threads_are_daemons`: failed
  once in a full run (2026-12-09) on `not a._thread.is_alive()`. Cause: `HttpTransport.close()`
  returned when werkzeug's `serve_forever` loop ended, before the thread itself had exited. Fixed:
  `close()` now joins the thread (timeout 5 s); 60/60 repeat runs clean. Probably also the
  unidentified 2026-12-08 failure in this file.
- `integration/test_nodes.py::test_dead_peer_does_not_hang_the_run` failed once at load ~50 (8 s
  round timeout) and passed on rerun.

## Mutation check, ClippedGossip + aggregator fallback (2026-12-08)

Each applied alone to a copy (imported via PYTHONPATH, checked); the four new test files run with
`-m "not slow" -x`, so the first killing test is listed. 12 of 12 killed.

| mutation | killed by |
|---|---|
| clip centre at 0 (clip x_j, not x_j - x_i) | `numerical/test_clipped_gossip.py::test_merge_equals_paper_form` |
| self weight W_ii only (missing and clipped weight lost) | `unit/test_clipped_gossip_config.py::test_merge_contract` |
| self weight 1 - sum W (ignores the clipping) | `numerical/test_clipped_gossip.py::test_merge_equals_paper_form` |
| scale tau/d without min(1, .) (near neighbours pushed out) | `unit/test_clipped_gossip_config.py::test_single_far_neighbour_hand_computed` |
| adaptive: self weight not counted in the 1 - delta budget | `numerical/test_clipped_gossip.py::test_byzantine_*[adaptive]` |
| adaptive: weighted mean distance instead of RMS | `numerical/test_clipped_gossip.py::test_adaptive_tau_hand_example` |
| adaptive: farthest neighbours first | `numerical/test_clipped_gossip.py::test_byzantine_*[adaptive]` |
| `relative_to_anchor` ignored | `unit/test_clipped_gossip_config.py::test_relative_to_anchor_attacks_the_update` |
| runtime passes current params (not round-start) as anchor | `unit/test_clipped_gossip_config.py::test_runtime_passes_round_start_params_as_anchor` |
| fallback returns the mean | `numerical/test_aggregator_fallback.py::test_too_few_updates_*` |
| fallback not counted | `numerical/test_aggregator_fallback.py::test_too_few_updates_*` |
| Multi-Krum m > n - f still raises | `numerical/test_aggregator_fallback.py::test_too_few_updates_*[krum-<lambda>-5-6]` |

## Experiments (2026-12-09)

`experiments/` is not collected by pytest. Each experiment's smoke test is its small scale, e.g.
`uv run python experiments/demo/run.py --scale small` (every panel and code path, a few minutes;
results committed in `experiments/demo/results/small/`). The headline figure's arms rest on the
library claims above (FedAvg, gossip and ClippedGossip oracles, aggregator and attack tests, outer
optimiser oracles); `summarise.py` adds run-level checks (curve flatness, diverged runs, lr at a
grid edge) to `SUMMARY.md`.
