# LBF-20O Registration: Incremental Exact Boundary Inference & Adaptive Computation Routing

Parent: Hardened LBF-20N commit `ab4a873fc8c5857e4ec28ba2e9f7412f67192ff4` (PR #443, crossing-hyperfactor hardening applied on top of 20N `133368c3192247005c125a0f8419380a4b0a47c7` and 20M `40824b86e72da8fe54874ec9d9619d41b2706488`).
Status: **Development-only, CPU-only, single-worker standard-library experiment. Zero training (`new_training_fits = 0`), zero GPU, zero paid model calls, zero sealed/held-out data accessed.**

## 1. Hardened Boundary Contract & Incremental Semantics

1. **Complete factor accounting:** Every original variable, binary edge, and arbitrary-arity hyperfactor (`extra_factors`) is accounted for **exactly once** across cutset-internal factors, component-internal factors, and crossing component factors (conditioned on complete boundary assignments and retained as exact residual relations). Every conditioned residual relation is included in component cache keys.
2. **Persistent directed separator messages (`IncrementalJunction`):**
   - Stores immutable original static bag tables (`orig_bag[i]`), mutable dynamic factor slots, current variable evidence masks, effective bag tables (`local_tab[i]`), persistent directed separator messages `msg[(u, v)]`, and calibrated bag marginals `calibrated[i]`.
   - Each outgoing message `msg[(u, v)]` is computed strictly from `local_tab[u]` and every incoming message `msg[(w, u)]` for `w ≠ v` (never `msg[(v, u)]`).
   - On evidence insertion, replacement, retraction, or dynamic factor update: recompute `local_tab[i]` from immutable `orig_bag[i]` + current dynamic factors + current evidence masks; enqueue outgoing directed edges from changed bags; propagate along the dependency frontier and stop whenever `new_msg == old_msg`.
   - Retraction and recovery from contradictory UNSAT queries are exact because effective tables always rebuild from immutable original factors.
   - **Transactional cap handling:** Any cap (`wall_cap` / `mem_cap`) mid-update either rolls back cleanly to the previous valid calibrated state or marks the engine explicitly `invalidated` requiring full reconstruction. Never exposes a corrupted marginal and never equates a cap with UNSAT.
3. **Incremental Boundary Engine (`IncrementalBoundaryEngine`):**
   - Tracks per-component evidence deltas so unchanged components incur zero re-evaluation.
   - Pushes only changed component feasibility masks and cutset evidence deltas into `IncrementalJunction`.
   - Incrementally updates variable supports only for bags/components whose calibrated marginals or local supports changed, and reconstructs validated global witnesses on demand.

## 2. Formal Verification Layer (`lean/LBF20Incremental.lean`)

Compiled with Lean `4.19.0` (`--threads=1`), requiring **13 / 13** declarations completely axiom-free (`does not depend on any axioms`):
- Abstract theorems: `complete_factor_accounting`, `cache_key_conditioned_equality`, `directed_separator_message_exact`, `dependency_local_message_replacement`, `sound_reuse_unchanged_inputs`, `exact_retraction_and_replacement`, `transactional_cap_abstention`, `global_witness_reconstruction`.
- Kernel-checked finite replays (`rfl`): `crossing_mask_value`, `replay_crossing_sat_witness`, `replay_crossing_rejects_wrong_val`, `replay_unsat_contradiction`, `replay_retraction_recovery`.
- Abstract theorem claims remain explicitly separated from finite Python audits and oracle verification.

## 3. Matched Controls & Cheap Staged Dispatcher

All arms run cold per root/stream with explicit accounting of `plan_seconds`, `failed_attempt_seconds`, `setup_seconds`, `ttfa_seconds`, `evidence_update_seconds`, `propagation_seconds`, `support_extract_seconds`, `witness_seconds`, `amortized_query_ms`, `changed_factors`, `dirty_messages`, `recomputed_messages`, `propagation_radius`, nominal `cache_bytes`, actual process `peak_rss_mib`, and explicit cap reasons:

1. `lbf20m_components` — pinned LBF-20M component cache
2. `lbf20m_query_cache` — pinned LBF-20M query cache
3. `lbf20n_full` — hardened LBF-20N full recalibration (`lru_max=0`)
4. `lbf20n_lru` — hardened LBF-20N bounded LRU (`lru_max=64`)
5. `inc_direct_msg` — incremental directed-message propagation (no component query cache)
6. `inc_boundary_cache` — incremental directed-message propagation + component-dirty tracking + bounded component LRU (`lru_max=64`)
7. `transfer_dp` — specialized chain/ring transfer DP
8. `direct_bag6` — direct calibrated elimination (bag cap 6)
9. `direct_bag8` — wider direct calibrated elimination (bag cap 8, equal memory/wall caps)
10. `dfs_cover` — bounded complete AC+DFS witness-cover
11. `staged_dispatch_fixed` — cheap structural dispatcher on fixed cutset using public graph structure, boundary size, raw branch product, estimated diagram growth, and query horizon $L$
12. `staged_dispatch_auto` — cheap graph-only automatic cutset discovery (staged cheap `degree` before `minfill`/`profile_greedy`, plus `direct_bag6`/`direct_bag8` fallback) + structural engine routing, charging 100% of planning and failed attempts

## 4. Frozen Campaign Cohorts & Seed Lineages

1. **`audit_exhaustive` (seed lineage `2026120301`):**
   - Crossing-hyperfactor exhaustive suite (`crossing_ternary` + random ternary/4-ary crossing hyperfactors), incremental randomized mutation streams (insertion, replacement, retraction, repeated, contradictory UNSAT + full recovery, disconnected components) verified step-by-step against independent `brute_support`, plus transactional rollback/invalidation tests.
2. **`fresh_streams` (seed lineage `2026120500+`, 48 balanced stream tasks covering all 7 families, selectors `k ∈ {16, 32, 64, 128}`, stream lengths `L ∈ {1, 8, 64, 256, 1024}`):**
   - `chain6_local` (`k ∈ {16, 32, 64, 128}`, `L ∈ {1, 8, 64, 256, 1024}`): localized single-block evidence updates.
   - `chain6_distant` (`k ∈ {16, 64, 128}`, `L ∈ {64, 256}`): spatially distant evidence jumps across the chain.
   - `ring4_alternating` (`k ∈ {16, 64, 128}`, `L ∈ {64, 256}`): alternating contradictory UNSAT and SAT queries, complete retractions, and repeated evidence on cyclic selector rings.
   - `chain6_sep_shock` (`k ∈ {16, 64}`, `L ∈ {64, 256}`): strong separator-support changes propagating multi-hop waves.
   - `mixed_hyper_boundary` (`k ∈ {16, 32}`, `L ∈ {64, 256}`): mixed crossing ternary/binary hyperedge boundaries verified against independent brute-block chain transfer-DP oracle.
   - `high_width_distractor` (`k ∈ {16, 32}`, `L = 64`): wide $K_7$ distractor cliques testing caps, rollback, and staged fallback.
   - `cache_thrash` (`k ∈ {16, 64}`, `L ∈ {64, 256, 1024}`): adversarial cache-thrashing evidence streams (oracle verifies up to 24 distinct boundary queries per stream via `transfer_dp_oracle_batch` reusing per-block brute enumerations).
   - *Logged pre-evaluation revision:* Attempt 0 (`b8922988`) stalled inside unbatched brute-block oracle evaluation on `k=128` / `L=1024` (>20 min on repeat-01) and was halted and preserved as incomplete. Added `transfer_dp_oracle_batch` (pure brute-block memoization inside the independent oracle) and balanced the fresh grid to 48 tasks before re-freezing registration.
3. **`auto_routing_comparison`:** Graph-only `staged_dispatch_auto` vs `boundary_auto` (20N exhaustive adaptive planner) across `dev_stress` (72 roots) + `retro_20m` (62 roots), testing whether staged dispatch reduces automatic planning cost while preserving coverage.
4. **`regression_20n_170`:** All 170 previous LBF-20N roots (62 `retro_20m` + 72 `dev_stress` + 36 `scale_extrapolation`) verified with `inc_boundary_cache` against independent oracles (`0` mismatches).

## 5. Execution Guardrails & Promotion Gates

- **Environment:** Python `3.11.x` (`PYTHONOPTIMIZE` cleared, `sys.flags.optimize == 0`, `PYTHONHASHSEED=0`), CPU only, 1 worker, OS-enforced `6 GiB` process memory ceiling, per-task-arm wall cap `12.0 s` (`0.5 s` / `25,000` nodes for bounded `dfs_cover`), `5` sequential cold-process repetitions (paired per-root medians; repetitions treated as timing measurements of the same root).
- **Promotion gates (evaluated strictly on measured results, negative outcomes retained):**
  1. **Correctness:** Zero semantic mismatches across all audits, fresh streams, and 170-root regression; 100% valid reconstructed witnesses.
  2. **Localized message reduction:** `inc_boundary_cache` achieves **>= 50% fewer recomputed messages** than `lbf20n_lru` / `lbf20n_full` on fresh localized evidence streams (`chain6_local`, `L >= 64`).
  3. **End-to-end query-time improvement:** `inc_boundary_cache` achieves a meaningful end-to-end query-time reduction on fresh localized streams after charging **all** overhead (setup, evidence update, propagation, support extraction).
  4. **Staged dispatch planning gate:** `staged_dispatch_auto` reduces automatic planning cost relative to 20N `auto_adaptive` while preserving equal or higher coverage; disable expensive controllers wherever measured cost exceeds benefit.
  5. **No neural training:** Training stays disabled (`new_training_fits = 0`).
