# LBF-20N Registration: Exact Boundary-Factor Inference and Expanded Campaign

Parent: `origin/main` (including PR #383 LBF-20M tested source `40824b86e72da8fe54874ec9d9619d41b2706488`, merge `061aa65d8437ce78b6e0e2fa3c3703a69c2adfcf`, original CI receipts SHA-256 `19cc7913b23d298f37dd6f439659a513e6b22fe16679ff49954b7cd336455b9f`).
Status: **Development-only, standard-library CPU experiment. Zero training (`new_training_fits = 0`), zero GPU, zero paid model calls, zero held-out/sealed evaluation data accessed.**

## 1. Exact Semantic Contract

Let $X$ be the variable set ($|D_v| \le 4$, packed bitmasks), $C \subseteq X$ a cutset (supplied or automatically discovered from the graph only), and $H_1, \dots, H_m$ the connected components of the graph induced by $X \setminus C$. Let $B_j \subseteq C$ be the boundary of $H_j$ (variables in $C$ adjacent to $H_j$). A query $E$ is a conjunction of arbitrary bitmask constraints on original variables (including empty masks, singletons, multi-value masks, retractions, repeated evidence, and out-of-domain masks).

For each component $j$ and boundary assignment $b$ on $B_j$:
1. Restrict every $v \in H_j$ by intersecting its original domain with all incident constraint rows determined by $b$, and retain all constraints internal to $H_j$ plus local evidence $E_j$. Let $T_j(b, E_j)$ be the resulting local solution relation and $F_j(b, E_j) = \mathbf{1}[T_j(b, E_j) \ne \emptyset]$.
2. Define the selector relation over $C$:
   $$Q_E(c) = [\text{original cutset domains, internal cutset constraints, and } E_C] \wedge \prod_{j=1}^m F_j(c|_{B_j}, E_j).$$
3. Exact outputs:
   - Global satisfiability iff $Q_E$ is nonempty.
   - Cutset supports: unary projections of $Q_E$.
   - Component supports ($v \in H_j$): union of $\pi_v(T_j(b, E_j))$ over **full joint boundary projections** $b \in \pi_{B_j}(Q_E)$ (never the Cartesian product of unary boundary marginals).
   - Global witness: select $c \in Q_E$, recover one local witness $w_j \in T_j(c|_{B_j}, E_j)$ per component, glue disjoint scopes, and validate against every original domain, original constraint, and query mask.
4. Component local cache keys include `(component_identity, full_conditioned_unary_domain_vector, sorted_local_evidence)`. Distinct boundary assignments sharing a restricted domain vector may reuse the cached local marginal table while remaining distinct boundary labels in $F_j$ and $\pi_{B_j}(Q_E)$.
5. Empty cutsets ($C = \emptyset$), full cutsets ($C = X$), disconnected components, empty boundaries ($B_j = \emptyset$), and non-binary cutset factors are valid.
6. Any resource/width/boundary/wall/memory cap returns an explicit `status = "cap"` with its reason and empty answers. A cap is **never** interpreted as UNSAT.

## 2. Formal Verification Layer (`lean/LBF20Boundary.lean`)

Compiled with Lean `4.19.0` (`--threads=1`), requiring zero axioms across all 13 declarations:
- Abstract semantic theorems: `restriction_correct`, `component_partition_glue`, `factor_feasibility_iff`, `selector_sat_iff`, `cutset_support_exact`, `component_support_union_exact`, `witness_reconstruction_sound`, `cache_key_congruence`, `cap_sound_abstention`.
- Explicit counterexamples: `cross_component_counterexample` (incompatible selector assignments across two components), `non_rectangular_boundary_counterexample` (Cartesian unary marginals falsely certifying an unsupported value).
- Kernel-checked finite replays (`rfl`): `replay_sat_witness_valid` and `replay_unsat_contradiction`.
- Scope distinction preserved: Lean theorems establish abstract semantics plus kernel-checked finite replays; Python executable outputs are checked separately by the exhaustive audit and independent oracles.

## 3. Resource Guardrails & Environment Policy

- Python `3.11.x` with assertions enabled (`PYTHONOPTIMIZE` cleared, `sys.flags.optimize == 0`, `PYTHONHASHSEED=0`), CPU only, single worker per repetition.
- Memory cap: `6 GiB` (`6,442,450,944` bytes) enforced via OS process memory limit (Windows Job Object `JOB_OBJECT_LIMIT_PROCESS_MEMORY` / POSIX `RLIMIT_AS`); actual enforcement status and whole-process peak RSS (`PeakWorkingSetSize` / `ru_maxrss`) are recorded in receipts.
- Structural caps: residual bag cap `6`, selector bag cap `6`, local boundary raw-assignment cap `256` (for `direct_bag8` wider control: bag cap `8` under the same process memory and per-root wall caps; for `dfs_cover`: safe node cap `25,000` / wall cap `0.5 s` per root; for pinned `lbf20m_*`: state cap `4,096`, edge cap `16,384`, residual bag cap `6`).
- Nominal bag bits (`base_bag_bits`, `query_bag_bits`, `selector_bag_bits`) exclude Python object, factor-table, diagram, and index overhead and are never equated to actual RSS.
- Arm order is rotated deterministically per root; static and value-dependent caches (`lift`, `project`, `partition`) are cleared before each measured arm.

## 4. Frozen Cohorts & Seed Lineages

Generator seeds are split strictly by cohort and family lineage (no seed reuse across dev, scaling extrapolation, or regression):

1. **`audit_exhaustive` (seed lineage `2026120201`):**
   - 72 random tiny systems (24 each $n \in \{4, 5, 6\}$), exhaustive root/singleton/joint queries + arbitrary multi-value masks, retractions, repeated evidence, out-of-domain masks, empty masks, unsatisfiable local factors, contradictory cross-component evidence, non-rectangular boundary feasibility, disconnected systems, empty/full cutsets, cutset-only ternary factor, and explicit cap checks (`bag_cap`, `boundary_cap`, `selector_cap`).
2. **`retro_20m` (regression cohort — pinned 20M receipts SHA-256 `19cc7913...`):**
   - All 62 archived LBF-20M roots (8 capped, 18 bipartite, 24 mixed, 12 fresh_explosion), 342 archived oracle queries. Separate regression cohort; not fresh generalization.
3. **`dev_stress` (bounded development tier — 12 independent roots per family = 72 roots, seed lineage `2026120210..2026120269`):**
   - `block6_overlap12`: 6-variable residual clique blocks, overlapping boundaries of size 1..2 ($k=6$ selectors, 12 roots).
   - `block6_mixed_b1_4`: 6-variable residual blocks with mixed overlapping boundaries of sizes 1..4 (including boundary size 4 = 256 raw rows and boundary size 3 nonfunctional couplings, 12 roots).
   - `cyclic_selectors`: cyclic selector graph (ring + chord / 2-tree cycles) with 6-variable residual blocks and non-rectangular boundary feasibility (12 roots).
   - `hub_long_range`: hub-and-long-range edges creating wider selector interactions with 4-variable residual blocks (12 roots).
   - `wide_adversarial`: deliberately wide selector cliques ($K_7$ / dense width > 6), missing/adversarial cutsets, and UNSAT cases testing explicit cap preservation (`bag_cap`, `boundary_cap`) and direct fallback (12 roots).
   - `random_nonfunc_unsat`: random nonfunctional CSPs with mixed SAT/UNSAT roots, disconnected components, and non-rectangular boundaries (12 roots).
4. **`scale_extrapolation` (separate extrapolation tier — $k \in \{4, 8, 16, 32, 64, 128\}$, 2 independent roots per size per family = 36 roots, seed lineage `2026120300+`):**
   - `chain6_single`: 6-variable residual cliques, single-selector boundaries, $k \in \{4, 8, 16, 32, 64, 128\}$.
   - `chain6_overlap2`: 6-variable residual cliques, overlapping 2-selector boundaries, $k \in \{4, 8, 16, 32, 64, 128\}$.
   - `ring4_cyclic`: cyclic selector ring (treewidth 2), 4-variable residual cliques, $k \in \{4, 8, 16, 32, 64, 128\}$.
5. **`query_streams` (seed lineage `2026120400+`):**
   - Stream lengths $L \in \{1, 8, 64, 256\}$ under both `locality` (hot working set with repeated evidence) and `adversarial_shift` (cycling distinct evidence masks to induce thrashing/evictions), comparing `boundary_nocache`, `boundary_lru16`, `boundary_lru64`, and `boundary_lru256` (immutable base cache separated from bounded query LRU).
6. **`auto_cutset_discovery` (graph-only planning, zero supplied cutsets):**
   - Evaluates `auto_degree`, `auto_minfill`, `auto_profile_greedy`, and `auto_adaptive` (scoring candidate cutsets by $\sum_j (\text{distinct local boundary signatures} \times \text{local bag cost}) + \text{selector plan cost} + \text{observed query term}$, with full original graph $C = \emptyset$ direct plan included as a valid candidate) on `dev_stress` and `retro_20m`, charging 100% of planning time.

## 5. Arms, Independent Oracles & Verification Gate

- **Measured arms:** `lbf20m_components`, `lbf20m_query_cache`, `direct_bag6`, `direct_bag8`, `dfs_cover`, `transfer_dp`, `boundary_nocache`, `boundary_lru`, `boundary_auto`.
- **Independent oracles (`lbf20n_oracle.py`, zero shared `Junction`/`Boundary` message passing):**
  - Exhaustive brute force for small systems ($n \le 6$).
  - Independent AC+DFS support-cover oracle with explicit `oracle_cap` distinct from arm caps.
  - Independent forward-backward transfer DP with local brute-force block enumeration for all `chain6_*` and `ring4_cyclic` scaling roots up to $k=128$.
  - Universal witness validator checking every returned witness against all original domains, edges, and query evidence.
  - Any root where the independent oracle hits `oracle_cap` is marked `unverified_oracle_cap` and never counted as oracle-verified exact.
- **Repetitions:** Smoke run precedes campaign freeze; full campaign runs `5` sequential cold-process repetitions on `dev_stress`, `retro_20m`, `scale_extrapolation` ($k \le 128$), `query_streams`, and `auto_cutset_discovery` (or recorded exact count per tier if a tier is bounded), reporting per-root medians and spreads, matched common-root timing comparisons, and all-root coverage.
- **Stop rule:** Any correctness mismatch halts evaluation, requires a logged repair, and restarts registered comparisons. No result-based architecture promotion; training remains disabled.
