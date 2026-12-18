# LBF-20N Expanded Boundary-Factor Inference Results

Development-only, CPU-only, single-worker standard-library evaluation (`new_training_fits = 0`, zero GPU, zero paid model calls). Pre-evaluation registration frozen at commit `5afeb2a7b2282569d9630e52d4f15237183202f8` (`LBF_20N_REGISTRATION.md`).

## 1. Custody, Formal Proofs & Verification Summary

- **Stage B unchanged pilot regression (`lbf20n-boundary-gym-pilot.zip`, SHA-256 `593911b02c2c180bf51e865be64effa486054a157e918cf24d289f87b1944101`):** Passed unchanged on Python `3.11.18` (`task_sha256` = `c95caf0231466ced1be8573df9a366d0b9bc221adf8f9e1d68d2df8a858551a1`, `72` tiny systems, `2,664` queries, `5,328` exhaustive support checks, `1` cross-terminal check, `3` cap checks, `62/62` archived 20M roots with `342` exact query comparisons against `19cc7913b23d298f37dd6f439659a513e6b22fe16679ff49954b7cd336455b9f`, `28` paired chain rows).
- **Lean `4.19.0` formalization (`lean/LBF20Boundary.lean`, `--threads=1`, exit `0`):** All **13 / 13** declarations report `does not depend on any axioms` (`results/lbf20n/theory.log`), covering restriction correctness, finite-partition disjoint-component assembly, factor feasibility equivalence, global SAT equivalence, cutset support exactness, full joint boundary-projection support union, witness reconstruction soundness, cache-key congruence, sound cap abstention (`Cap ≠ UNSAT`), explicit `cross_component_counterexample`, explicit `non_rectangular_boundary_counterexample`, and native kernel-checked finite SAT witness & UNSAT contradiction replays (`rfl`). Abstract Lean proofs remain distinct from the finite Python implementation audits below.
- **Expanded campaign repetitions:** **5 / 5** sequential cold-process repetitions completed (exit `0`, 100% bit-identical across all deterministic exact rows and non-wall-cutoff fields, `corpus_sha256` = `0e11be2f22a629793fd4ac44fd632ba066e00e82185edb7dd651ed3c6ae98504`; `6` borderline wall-clock cutoff rows on `dfs_cover` / `direct_bag8` are explicitly recorded as partial wall caps in `campaign_summary.json` and `row_timings.csv`).
- **Resource guardrails:** OS `6 GiB` process memory cap **enforced** (`win32_job_object_process_memory`, `JOB_OBJECT_LIMIT_PROCESS_MEMORY=6442450944`). Actual whole-process peak RSS across 5 repetitions: median **588.93 MiB** (min `588.58`, max `589.42` MiB — `<10%` of ceiling); whole-process wall time median **390.05 s** (range `261.09–468.87 s`). Nominal bag bits are reported separately from actual process RSS.
- **Exhaustive finite audit & independent oracles (every repetition):** `72` tiny systems, `2880` queries, `5760` support checks, `2` cross-component checks, `1` non-rectangular projection check, `6` retraction/out-of-domain checks, `12` disconnected/empty/full-cutset checks, `3` ternary cutset factor checks, `4` explicit cap checks, **`0` mismatches**. Independent oracle coverage across campaign roots: **170/170 roots verified** (`0` oracle-capped roots); every returned witness validated against all original constraints and evidence.

## 2. Scaling Extrapolation (`scale_extrapolation`: 36 Roots, `k = 4..128` Selectors)

All 36 scaling roots (`chain6_single`, `chain6_overlap2`, `ring4_cyclic` across `k ∈ {4, 8, 16, 32, 64, 128}`) are independently verified by the brute-block forward-backward transfer DP oracle (`lbf20n_oracle.py`, zero shared message passing). Structural cutsets are supplied here to isolate scaling from discovery.

| Arm | Exact / roots | Oracle verified | Cap reasons | base_bits | query_bits | sel_bits | msgs | Σ plan ms | Σ setup ms | Σ query ms | Σ total ms [min–max] |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `boundary_lru` | 36/36 | 36/36 | - | 17,962,560 | 513,060 | 46,800 | 85,231 | 0.00 | 2543.34 | 312.30 | 2839.06 [1860.80–5797.44] |
| `boundary_nocache` | 36/36 | 36/36 | - | 17,962,560 | 0 | 46,800 | 89,461 | 0.00 | 2744.84 | 358.28 | 3095.39 [1830.85–5731.62] |
| `dfs_cover` | 2/36 | 2/2 | dfs_cutoff×32, dfs_cutoff_partial_3of5×1, dfs_cutoff_partial_4of5×1 | 0 | 0 | 0 | 0 | 0.00 | 0.00 | 600.72 | 600.72 [337.47–825.84] |
| `direct_bag6` | 12/36 | 12/12 | bag_cap×24 | 2,772,720 | 0 | 0 | 39,908 | 0.00 | 1414.73 | 1135.44 | 2570.55 [1509.55–4161.90] |
| `direct_bag8` | 32/36 | 32/32 | wall_cap×2, wall_cap_partial_3of5×1, wall_cap_partial_4of5×1 | 23,574,144 | 0 | 0 | 108,451 | 0.00 | 3296.82 | 17589.21 | 20849.54 [15501.22–36352.23] |
| `lbf20m_components` | 10/36 | 10/10 | diagram_state_cap×26 | 730,432 | 0 | 0 | 7,784 | 0.00 | 146.80 | 116.51 | 271.87 [146.74–371.68] |
| `lbf20m_query_cache` | 10/36 | 10/10 | diagram_state_cap×26 | 730,432 | 162,832 | 0 | 1,852 | 0.00 | 146.75 | 78.31 | 227.11 [138.36–330.45] |
| `transfer_dp` | 36/36 | 36/36 | - | 17,962,560 | 513,060 | 0 | 96,465 | 0.00 | 2801.59 | 368.96 | 3165.47 [1807.53–6065.97] |

| A vs B (matched exact roots) | Roots | Σ total ms A | B | A/B | Roots A faster |
|---|---:|---:|---:|---:|---:|
| `boundary_lru` vs `boundary_nocache` | 36 | 2839.06 | 3095.39 | 0.917× | 23/36 |
| `boundary_lru` vs `lbf20m_query_cache` | 10 | 246.30 | 227.11 | 1.084× | 6/10 |
| `boundary_lru` vs `lbf20m_components` | 10 | 246.30 | 271.87 | 0.906× | 6/10 |
| `boundary_lru` vs `direct_bag6` | 12 | 711.01 | 2570.55 | 0.277× | 12/12 |
| `boundary_lru` vs `direct_bag8` | 32 | 1907.00 | 20849.54 | 0.091× | 32/32 |
| `boundary_lru` vs `transfer_dp` | 36 | 2839.06 | 3165.47 | 0.897× | 20/36 |
| `boundary_lru` vs `dfs_cover` | 2 | 12.59 | 600.72 | 0.021× | 2/2 |

### Per-Family × Size Scaling Breakdown (Σ Median Total ms across 2 Roots per Size; Cap Reasons Explicit)

| Family | k (selectors) | `lbf20m_query_cache` | `direct_bag6` | `direct_bag8` | `dfs_cover` | `transfer_dp` | `boundary_nocache` | `boundary_lru` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `chain6_single` | 4 | 21.76 ms | cap (bag_cap) | 432.71 ms | cap (dfs_cutoff) | 62.89 ms | 55.63 ms | 58.51 ms |
| `chain6_single` | 8 | 89.43 ms | cap (bag_cap) | 570.52 ms | cap (dfs_cutoff) | 64.78 ms | 65.01 ms | 65.31 ms |
| `chain6_single` | 16 | cap (diagram_state_cap) | cap (bag_cap) | 544.54 ms | cap (dfs_cutoff) | 74.72 ms | 73.66 ms | 78.51 ms |
| `chain6_single` | 32 | cap (diagram_state_cap) | cap (bag_cap) | 576.64 ms | cap (dfs_cutoff) | 89.55 ms | 94.86 ms | 95.91 ms |
| `chain6_single` | 64 | cap (diagram_state_cap) | cap (bag_cap) | 1178.57 ms | cap (dfs_cutoff) | 192.66 ms | 182.19 ms | 193.46 ms |
| `chain6_single` | 128 | cap (diagram_state_cap) | cap (bag_cap) | 2827.30 ms | cap (dfs_cutoff) | 500.82 ms | 395.83 ms | 376.96 ms |
| `chain6_overlap2` | 4 | 17.13 ms | cap (bag_cap) | 2165.87 ms | cap (dfs_cutoff_partial_3of5,dfs_cutoff_partial_4of5) | 55.20 ms | 53.16 ms | 52.99 ms |
| `chain6_overlap2` | 8 | 83.96 ms | cap (bag_cap) | 2338.17 ms | cap (dfs_cutoff) | 58.33 ms | 62.08 ms | 56.90 ms |
| `chain6_overlap2` | 16 | cap (diagram_state_cap) | cap (bag_cap) | 3075.15 ms | cap (dfs_cutoff) | 73.38 ms | 74.66 ms | 71.88 ms |
| `chain6_overlap2` | 32 | cap (diagram_state_cap) | cap (bag_cap) | 4645.95 ms | cap (dfs_cutoff) | 153.58 ms | 151.78 ms | 145.57 ms |
| `chain6_overlap2` | 64 | cap (diagram_state_cap) | cap (bag_cap) | cap (wall_cap_partial_3of5,wall_cap_partial_4of5) | cap (dfs_cutoff) | 269.86 ms | 329.97 ms | 287.81 ms |
| `chain6_overlap2` | 128 | cap (diagram_state_cap) | cap (bag_cap) | cap (wall_cap) | cap (dfs_cutoff) | 728.03 ms | 775.47 ms | 644.25 ms |
| `ring4_cyclic` | 4 | 14.83 ms | 78.13 ms | 71.74 ms | 600.72 ms | 10.96 ms | 13.17 ms | 12.59 ms |
| `ring4_cyclic` | 8 | cap (diagram_state_cap) | 90.21 ms | 117.06 ms | cap (dfs_cutoff) | 21.81 ms | 20.86 ms | 19.75 ms |
| `ring4_cyclic` | 16 | cap (diagram_state_cap) | 115.06 ms | 128.18 ms | cap (dfs_cutoff) | 33.13 ms | 35.57 ms | 34.69 ms |
| `ring4_cyclic` | 32 | cap (diagram_state_cap) | 189.45 ms | 174.31 ms | cap (dfs_cutoff) | 82.17 ms | 68.40 ms | 77.47 ms |
| `ring4_cyclic` | 64 | cap (diagram_state_cap) | 506.01 ms | 492.80 ms | cap (dfs_cutoff) | 164.17 ms | 181.96 ms | 154.12 ms |
| `ring4_cyclic` | 128 | cap (diagram_state_cap) | 1591.69 ms | 1510.04 ms | cap (dfs_cutoff) | 529.44 ms | 461.14 ms | 412.39 ms |

## 3. Bounded Development Stress Tier (`dev_stress`: 72 Roots, 6 Families × 12 Roots)

| Arm | Exact / roots | Oracle verified | Cap reasons | base_bits | query_bits | sel_bits | msgs | Σ plan ms | Σ setup ms | Σ query ms | Σ total ms [min–max] |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `boundary_auto` | 72/72 | 72/72 | - | 8,261,436 | 5,223,308 | 9,008 | 30,626 | 5172.74 | 1979.84 | 346.22 | 7535.84 [4949.51–10779.15] |
| `boundary_lru` | 60/72 | 60/60 | boundary_cap×4, selector_cap×8 | 6,503,788 | 1,730,884 | 12,336 | 25,593 | 0.00 | 1367.06 | 171.82 | 1552.80 [923.59–2189.14] |
| `boundary_nocache` | 60/72 | 60/60 | boundary_cap×4, selector_cap×8 | 6,503,788 | 0 | 12,336 | 46,989 | 0.00 | 1385.07 | 413.75 | 1808.61 [1102.86–2589.95] |
| `dfs_cover` | 24/72 | 24/24 | dfs_cutoff×46, dfs_cutoff_partial_1of5×1, dfs_cutoff_partial_2of5×1 | 0 | 0 | 0 | 0 | 0.00 | 0.00 | 979.99 | 979.99 [527.62–1203.95] |
| `direct_bag6` | 28/72 | 28/28 | bag_cap×44 | 357,140 | 0 | 0 | 8,212 | 0.00 | 21.90 | 643.29 | 665.49 [407.19–885.82] |
| `direct_bag8` | 60/72 | 60/60 | bag_cap×12 | 10,498,068 | 0 | 0 | 23,341 | 0.00 | 91.06 | 37941.01 | 38035.26 [27323.78–53232.79] |
| `lbf20m_components` | 36/72 | 36/36 | lbf20m_non_singleton_mask×36 | 3,824,976 | 0 | 0 | 14,711 | 0.00 | 413.04 | 127.79 | 536.71 [361.34–826.92] |
| `lbf20m_query_cache` | 36/72 | 36/36 | lbf20m_non_singleton_mask×36 | 3,824,976 | 805,836 | 0 | 7,685 | 0.00 | 435.58 | 97.32 | 530.60 [341.03–799.19] |
| `transfer_dp` | 12/72 | 12/12 | unsupported_topology×60 | 1,048,320 | 251,160 | 0 | 3,331 | 0.00 | 337.48 | 20.52 | 358.58 [237.04–602.59] |

| A vs B (matched exact roots) | Roots | Σ total ms A | B | A/B | Roots A faster |
|---|---:|---:|---:|---:|---:|
| `boundary_lru` vs `boundary_nocache` | 60 | 1552.80 | 1808.61 | 0.859× | 51/60 |
| `boundary_lru` vs `lbf20m_query_cache` | 24 | 968.81 | 504.27 | 1.921× | 0/24 |
| `boundary_lru` vs `lbf20m_components` | 24 | 968.81 | 509.21 | 1.903× | 0/24 |
| `boundary_lru` vs `direct_bag6` | 24 | 132.38 | 626.85 | 0.211× | 22/24 |
| `boundary_lru` vs `direct_bag8` | 48 | 1101.19 | 36984.43 | 0.030× | 44/48 |
| `boundary_lru` vs `transfer_dp` | 12 | 336.36 | 358.58 | 0.938× | 10/12 |
| `boundary_lru` vs `dfs_cover` | 12 | 24.14 | 123.41 | 0.196× | 8/12 |
| `boundary_auto` vs `boundary_lru` | 60 | 7248.47 | 1552.80 | 4.668× | 0/60 |
| `boundary_auto` vs `direct_bag8` | 60 | 5856.62 | 38035.26 | 0.154× | 35/60 |

### Per-Family Coverage & Median Total ms (`dev_stress`, 12 Independent Roots Each)

#### `block6_mixed_b1_4` (12 roots)

| Arm | Exact / roots | Oracle verified | Cap reasons | base_bits | query_bits | sel_bits | msgs | Σ plan ms | Σ setup ms | Σ query ms | Σ total ms [min–max] |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `boundary_auto` | 12/12 | 12/12 | - | 3,101,280 | 1,386,840 | 4,272 | 9,914 | 1101.69 | 462.67 | 90.53 | 1679.21 [1018.89–2197.62] |
| `boundary_lru` | 12/12 | 12/12 | - | 1,310,400 | 573,300 | 4,272 | 4,452 | 0.00 | 390.18 | 57.16 | 451.61 [267.02–583.42] |
| `boundary_nocache` | 12/12 | 12/12 | - | 1,310,400 | 0 | 4,272 | 18,472 | 0.00 | 403.37 | 237.20 | 646.37 [364.03–849.39] |
| `dfs_cover` | 0/12 | 0/0 | dfs_cutoff×12 | 0 | 0 | 0 | 0 | 0.00 | 0.00 | 0.00 | 0.00 (capped) |
| `direct_bag6` | 0/12 | 0/0 | bag_cap×12 | 0 | 0 | 0 | 0 | 0.00 | 0.00 | 0.00 | 0.00 (capped) |
| `direct_bag8` | 0/12 | 0/0 | bag_cap×12 | 0 | 0 | 0 | 0 | 0.00 | 0.00 | 0.00 | 0.00 (capped) |
| `lbf20m_components` | 0/12 | 0/0 | lbf20m_non_singleton_mask×12 | 0 | 0 | 0 | 0 | 0.00 | 0.00 | 0.00 | 0.00 (capped) |
| `lbf20m_query_cache` | 0/12 | 0/0 | lbf20m_non_singleton_mask×12 | 0 | 0 | 0 | 0 | 0.00 | 0.00 | 0.00 | 0.00 (capped) |
| `transfer_dp` | 0/12 | 0/0 | unsupported_topology×12 | 0 | 0 | 0 | 0 | 0.00 | 0.00 | 0.00 | 0.00 (capped) |

#### `block6_overlap12` (12 roots)

| Arm | Exact / roots | Oracle verified | Cap reasons | base_bits | query_bits | sel_bits | msgs | Σ plan ms | Σ setup ms | Σ query ms | Σ total ms [min–max] |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `boundary_auto` | 12/12 | 12/12 | - | 1,048,320 | 251,160 | 1,008 | 3,330 | 1007.68 | 296.73 | 21.66 | 1308.05 [892.84–2298.50] |
| `boundary_lru` | 12/12 | 12/12 | - | 1,048,320 | 251,160 | 1,008 | 3,330 | 0.00 | 311.17 | 23.55 | 336.36 [201.69–572.42] |
| `boundary_nocache` | 12/12 | 12/12 | - | 1,048,320 | 0 | 1,008 | 5,210 | 0.00 | 323.75 | 36.83 | 361.39 [225.14–640.30] |
| `dfs_cover` | 0/12 | 0/0 | dfs_cutoff×12 | 0 | 0 | 0 | 0 | 0.00 | 0.00 | 0.00 | 0.00 (capped) |
| `direct_bag6` | 0/12 | 0/0 | bag_cap×12 | 0 | 0 | 0 | 0 | 0.00 | 0.00 | 0.00 | 0.00 (capped) |
| `direct_bag8` | 12/12 | 12/12 | - | 3,670,128 | 0 | 0 | 6,664 | 0.00 | 27.17 | 12819.00 | 12845.94 [9232.26–19190.24] |
| `lbf20m_components` | 12/12 | 12/12 | - | 1,052,928 | 0 | 0 | 4,975 | 0.00 | 140.50 | 58.17 | 196.80 [134.73–344.72] |
| `lbf20m_query_cache` | 12/12 | 12/12 | - | 1,052,928 | 253,080 | 0 | 1,982 | 0.00 | 143.14 | 44.96 | 187.70 [125.22–309.94] |
| `transfer_dp` | 12/12 | 12/12 | - | 1,048,320 | 251,160 | 0 | 3,331 | 0.00 | 337.48 | 20.52 | 358.58 [237.04–602.59] |

#### `cyclic_selectors` (12 roots)

| Arm | Exact / roots | Oracle verified | Cap reasons | base_bits | query_bits | sel_bits | msgs | Σ plan ms | Σ setup ms | Σ query ms | Σ total ms [min–max] |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `boundary_auto` | 12/12 | 12/12 | - | 3,709,992 | 458,640 | 3,696 | 9,071 | 2931.55 | 551.18 | 29.68 | 3526.04 [2425.31–4993.01] |
| `boundary_lru` | 12/12 | 12/12 | - | 3,931,200 | 786,240 | 3,312 | 9,553 | 0.00 | 586.87 | 41.21 | 632.45 [370.22–870.03] |
| `boundary_nocache` | 12/12 | 12/12 | - | 3,931,200 | 0 | 3,312 | 11,353 | 0.00 | 573.64 | 60.13 | 634.87 [408.00–894.47] |
| `dfs_cover` | 0/12 | 0/0 | dfs_cutoff×12 | 0 | 0 | 0 | 0 | 0.00 | 0.00 | 0.00 | 0.00 (capped) |
| `direct_bag6` | 0/12 | 0/0 | bag_cap×12 | 0 | 0 | 0 | 0 | 0.00 | 0.00 | 0.00 | 0.00 (capped) |
| `direct_bag8` | 12/12 | 12/12 | - | 6,293,232 | 0 | 0 | 7,537 | 0.00 | 39.58 | 23461.12 | 23503.18 [17115.85–31968.44] |
| `lbf20m_components` | 12/12 | 12/12 | - | 2,763,936 | 0 | 0 | 8,935 | 0.00 | 254.55 | 60.13 | 312.41 [209.34–445.73] |
| `lbf20m_query_cache` | 12/12 | 12/12 | - | 2,763,936 | 544,572 | 0 | 5,267 | 0.00 | 274.88 | 43.69 | 316.56 [200.26–455.92] |
| `transfer_dp` | 0/12 | 0/0 | unsupported_topology×12 | 0 | 0 | 0 | 0 | 0.00 | 0.00 | 0.00 | 0.00 (capped) |

#### `hub_long_range` (12 roots)

| Arm | Exact / roots | Oracle verified | Cap reasons | base_bits | query_bits | sel_bits | msgs | Σ plan ms | Σ setup ms | Σ query ms | Σ total ms [min–max] |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `boundary_auto` | 12/12 | 12/12 | - | 329,712 | 2,775,076 | 0 | 5,801 | 68.56 | 442.66 | 169.39 | 693.04 [423.94–866.27] |
| `boundary_lru` | 12/12 | 12/12 | - | 204,000 | 107,100 | 3,312 | 6,741 | 0.00 | 66.49 | 38.69 | 108.25 [70.73–133.46] |
| `boundary_nocache` | 12/12 | 12/12 | - | 204,000 | 0 | 3,312 | 9,441 | 0.00 | 71.62 | 61.08 | 133.94 [86.61–167.07] |
| `dfs_cover` | 0/12 | 0/0 | dfs_cutoff×10, dfs_cutoff_partial_1of5×1, dfs_cutoff_partial_2of5×1 | 0 | 0 | 0 | 0 | 0.00 | 0.00 | 0.00 | 0.00 (capped) |
| `direct_bag6` | 12/12 | 12/12 | - | 329,712 | 0 | 0 | 6,313 | 0.00 | 17.36 | 581.06 | 598.31 [368.59–787.08] |
| `direct_bag8` | 12/12 | 12/12 | - | 329,712 | 0 | 0 | 6,313 | 0.00 | 16.83 | 591.60 | 609.21 [352.93–792.33] |
| `lbf20m_components` | 0/12 | 0/0 | lbf20m_non_singleton_mask×12 | 0 | 0 | 0 | 0 | 0.00 | 0.00 | 0.00 | 0.00 (capped) |
| `lbf20m_query_cache` | 0/12 | 0/0 | lbf20m_non_singleton_mask×12 | 0 | 0 | 0 | 0 | 0.00 | 0.00 | 0.00 | 0.00 (capped) |
| `transfer_dp` | 0/12 | 0/0 | unsupported_topology×12 | 0 | 0 | 0 | 0 | 0.00 | 0.00 | 0.00 | 0.00 (capped) |

#### `random_nonfunc_unsat` (12 roots)

| Arm | Exact / roots | Oracle verified | Cap reasons | base_bits | query_bits | sel_bits | msgs | Σ plan ms | Σ setup ms | Σ query ms | Σ total ms [min–max] |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `boundary_auto` | 12/12 | 12/12 | - | 6,356 | 40,928 | 0 | 1,206 | 12.51 | 18.25 | 10.78 | 42.12 [22.27–54.61] |
| `boundary_lru` | 12/12 | 12/12 | - | 9,868 | 13,084 | 432 | 1,517 | 0.00 | 12.35 | 11.20 | 24.14 [13.94–29.82] |
| `boundary_nocache` | 12/12 | 12/12 | - | 9,868 | 0 | 432 | 2,513 | 0.00 | 12.70 | 18.51 | 32.04 [19.08–38.73] |
| `dfs_cover` | 12/12 | 12/12 | - | 0 | 0 | 0 | 0 | 0.00 | 0.00 | 123.41 | 123.41 [67.27–149.72] |
| `direct_bag6` | 12/12 | 12/12 | - | 9,684 | 0 | 0 | 1,451 | 0.00 | 3.50 | 24.65 | 28.54 [15.43–35.93] |
| `direct_bag8` | 12/12 | 12/12 | - | 9,684 | 0 | 0 | 1,451 | 0.00 | 3.45 | 22.61 | 26.09 [14.64–35.98] |
| `lbf20m_components` | 0/12 | 0/0 | lbf20m_non_singleton_mask×12 | 0 | 0 | 0 | 0 | 0.00 | 0.00 | 0.00 | 0.00 (capped) |
| `lbf20m_query_cache` | 0/12 | 0/0 | lbf20m_non_singleton_mask×12 | 0 | 0 | 0 | 0 | 0.00 | 0.00 | 0.00 | 0.00 (capped) |
| `transfer_dp` | 0/12 | 0/0 | unsupported_topology×12 | 0 | 0 | 0 | 0 | 0.00 | 0.00 | 0.00 | 0.00 (capped) |

#### `wide_adversarial` (12 roots)

| Arm | Exact / roots | Oracle verified | Cap reasons | base_bits | query_bits | sel_bits | msgs | Σ plan ms | Σ setup ms | Σ query ms | Σ total ms [min–max] |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `boundary_auto` | 12/12 | 12/12 | - | 65,776 | 310,664 | 32 | 1,304 | 50.74 | 208.34 | 24.18 | 287.37 [166.26–369.14] |
| `boundary_lru` | 0/12 | 0/0 | boundary_cap×4, selector_cap×8 | 0 | 0 | 0 | 0 | 0.00 | 0.00 | 0.00 | 0.00 (capped) |
| `boundary_nocache` | 0/12 | 0/0 | boundary_cap×4, selector_cap×8 | 0 | 0 | 0 | 0 | 0.00 | 0.00 | 0.00 | 0.00 (capped) |
| `dfs_cover` | 12/12 | 12/12 | - | 0 | 0 | 0 | 0 | 0.00 | 0.00 | 856.58 | 856.58 [460.35–1054.23] |
| `direct_bag6` | 4/12 | 4/4 | bag_cap×8 | 17,744 | 0 | 0 | 448 | 0.00 | 1.04 | 37.57 | 38.64 [23.17–62.81] |
| `direct_bag8` | 12/12 | 12/12 | - | 195,312 | 0 | 0 | 1,376 | 0.00 | 4.02 | 1046.68 | 1050.84 [608.10–1245.79] |
| `lbf20m_components` | 12/12 | 12/12 | - | 8,112 | 0 | 0 | 801 | 0.00 | 17.99 | 9.49 | 27.50 [17.28–36.46] |
| `lbf20m_query_cache` | 12/12 | 12/12 | - | 8,112 | 8,184 | 0 | 436 | 0.00 | 17.55 | 8.67 | 26.33 [15.54–33.34] |
| `transfer_dp` | 0/12 | 0/0 | unsupported_topology×12 | 0 | 0 | 0 | 0 | 0.00 | 0.00 | 0.00 | 0.00 (capped) |

## 4. Archived LBF-20M Regression Cohort (`retro_20m`: 62 Roots, 342 Queries)

Pinned archive SHA-256 `19cc7913b23d298f37dd6f439659a513e6b22fe16679ff49954b7cd336455b9f`. Separate regression cohort (not fresh generalization).

| Arm | Exact / roots | Oracle verified | Cap reasons | base_bits | query_bits | sel_bits | msgs | Σ plan ms | Σ setup ms | Σ query ms | Σ total ms [min–max] |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `boundary_auto` | 62/62 | 62/62 | - | 3,791,276 | 2,332,892 | 2,952 | 13,696 | 1931.72 | 1639.64 | 81.79 | 3617.04 [2804.12–6566.89] |
| `boundary_lru` | 62/62 | 62/62 | - | 3,520,412 | 2,287,480 | 2,952 | 13,837 | 0.00 | 1735.06 | 81.97 | 1813.64 [1309.68–3249.28] |
| `boundary_nocache` | 62/62 | 62/62 | - | 3,520,412 | 0 | 2,952 | 48,936 | 0.00 | 1726.60 | 256.01 | 1975.32 [1444.43–3555.37] |
| `direct_bag6` | 0/62 | 0/0 | bag_cap×62 | 0 | 0 | 0 | 0 | 0.00 | 0.00 | 0.00 | 0.00 (capped) |
| `direct_bag8` | 43/62 | 43/43 | bag_cap×19 | 8,448,396 | 0 | 0 | 10,727 | 0.00 | 39.30 | 26728.21 | 26764.21 [22973.35–47235.86] |
| `lbf20m_components` | 62/62 | 62/62 | - | 3,346,724 | 0 | 0 | 11,667 | 0.00 | 597.46 | 51.46 | 647.51 [483.87–1186.91] |
| `lbf20m_query_cache` | 62/62 | 62/62 | - | 3,346,724 | 1,887,256 | 0 | 6,583 | 0.00 | 415.71 | 47.46 | 462.03 [318.89–820.13] |

| A vs B (matched exact roots) | Roots | Σ total ms A | B | A/B | Roots A faster |
|---|---:|---:|---:|---:|---:|
| `boundary_lru` vs `boundary_nocache` | 62 | 1813.64 | 1975.32 | 0.918× | 41/62 |
| `boundary_lru` vs `lbf20m_query_cache` | 62 | 1813.64 | 462.03 | 3.925× | 0/62 |
| `boundary_lru` vs `lbf20m_components` | 62 | 1813.64 | 647.51 | 2.801× | 4/62 |
| `boundary_lru` vs `direct_bag8` | 43 | 1214.99 | 26764.21 | 0.045× | 43/43 |
| `boundary_auto` vs `boundary_lru` | 62 | 3617.04 | 1813.64 | 1.994× | 5/62 |
| `boundary_auto` vs `direct_bag8` | 43 | 2511.62 | 26764.21 | 0.094× | 42/43 |

## 5. Query-Stream LRU & Adversarial Evidence Shift (`query_streams`: L = 1, 8, 64, 256)

Immutable component base cache separated from bounded per-component query LRU (`lru_max ∈ {0, 16, 64, 256}`).

| Stream mode | Length L | Config | Hits | Misses | Hit rate | Evictions | Messages | Query bag bits | Σ query ms | Σ total ms |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `locality` | 1 | `boundary_nocache` | 0 | 72 | 0.0% | 0 | 1,420 | 0 | 7.64 | 197.15 |
| `locality` | 1 | `boundary_lru16` | 52 | 20 | 72.2% | 0 | 1,140 | 65,520 | 4.25 | 195.96 |
| `locality` | 1 | `boundary_lru64` | 52 | 20 | 72.2% | 0 | 1,140 | 65,520 | 4.42 | 184.94 |
| `locality` | 1 | `boundary_lru256` | 52 | 20 | 72.2% | 0 | 1,140 | 65,520 | 4.07 | 189.89 |
| `locality` | 8 | `boundary_nocache` | 0 | 564 | 0.0% | 0 | 4,470 | 0 | 47.98 | 232.22 |
| `locality` | 8 | `boundary_lru16` | 492 | 72 | 87.2% | 0 | 1,800 | 234,780 | 18.57 | 197.86 |
| `locality` | 8 | `boundary_lru64` | 492 | 72 | 87.2% | 0 | 1,800 | 234,780 | 17.32 | 204.34 |
| `locality` | 8 | `boundary_lru256` | 492 | 72 | 87.2% | 0 | 1,800 | 234,780 | 19.19 | 192.56 |
| `locality` | 64 | `boundary_nocache` | 0 | 4,608 | 0.0% | 0 | 29,560 | 0 | 312.98 | 500.12 |
| `locality` | 64 | `boundary_lru16` | 4,528 | 80 | 98.3% | 0 | 4,770 | 256,620 | 54.05 | 256.30 |
| `locality` | 64 | `boundary_lru64` | 4,528 | 80 | 98.3% | 0 | 4,770 | 256,620 | 56.32 | 247.16 |
| `locality` | 64 | `boundary_lru256` | 4,528 | 80 | 98.3% | 0 | 4,770 | 256,620 | 55.69 | 250.65 |
| `locality` | 256 | `boundary_nocache` | 0 | 18,660 | 0.0% | 0 | 116,300 | 0 | 1267.30 | 1461.04 |
| `locality` | 256 | `boundary_lru16` | 18,580 | 80 | 99.6% | 0 | 14,910 | 256,620 | 196.36 | 395.56 |
| `locality` | 256 | `boundary_lru64` | 18,580 | 80 | 99.6% | 0 | 14,910 | 256,620 | 185.20 | 386.90 |
| `locality` | 256 | `boundary_lru256` | 18,580 | 80 | 99.6% | 0 | 14,910 | 256,620 | 183.07 | 369.07 |
| `adversarial_shift` | 1 | `boundary_nocache` | 0 | 124 | 0.0% | 0 | 1,784 | 0 | 12.13 | 213.37 |
| `adversarial_shift` | 1 | `boundary_lru16` | 90 | 34 | 72.6% | 0 | 1,241 | 120,120 | 7.64 | 191.56 |
| `adversarial_shift` | 1 | `boundary_lru64` | 90 | 34 | 72.6% | 0 | 1,241 | 120,120 | 7.45 | 202.88 |
| `adversarial_shift` | 1 | `boundary_lru256` | 90 | 34 | 72.6% | 0 | 1,241 | 120,120 | 9.44 | 201.16 |
| `adversarial_shift` | 8 | `boundary_nocache` | 0 | 924 | 0.0% | 0 | 8,190 | 0 | 111.50 | 290.69 |
| `adversarial_shift` | 8 | `boundary_lru16` | 662 | 262 | 71.6% | 4 | 3,425 | 1,064,700 | 57.36 | 252.90 |
| `adversarial_shift` | 8 | `boundary_lru64` | 662 | 262 | 71.6% | 0 | 3,425 | 1,086,540 | 61.37 | 241.48 |
| `adversarial_shift` | 8 | `boundary_lru256` | 662 | 262 | 71.6% | 0 | 3,425 | 1,086,540 | 57.26 | 241.84 |
| `adversarial_shift` | 64 | `boundary_nocache` | 0 | 7,640 | 0.0% | 0 | 65,754 | 0 | 782.59 | 980.86 |
| `adversarial_shift` | 64 | `boundary_lru16` | 5,518 | 2,122 | 72.2% | 1,642 | 22,050 | 2,205,840 | 401.25 | 584.62 |
| `adversarial_shift` | 64 | `boundary_lru64` | 5,568 | 2,072 | 72.9% | 424 | 21,600 | 7,436,520 | 416.75 | 603.94 |
| `adversarial_shift` | 64 | `boundary_lru256` | 5,580 | 2,060 | 73.0% | 0 | 21,510 | 9,118,200 | 392.78 | 578.83 |
| `adversarial_shift` | 256 | `boundary_nocache` | 0 | 30,684 | 0.0% | 0 | 273,886 | 0 | 2896.38 | 3087.62 |
| `adversarial_shift` | 256 | `boundary_lru16` | 22,158 | 8,526 | 72.2% | 8,046 | 88,863 | 2,347,800 | 1348.83 | 1541.82 |
| `adversarial_shift` | 256 | `boundary_lru64` | 22,682 | 8,002 | 73.9% | 6,082 | 83,903 | 9,363,900 | 1216.78 | 1397.92 |
| `adversarial_shift` | 256 | `boundary_lru256` | 24,140 | 6,544 | 78.7% | 352 | 71,393 | 28,626,780 | 1103.82 | 1302.03 |

## 6. Graph-Only Automatic Cutset Discovery (`auto_cutset_discovery`: Zero Supplied Cutsets)

All planning time is charged explicitly into total time. `auto_adaptive` evaluates `direct_empty_cut` ($C=\emptyset$) alongside degree, min-fill, and profile-greedy candidates using the registered structural cost objective.

| Source cohort | Planner | Solved / roots | Capped | Direct $C=\emptyset$ chosen | Σ plan ms | Σ exec ms | Σ total ms (solved) |
|---|---|---:|---:|---:|---:|---:|---:|
| `dev_stress` | `auto_degree` | 72/72 | 0 | 0 | 790.37 | 2940.39 | 3810.74 |
| `dev_stress` | `auto_minfill` | 72/72 | 0 | 0 | 2441.86 | 2920.70 | 5479.05 |
| `dev_stress` | `auto_profile_greedy` | 68/72 | 4 | 0 | 3631.39 | 2642.38 | 5413.93 |
| `dev_stress` | `auto_adaptive` | 72/72 | 0 | 28 | 6848.56 | 2849.56 | 9892.55 |
| `retro_20m` | `auto_degree` | 59/62 | 3 | 0 | 441.55 | 2736.47 | 3207.79 |
| `retro_20m` | `auto_minfill` | 62/62 | 0 | 0 | 1307.02 | 2924.60 | 4302.44 |
| `retro_20m` | `auto_profile_greedy` | 62/62 | 0 | 0 | 1352.77 | 2744.13 | 4145.01 |
| `retro_20m` | `auto_adaptive` | 62/62 | 0 | 0 | 3170.04 | 2803.05 | 6035.92 |

## 7. Honest Findings, Negative Results & Scope Limits

1. **Where boundary-factor inference wins decisively (`scale_extrapolation` up to `k=128`):** Pinned LBF-20M (`lbf20m_components` / `lbf20m_query_cache`) hits `diagram_state_cap` (4,096 states) on `26/36` scaling roots (`10/36` exact: every `k >= 16`, plus `ring4_cyclic k=8`), `direct_bag6` hits `bag_cap` on every 6-variable residual block (`12/36` exact), `dfs_cover` hits `dfs_cutoff` on `34/36` roots (`2/36` exact across all 5 repeats), and `direct_bag8` hits `wall_cap` on `4/36` roots at `k=64/128` (`32/36` exact, `20,849.54 ms`). `boundary_lru` solves **36/36** roots up to `k=128` selectors (768–896 variables) in `2,839.06 ms` (`0.091×` of `direct_bag8` on 32 matched roots, `32/32` faster; `0.897×` of specialized `transfer_dp`, `20/36` faster) while remaining general on cyclic/hub/mixed graphs where `transfer_dp` abstains with `unsupported_topology` (`60/72` `dev_stress` roots).
2. **Honest negative finding on small retrospective cutsets (`retro_20m` and small `dev_stress`):** On the 62 archived 20M roots (where cutsets are small and prefix diagrams fit well under 4,096 states), pinned `lbf20m_query_cache` (`462.03 ms`) and `lbf20m_components` (`647.51 ms`) are `2.8×–3.9×` faster than `boundary_lru` (`1,813.64 ms`), and similarly faster on the 24 matched `dev_stress` roots (`block6_overlap12` + `cyclic_selectors` at `k=6`: `504.27` vs `968.81 ms`). Boundary-factor inference only outperforms 20M once global prefix products explode (`k >= 16` or rings `k >= 8`) or non-singleton arbitrary evidence masks are required (`lbf20m_*` rejects `36/72` `dev_stress` roots with `lbf20m_non_singleton_mask`).
3. **Supplied vs. discovered cutsets on wide adversarial cases (`wide_adversarial`):** Under the adversarial supplied cutsets ($K_7$ selector cliques and 5-selector boundaries), `boundary_lru`/`boundary_nocache` explicitly cap (`0/12`: `selector_cap×8`, `boundary_cap×4`) and `direct_bag6` caps on all $K_7$ roots (`4/12`). Wider `direct_bag8` solves `12/12` (`1,050.84 ms`), while graph-only `boundary_auto` automatically discovers valid smaller cutsets (e.g., cutting 1 vertex from $K_7$ to leave a width-6 residual) and solves all `12/12` roots in `287.37 ms` (including planning).
4. **Bounded query LRU vs. eviction thrashing (`query_streams`):** Under `locality` (`L=256`), `boundary_lru16/64/256` reach a `99.6%` hit rate with `0` evictions, cutting query time from `1,267.30 ms` (`boundary_nocache`) to `183–196 ms` (`~6.5×` faster). Under `adversarial_shift` (`L=256`), `boundary_lru16` incurs `8,046` evictions yet still achieves a `72.2%` intra-query signature-reuse hit rate (`1,348.83` vs `2,896.38 ms`), while scaling the bound from `lru16` to `lru256` expands nominal `query_bag_bits` `12.2×` (`2.35M → 28.63M`) for only an `18.2%` further query-time reduction (`1,348.83 → 1,103.82 ms`).
5. **Planning overhead (`auto_cutset_discovery`):** Automatic graph-only discovery eliminates supplied cutsets (`auto_adaptive` solves `72/72` `dev_stress` — choosing `direct_empty_cut` on `28` low-width roots — and `62/62` `retro_20m`, vs. `auto_degree` `59/62` on `retro_20m` and `auto_profile_greedy` `68/72` on `dev_stress`), but planning adds `5.17 s` on `dev_stress` and `1.93 s` on `retro_20m` (total `4.67×` and `1.99×` of supplied-cutset `boundary_lru`, though still `0.154×` and `0.094×` of `direct_bag8` on matched roots).
6. **Scope limits:** All benchmarks are synthetic finite-domain ($D=4$) CSPs in development scope; no training or neural routing was run (`new_training_fits = 0`), and narrow scaling families do not imply polynomial complexity on arbitrary unbounded-treewidth graphs.

## 8. Receipts & Reproducibility Artifacts

- Aggregated JSON: `research/lite_braille_fresco/results/lbf20n/campaign_summary.json`
- Per-root 5-repetition timing CSV: `research/lite_braille_fresco/results/lbf20n/row_timings.csv`
- Query-stream LRU CSV: `research/lite_braille_fresco/results/lbf20n/query_streams.csv`
- Auto-planner CSV: `research/lite_braille_fresco/results/lbf20n/auto_planners.csv`
- Lean 4.19.0 proof log: `research/lite_braille_fresco/results/lbf20n/theory.log`
- Unchanged Stage B pilot digest: `research/lite_braille_fresco/results/lbf20n/pilot_summary_digest.json`
- File SHA-256 manifest: `research/lite_braille_fresco/results/lbf20n/SHA256SUMS.txt`
