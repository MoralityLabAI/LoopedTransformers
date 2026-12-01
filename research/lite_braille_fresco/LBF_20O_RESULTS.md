# LBF-20O Results: Incremental Exact Boundary Inference & Adaptive Computation Routing

Built on Stage A hardened LBF-20N (`ab4a873fc8c5857e4ec28ba2e9f7412f67192ff4`, PR #443 `11/11` CI green). Frozen pre-evaluation registration at commit `256727a6edb09aa246014592f7dea7594f5289b2` (`LBF_20O_REGISTRATION.md`). Development-only, CPU-only, single-worker standard-library evaluation (`new_training_fits = 0`, zero GPU, zero paid model calls).

## 1. Stage F Promotion Gate Verdict

| Gate | Requirement | Measured Result | Verdict |
|---|---|---|---|
| **Gate 1: Correctness & Witnesses** | 0 semantic mismatches; valid witnesses | `0` mismatches across `2,400` incremental audit steps, `48` fresh stream tasks, `134` auto-routing roots, and `170` 20N regression roots (`158/170` exact); 100% validated witnesses | **PASS** |
| **Gate 2: Localized Message Reduction** | `>= 50%` fewer recomputed messages on fresh localized streams (`chain6_local`, `L >= 64`) | **`97.30%`** reduction vs `lbf20n_lru` (`10,506` vs `388,690`) and **`97.97%`** vs `lbf20n_full` | **PASS** |
| **Gate 3: End-to-End Query-Time Improvement** | Meaningful query & total-time improvement after charging all overhead (`chain6_local`, `L >= 64`) | Query time **`0.070×`** (`865.22` vs `12344.22` ms); total time **`0.352×`** (`6489.16` vs `18410.02` ms; `0.328×` vs `transfer_dp`) | **PASS** |
| **Gate 4: Staged Dispatch Planning** | Reduce automatic planning cost while preserving coverage (`134` roots: `dev_stress` + `retro_20m`) | Planning cut **`7.39×`** (`4016.70` vs `29701.86` ms); coverage **`134/134`** vs `134/134` | **PASS** |
| **Gate 5: Resource & Scope Guardrails** | CPU-only, 1 worker, OS 6 GiB cap, 0 training, 0 paid calls | Win32 Job Object `6 GiB` cap **enforced**; peak RSS **`331.85–347.73 MiB`** (`<6%` of cap); `new_training_fits = 0` | **PASS** |

## 2. Custody, Formal Proofs & Execution Record

- **Stage A hardening (PR #443, `ab4a873fc8c5857e4ec28ba2e9f7412f67192ff4`):** Reproduced `crossing_ternary` defect (`(1, 1, 3)` vs exhaustive `(1, 1, 1)` on `{0: 1, 1: 1}`), generalized boundary construction, crossing-hyperfactor conditioning, extended cache keys `(sig, cond_masks)`, automatic cutset planning, and exact once-per-factor accounting (`verify_factor_accounting`). PR #443 re-qualified `11/11` CI checks green.
- **Lean `4.19.0` formalization (`lean/LBF20Incremental.lean`, `--threads=1`, exit `0`, zero warnings):** All **13 / 13** declarations report `does not depend on any axioms` (`results/lbf20o/theory.log`), proving `complete_factor_accounting`, `cache_key_conditioned_equality`, `directed_separator_message_exact`, `dependency_local_message_replacement`, `sound_reuse_unchanged_inputs`, `exact_retraction_and_replacement`, `transactional_cap_abstention`, `global_witness_reconstruction`, plus kernel-checked `rfl` finite replays (`crossing_mask_value`, `replay_crossing_sat_witness`, `replay_crossing_rejects_wrong_val`, `replay_unsat_contradiction`, `replay_retraction_recovery`). Abstract Lean proofs remain distinct from finite Python verification below.
- **5 sequential cold repetitions:** Completed `5/5` (exit `0`, `corpus_sha256` = `47650f1e1b27af67e779d0b03cfd912bf1a150a0e63e4ffd1ad6e0366465e677`; wall median **1164.11 s**, range `1075.17–1356.38 s`; peak RSS median **340.01 MiB**, range `331.85–347.73 MiB`). Pre-evaluation attempt-0 (`b8922988`) stalled in unbatched brute-block oracle evaluation and is preserved as incomplete in the external receipt archive. `18` borderline `wall_cap` rows across 5 repeats are explicitly logged in `campaign_summary.json`.
- **Exhaustive incremental audit (every repetition):** `48` random tiny systems (with binary + crossing ternary factors) × `25`-step mutation streams = `2,400` incremental checks, `8` crossing-ternary checks, `1` transactional rollback check, `2` transactional invalidation checks, **`0` mismatches**. Fresh oracle coverage: **`46/48` tasks independently verified** (`2` `high_width_distractor` tasks marked `unverified_oracle_cap` rather than counted as oracle-verified).

## 3. Fresh Stress Streams Overall (`48` Tasks: `k = 16..128`, `L = 1..1024`)

| Arm | Exact / tasks | Oracle ver. | Cap reasons | Changed fac. | Recomp. msgs | Mean/Max rad | Cache KiB | Σ setup ms | Σ TTFA ms | Σ query ms | Σ total ms |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dfs_cover` | 0/48 | 0/0 | dfs_cutoff×48 | 0 | 0 | 0.00/0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.00 |
| `direct_bag6` | 8/48 | 8/8 | bag_cap×38, wall_cap_partial_4of5×2 | 0 | 311,342 | 0.00/0 | 177.2 | 1832.52 | 3052.76 | 7793.66 | 10378.78 |
| `direct_bag8` | 25/48 | 23/25 | wall_cap×12, wall_cap_partial_1of5×4, wall_cap_partial_2of5×1, wall_cap_partial_3of5×4, wall_cap_partial_4of5×2 | 0 | 1,054,170 | 0.00/0 | 1977.7 | 13848.51 | 37236.70 | 51321.28 | 67567.14 |
| `inc_boundary_cache` | 46/48 | 46/46 | selector_cap×2 | 19,719 | 83,046 | 1.88/54 | 9020.2 | 21887.68 | 22172.21 | 12408.70 | 36167.42 |
| `inc_direct_msg` | 44/48 | 44/44 | selector_cap×2, wall_cap×1, wall_cap_partial_3of5×1 | 15,172 | 72,022 | 1.93/54 | 4420.8 | 21187.69 | 21624.50 | 42136.73 | 65560.62 |
| `lbf20m_components` | 0/48 | 0/0 | diagram_state_cap×32, lbf20m_non_singleton_mask×12, lbf20m_nonbinary_factor×4 | 0 | 0 | 0.00/0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.00 |
| `lbf20m_query_cache` | 0/48 | 0/0 | diagram_state_cap×32, lbf20m_non_singleton_mask×12, lbf20m_nonbinary_factor×4 | 0 | 0 | 0.00/0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.00 |
| `lbf20n_full` | 43/48 | 43/43 | selector_cap×2, wall_cap×1, wall_cap_partial_2of5×1, wall_cap_partial_4of5×1 | 0 | 1,439,764 | 0.00/0 | 3919.4 | 18897.18 | 19142.04 | 54121.94 | 76788.32 |
| `lbf20n_lru` | 44/48 | 44/44 | selector_cap×2, wall_cap_partial_4of5×2 | 0 | 935,710 | 0.00/0 | 7182.0 | 20150.66 | 20439.25 | 41222.57 | 65299.38 |
| `staged_dispatch_fixed` | 48/48 | 46/48 | - | 19,719 | 110,854 | 1.80/54 | 9025.4 | 23709.12 | 25000.07 | 13614.97 | 39719.25 |
| `transfer_dp` | 42/48 | 42/42 | unsupported_topology×6 | 0 | 1,372,349 | 0.00/0 | 8912.8 | 20982.80 | 21259.56 | 53614.05 | 78089.39 |

| A vs B (matched exact tasks) | Tasks | Query ms A / B (ratio) | Total ms A / B (ratio) | Msgs A / B (% saved) | A faster total |
|---|---:|---:|---:|---:|---:|
| `inc_boundary_cache` vs `lbf20n_lru` | 44 | 10544.87 / 41222.57 (0.256×) | 32338.20 / 65299.38 (0.495×) | 74,460 / 935,710 (92.0%) | 42/44 |
| `inc_boundary_cache` vs `lbf20n_full` | 43 | 10359.88 / 54121.94 (0.191×) | 30608.08 / 76788.32 (0.399×) | 71,210 / 1,439,764 (95.0%) | 39/43 |
| `inc_boundary_cache` vs `inc_direct_msg` | 44 | 7200.07 / 42136.73 (0.171×) | 29945.64 / 65560.62 (0.457×) | 72,022 / 72,022 (0.0%) | 41/44 |
| `inc_boundary_cache` vs `transfer_dp` | 42 | 11416.42 / 53614.05 (0.213×) | 34605.14 / 78089.39 (0.443×) | 81,153 / 1,372,349 (94.1%) | 34/42 |
| `inc_boundary_cache` vs `direct_bag6` | 8 | 1333.07 / 7793.66 (0.171×) | 3113.56 / 10378.78 (0.300×) | 11,939 / 311,342 (96.2%) | 8/8 |
| `inc_boundary_cache` vs `direct_bag8` | 23 | 1980.91 / 50106.14 (0.040×) | 9806.50 / 66228.37 (0.148×) | 24,887 / 1,027,306 (97.6%) | 23/23 |
| `staged_dispatch_fixed` vs `lbf20n_lru` | 44 | 9961.15 / 41222.57 (0.242×) | 33368.83 / 65299.38 (0.511×) | 75,404 / 935,710 (91.9%) | 38/44 |
| `staged_dispatch_fixed` vs `inc_boundary_cache` | 46 | 12397.88 / 12408.70 (0.999×) | 38180.25 / 36167.42 (1.056×) | 83,990 / 83,046 (-1.1%) | 18/46 |

## 4. Localized Evidence Streams (`chain6_local`, `L >= 64`: Promotion Gate Slice)

| Arm | Exact / tasks | Oracle ver. | Cap reasons | Changed fac. | Recomp. msgs | Mean/Max rad | Cache KiB | Σ setup ms | Σ TTFA ms | Σ query ms | Σ total ms |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dfs_cover` | 0/12 | 0/0 | dfs_cutoff×12 | 0 | 0 | 0.00/0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.00 |
| `direct_bag6` | 0/12 | 0/0 | bag_cap×12 | 0 | 0 | 0.00/0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.00 |
| `direct_bag8` | 6/12 | 6/6 | wall_cap×4, wall_cap_partial_3of5×2 | 0 | 520,372 | 0.00/0 | 469.6 | 1551.84 | 9055.41 | 23235.14 | 25587.21 |
| `inc_boundary_cache` | 12/12 | 12/12 | - | 6,096 | 13,440 | 0.62/1 | 1255.3 | 6005.66 | 6083.34 | 1015.02 | 7821.61 |
| `inc_direct_msg` | 12/12 | 12/12 | - | 6,096 | 13,440 | 0.62/1 | 967.3 | 5943.22 | 6031.32 | 14895.16 | 21513.70 |
| `lbf20m_components` | 0/12 | 0/0 | diagram_state_cap×12 | 0 | 0 | 0.00/0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.00 |
| `lbf20m_query_cache` | 0/12 | 0/0 | diagram_state_cap×12 | 0 | 0 | 0.00/0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.00 |
| `lbf20n_full` | 11/12 | 11/11 | wall_cap_partial_2of5×1 | 0 | 517,930 | 0.00/0 | 790.3 | 4951.63 | 4987.00 | 16134.30 | 21996.15 |
| `lbf20n_lru` | 11/12 | 11/11 | wall_cap_partial_4of5×1 | 0 | 388,690 | 0.00/0 | 1054.2 | 5194.39 | 5242.77 | 12344.22 | 18410.02 |
| `staged_dispatch_fixed` | 12/12 | 12/12 | - | 6,096 | 13,440 | 0.62/1 | 1255.3 | 6515.74 | 6600.44 | 1106.12 | 8419.86 |
| `transfer_dp` | 12/12 | 12/12 | - | 0 | 651,432 | 0.00/0 | 1247.7 | 6075.66 | 6116.10 | 16692.86 | 23836.43 |

| A vs B (matched exact tasks) | Tasks | Query ms A / B (ratio) | Total ms A / B (ratio) | Msgs A / B (% saved) | A faster total |
|---|---:|---:|---:|---:|---:|
| `inc_boundary_cache` vs `lbf20n_lru` | 11 | 865.22 / 12344.22 (0.070×) | 6489.16 / 18410.02 (0.352×) | 10,506 / 388,690 (97.3%) | 11/11 |
| `inc_boundary_cache` vs `lbf20n_full` | 11 | 865.22 / 16134.30 (0.054×) | 6489.16 / 21996.15 (0.295×) | 10,506 / 517,930 (98.0%) | 11/11 |
| `inc_boundary_cache` vs `inc_direct_msg` | 12 | 1015.02 / 14895.16 (0.068×) | 7821.61 / 21513.70 (0.364×) | 13,440 / 13,440 (0.0%) | 12/12 |
| `inc_boundary_cache` vs `transfer_dp` | 12 | 1015.02 / 16692.86 (0.061×) | 7821.61 / 23836.43 (0.328×) | 13,440 / 651,432 (97.9%) | 12/12 |
| `inc_boundary_cache` vs `direct_bag8` | 6 | 407.65 / 23235.14 (0.018×) | 2180.39 / 25587.21 (0.085×) | 4,092 / 520,372 (99.2%) | 6/6 |
| `staged_dispatch_fixed` vs `lbf20n_lru` | 11 | 903.50 / 12344.22 (0.073×) | 6552.53 / 18410.02 (0.356×) | 10,506 / 388,690 (97.3%) | 11/11 |
| `staged_dispatch_fixed` vs `inc_boundary_cache` | 12 | 1106.12 / 1015.02 (1.090×) | 8419.86 / 7821.61 (1.076×) | 13,440 / 13,440 (0.0%) | 5/12 |

### Detailed Timing Breakdown of `inc_boundary_cache` vs `lbf20n_lru` on `chain6_local` (`L = 1, 8, 64, 256, 1024`)

| Task (`k`, `L`) | `inc_boundary_cache` setup / ev / prop / sup / wit / total ms | `inc` msgs (rad) | `lbf20n_lru` setup / query / total ms | `20N` msgs | Msg saved | Total speedup |
|---|---:|---:|---:|---:|---:|---:|
| `k=16, L=1` | 92.6 / 0.0 / 0.0 / 0.0 / 1.0 / **95.0** | 0 (0.00/0) | 93.5 / 0.9 / **95.9** | 60 | 100.0% | 1.01× |
| `k=16, L=8` | 195.7 / 12.1 / 0.7 / 0.5 / 14.0 / **213.0** | 17 (0.50/1) | 183.0 / 18.4 / **222.2** | 570 | 97.0% | 1.04× |
| `k=16, L=64` | 186.3 / 27.7 / 2.7 / 2.2 / 9.8 / **264.4** | 144 (0.55/1) | 119.2 / 106.8 / **279.5** | 2,550 | 94.4% | 1.06× |
| `k=16, L=256` | 127.4 / 31.0 / 6.1 / 6.4 / 9.9 / **199.5** | 568 (0.54/1) | 159.6 / 282.2 / **499.5** | 8,310 | 93.2% | 2.50× |
| `k=16, L=1024` | 164.0 / 57.7 / 37.6 / 35.1 / 14.0 / **336.9** | 2,304 (0.55/1) | 180.6 / 1088.1 / **1289.6** | 31,350 | 92.7% | 3.83× |
| `k=32, L=1` | 232.8 / 0.0 / 0.0 / 0.0 / 3.0 / **235.9** | 0 (0.00/0) | 272.6 / 1.7 / **280.5** | 124 | 100.0% | 1.19× |
| `k=32, L=8` | 284.9 / 8.0 / 0.6 / 0.5 / 16.5 / **309.4** | 28 (0.75/1) | 249.1 / 30.2 / **312.5** | 1,082 | 97.4% | 1.01× |
| `k=32, L=64` | 242.5 / 52.7 / 5.0 / 4.4 / 32.9 / **326.0** | 195 (0.72/1) | 294.2 / 191.8 / **535.5** | 4,886 | 96.0% | 1.64× |
| `k=32, L=256` | 307.2 / 43.1 / 14.0 / 15.1 / 30.5 / **411.1** | 752 (0.72/1) | 284.8 / 567.0 / **929.2** | 16,790 | 95.5% | 2.26× |
| `k=32, L=1024` | 266.6 / 55.9 / 42.4 / 50.8 / 35.3 / **450.6** | 2,979 (0.72/1) | 269.1 / 2017.2 / **2275.0** | 64,406 | 95.4% | 5.05× |
| `k=64, L=1` | 522.9 / 0.0 / 0.0 / 0.0 / 7.5 / **530.7** | 0 (0.00/0) | 556.2 / 6.4 / **574.8** | 252 | 100.0% | 1.08× |
| `k=64, L=8` | 545.7 / 15.9 / 1.1 / 0.7 / 57.9 / **654.8** | 20 (0.62/1) | 469.3 / 39.3 / **573.5** | 2,086 | 99.0% | 0.88× |
| `k=64, L=64` | 528.6 / 48.6 / 5.3 / 3.8 / 64.1 / **642.5** | 129 (0.47/1) | 545.9 / 277.8 / **922.4** | 9,558 | 98.7% | 1.44× |
| `k=64, L=256` | 467.0 / 31.9 / 12.0 / 9.6 / 49.5 / **623.0** | 508 (0.46/1) | 564.6 / 1050.0 / **1702.7** | 33,750 | 98.5% | 2.73× |
| `k=64, L=1024` | 490.6 / 52.9 / 34.8 / 36.3 / 66.0 / **757.5** | 2,025 (0.46/1) | 517.1 / 4055.4 / **4668.9** | 130,518 | 98.4% | 6.16× |
| `k=128, L=1` | 1063.0 / 0.0 / 0.0 / 0.0 / 11.2 / **1074.4** | 0 (0.00/0) | 901.8 / 9.2 / **927.2** | 508 | 100.0% | 0.86× |
| `k=128, L=8` | 890.0 / 10.2 / 0.9 / 0.6 / 79.9 / **982.2** | 19 (0.75/1) | 1177.4 / 99.6 / **1448.9** | 4,154 | 99.5% | 1.48× |
| `k=128, L=64` | 1060.4 / 42.1 / 5.2 / 4.3 / 112.1 / **1216.6** | 174 (0.75/1) | 1092.5 / 567.1 / **1791.7** | 18,902 | 99.1% | 1.47× |
| `k=128, L=256` | 1075.2 / 35.3 / 11.1 / 15.0 / 95.8 / **1261.1** | 728 (0.75/1) | 1166.8 / 2140.8 / **3516.0** | 67,670 | 98.9% | 2.79× |
| `k=128, L=1024` | 1089.8 / 50.6 / 42.9 / 48.2 / 105.8 / **1332.5** | 2,934 (0.76/1) | cap (wall_cap_partial_4of5) | cap | n/a (20N cap) | >=5.18× |

## 5. Per-Family Breakdown Across All 7 Stress Families

### `cache_thrash` (6 tasks)

| Arm | Exact / tasks | Oracle ver. | Cap reasons | Changed fac. | Recomp. msgs | Mean/Max rad | Cache KiB | Σ setup ms | Σ TTFA ms | Σ query ms | Σ total ms |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dfs_cover` | 0/6 | 0/0 | dfs_cutoff×6 | 0 | 0 | 0.00/0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.00 |
| `direct_bag6` | 0/6 | 0/0 | bag_cap×6 | 0 | 0 | 0.00/0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.00 |
| `direct_bag8` | 0/6 | 0/0 | wall_cap×5, wall_cap_partial_1of5×1 | 0 | 0 | 0.00/0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.00 |
| `inc_boundary_cache` | 6/6 | 6/6 | - | 5,978 | 14,499 | 0.75/9 | 4584.7 | 2595.78 | 2642.23 | 8421.88 | 11177.83 |
| `inc_direct_msg` | 4/6 | 4/4 | wall_cap×1, wall_cap_partial_3of5×1 | 1,431 | 3,475 | 0.74/7 | 417.6 | 1778.91 | 1826.95 | 8871.59 | 10999.92 |
| `lbf20m_components` | 0/6 | 0/0 | lbf20m_non_singleton_mask×6 | 0 | 0 | 0.00/0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.00 |
| `lbf20m_query_cache` | 0/6 | 0/0 | lbf20m_non_singleton_mask×6 | 0 | 0 | 0.00/0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.00 |
| `lbf20n_full` | 5/6 | 5/5 | wall_cap×1 | 0 | 495,786 | 0.00/0 | 456.2 | 2044.45 | 2087.25 | 19577.59 | 22295.65 |
| `lbf20n_lru` | 5/6 | 5/5 | wall_cap_partial_4of5×1 | 0 | 170,715 | 0.00/0 | 2971.6 | 1919.20 | 1956.95 | 10258.01 | 12744.99 |
| `staged_dispatch_fixed` | 6/6 | 6/6 | - | 5,978 | 14,499 | 0.75/9 | 4584.7 | 2800.86 | 2855.82 | 8216.63 | 11065.73 |
| `transfer_dp` | 6/6 | 6/6 | - | 0 | 322,523 | 0.00/0 | 4582.2 | 2739.10 | 2807.58 | 20746.79 | 23991.39 |

| A vs B (matched exact tasks) | Tasks | Query ms A / B (ratio) | Total ms A / B (ratio) | Msgs A / B (% saved) | A faster total |
|---|---:|---:|---:|---:|---:|
| `inc_boundary_cache` vs `lbf20n_lru` | 5 | 6707.84 / 10258.01 (0.654×) | 8681.05 / 12744.99 (0.681×) | 8,847 / 170,715 (94.8%) | 5/5 |
| `inc_boundary_cache` vs `lbf20n_full` | 5 | 6707.84 / 19577.59 (0.343×) | 8681.05 / 22295.65 (0.389×) | 8,847 / 495,786 (98.2%) | 5/5 |
| `inc_boundary_cache` vs `inc_direct_msg` | 4 | 3213.25 / 8871.59 (0.362×) | 4956.04 / 10999.92 (0.451×) | 3,475 / 3,475 (0.0%) | 4/4 |
| `inc_boundary_cache` vs `transfer_dp` | 6 | 8421.88 / 20746.79 (0.406×) | 11177.83 / 23991.39 (0.466×) | 14,499 / 322,523 (95.5%) | 6/6 |
| `staged_dispatch_fixed` vs `lbf20n_lru` | 5 | 5982.52 / 10258.01 (0.583×) | 8121.64 / 12744.99 (0.637×) | 8,847 / 170,715 (94.8%) | 5/5 |
| `staged_dispatch_fixed` vs `inc_boundary_cache` | 6 | 8216.63 / 8421.88 (0.976×) | 11065.73 / 11177.83 (0.990×) | 14,499 / 14,499 (0.0%) | 4/6 |

### `chain6_distant` (6 tasks)

| Arm | Exact / tasks | Oracle ver. | Cap reasons | Changed fac. | Recomp. msgs | Mean/Max rad | Cache KiB | Σ setup ms | Σ TTFA ms | Σ query ms | Σ total ms |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dfs_cover` | 0/6 | 0/0 | dfs_cutoff×6 | 0 | 0 | 0.00/0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.00 |
| `direct_bag6` | 0/6 | 0/0 | bag_cap×6 | 0 | 0 | 0.00/0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.00 |
| `direct_bag8` | 0/6 | 0/0 | wall_cap×3, wall_cap_partial_1of5×1, wall_cap_partial_3of5×1, wall_cap_partial_4of5×1 | 0 | 0 | 0.00/0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.00 |
| `inc_boundary_cache` | 6/6 | 6/6 | - | 3,828 | 13,093 | 3.10/54 | 1193.4 | 4498.57 | 4557.48 | 710.69 | 5464.85 |
| `inc_direct_msg` | 6/6 | 6/6 | - | 3,828 | 13,093 | 3.10/54 | 1097.5 | 3823.11 | 3965.23 | 7998.69 | 12339.04 |
| `lbf20m_components` | 0/6 | 0/0 | diagram_state_cap×6 | 0 | 0 | 0.00/0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.00 |
| `lbf20m_query_cache` | 0/6 | 0/0 | diagram_state_cap×6 | 0 | 0 | 0.00/0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.00 |
| `lbf20n_full` | 5/6 | 5/5 | wall_cap_partial_4of5×1 | 0 | 129,234 | 0.00/0 | 755.0 | 2649.83 | 2696.61 | 5222.66 | 8513.53 |
| `lbf20n_lru` | 6/6 | 6/6 | - | 0 | 138,064 | 0.00/0 | 1189.8 | 4043.90 | 4107.50 | 7334.11 | 12120.91 |
| `staged_dispatch_fixed` | 6/6 | 6/6 | - | 3,828 | 13,093 | 3.10/54 | 1193.4 | 4467.04 | 4530.70 | 616.87 | 5614.04 |
| `transfer_dp` | 6/6 | 6/6 | - | 0 | 138,948 | 0.00/0 | 1189.0 | 4096.54 | 4151.77 | 8016.45 | 12908.51 |

| A vs B (matched exact tasks) | Tasks | Query ms A / B (ratio) | Total ms A / B (ratio) | Msgs A / B (% saved) | A faster total |
|---|---:|---:|---:|---:|---:|
| `inc_boundary_cache` vs `lbf20n_lru` | 6 | 710.69 / 7334.11 (0.097×) | 5464.85 / 12120.91 (0.451×) | 13,093 / 138,064 (90.5%) | 6/6 |
| `inc_boundary_cache` vs `lbf20n_full` | 5 | 525.70 / 5222.66 (0.101×) | 3734.73 / 8513.53 (0.439×) | 9,843 / 129,234 (92.4%) | 5/5 |
| `inc_boundary_cache` vs `inc_direct_msg` | 6 | 710.69 / 7998.69 (0.089×) | 5464.85 / 12339.04 (0.443×) | 13,093 / 13,093 (0.0%) | 6/6 |
| `inc_boundary_cache` vs `transfer_dp` | 6 | 710.69 / 8016.45 (0.089×) | 5464.85 / 12908.51 (0.423×) | 13,093 / 138,948 (90.6%) | 6/6 |
| `staged_dispatch_fixed` vs `lbf20n_lru` | 6 | 616.87 / 7334.11 (0.084×) | 5614.04 / 12120.91 (0.463×) | 13,093 / 138,064 (90.5%) | 6/6 |
| `staged_dispatch_fixed` vs `inc_boundary_cache` | 6 | 616.87 / 710.69 (0.868×) | 5614.04 / 5464.85 (1.027×) | 13,093 / 13,093 (0.0%) | 1/6 |

### `chain6_local` (20 tasks)

| Arm | Exact / tasks | Oracle ver. | Cap reasons | Changed fac. | Recomp. msgs | Mean/Max rad | Cache KiB | Σ setup ms | Σ TTFA ms | Σ query ms | Σ total ms |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dfs_cover` | 0/20 | 0/0 | dfs_cutoff×20 | 0 | 0 | 0.00/0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.00 |
| `direct_bag6` | 0/20 | 0/0 | bag_cap×20 | 0 | 0 | 0.00/0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.00 |
| `direct_bag8` | 14/20 | 14/14 | wall_cap×4, wall_cap_partial_3of5×2 | 0 | 580,708 | 0.00/0 | 1750.2 | 11259.73 | 32306.94 | 38510.18 | 50799.08 |
| `inc_boundary_cache` | 20/20 | 20/20 | - | 6,134 | 13,524 | 0.50/1 | 1922.8 | 9833.30 | 9969.91 | 1069.41 | 11917.02 |
| `inc_direct_msg` | 20/20 | 20/20 | - | 6,134 | 13,524 | 0.50/1 | 1612.2 | 10224.31 | 10381.13 | 15030.12 | 26211.36 |
| `lbf20m_components` | 0/20 | 0/0 | diagram_state_cap×20 | 0 | 0 | 0.00/0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.00 |
| `lbf20m_query_cache` | 0/20 | 0/0 | diagram_state_cap×20 | 0 | 0 | 0.00/0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.00 |
| `lbf20n_full` | 19/20 | 19/19 | wall_cap_partial_2of5×1 | 0 | 528,066 | 0.00/0 | 1431.0 | 8776.07 | 8846.71 | 16367.02 | 26450.54 |
| `lbf20n_lru` | 19/20 | 19/19 | wall_cap_partial_4of5×1 | 0 | 397,526 | 0.00/0 | 1717.6 | 9097.26 | 9174.19 | 12549.78 | 22845.36 |
| `staged_dispatch_fixed` | 20/20 | 20/20 | - | 6,134 | 14,468 | 0.50/1 | 1920.8 | 10516.51 | 10652.56 | 1189.93 | 12780.91 |
| `transfer_dp` | 20/20 | 20/20 | - | 0 | 660,268 | 0.00/0 | 1910.2 | 9497.18 | 9560.59 | 16897.16 | 27777.70 |

| A vs B (matched exact tasks) | Tasks | Query ms A / B (ratio) | Total ms A / B (ratio) | Msgs A / B (% saved) | A faster total |
|---|---:|---:|---:|---:|---:|
| `inc_boundary_cache` vs `lbf20n_lru` | 19 | 919.61 / 12549.78 (0.073×) | 10584.56 / 22845.36 (0.463×) | 10,590 / 397,526 (97.3%) | 17/19 |
| `inc_boundary_cache` vs `lbf20n_full` | 19 | 919.61 / 16367.02 (0.056×) | 10584.56 / 26450.54 (0.400×) | 10,590 / 528,066 (98.0%) | 15/19 |
| `inc_boundary_cache` vs `inc_direct_msg` | 20 | 1069.41 / 15030.12 (0.071×) | 11917.02 / 26211.36 (0.455×) | 13,524 / 13,524 (0.0%) | 17/20 |
| `inc_boundary_cache` vs `transfer_dp` | 20 | 1069.41 / 16897.16 (0.063×) | 11917.02 / 27777.70 (0.429×) | 13,524 / 660,268 (98.0%) | 13/20 |
| `inc_boundary_cache` vs `direct_bag8` | 14 | 462.04 / 38510.18 (0.012×) | 6275.79 / 50799.08 (0.124×) | 4,176 / 580,708 (99.3%) | 14/14 |
| `staged_dispatch_fixed` vs `lbf20n_lru` | 19 | 987.31 / 12549.78 (0.079×) | 10913.57 / 22845.36 (0.478×) | 11,534 / 397,526 (97.1%) | 14/19 |
| `staged_dispatch_fixed` vs `inc_boundary_cache` | 20 | 1189.93 / 1069.41 (1.113×) | 12780.91 / 11917.02 (1.072×) | 14,468 / 13,524 (-7.0%) | 8/20 |

### `chain6_sep_shock` (4 tasks)

| Arm | Exact / tasks | Oracle ver. | Cap reasons | Changed fac. | Recomp. msgs | Mean/Max rad | Cache KiB | Σ setup ms | Σ TTFA ms | Σ query ms | Σ total ms |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dfs_cover` | 0/4 | 0/0 | dfs_cutoff×4 | 0 | 0 | 0.00/0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.00 |
| `direct_bag6` | 0/4 | 0/0 | bag_cap×4 | 0 | 0 | 0.00/0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.00 |
| `direct_bag8` | 0/4 | 0/0 | wall_cap_partial_1of5×2, wall_cap_partial_2of5×1, wall_cap_partial_3of5×1 | 0 | 0 | 0.00/0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.00 |
| `inc_boundary_cache` | 4/4 | 4/4 | - | 1,432 | 5,970 | 2.48/3 | 1057.4 | 2424.28 | 2436.99 | 220.95 | 2735.47 |
| `inc_direct_msg` | 4/4 | 4/4 | - | 1,432 | 5,970 | 2.48/3 | 1041.4 | 3027.47 | 3054.19 | 2066.38 | 5264.19 |
| `lbf20m_components` | 0/4 | 0/0 | diagram_state_cap×4 | 0 | 0 | 0.00/0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.00 |
| `lbf20m_query_cache` | 0/4 | 0/0 | diagram_state_cap×4 | 0 | 0 | 0.00/0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.00 |
| `lbf20n_full` | 4/4 | 4/4 | - | 0 | 67,488 | 0.00/0 | 1040.1 | 3039.32 | 3056.52 | 2550.87 | 5851.19 |
| `lbf20n_lru` | 4/4 | 4/4 | - | 0 | 52,968 | 0.00/0 | 1056.0 | 2603.67 | 2626.67 | 2176.39 | 5044.65 |
| `staged_dispatch_fixed` | 4/4 | 4/4 | - | 1,432 | 5,970 | 2.48/3 | 1057.4 | 3276.39 | 3290.03 | 231.70 | 3708.32 |
| `transfer_dp` | 4/4 | 4/4 | - | 0 | 52,968 | 0.00/0 | 1055.7 | 2933.17 | 2947.96 | 1866.63 | 5033.21 |

| A vs B (matched exact tasks) | Tasks | Query ms A / B (ratio) | Total ms A / B (ratio) | Msgs A / B (% saved) | A faster total |
|---|---:|---:|---:|---:|---:|
| `inc_boundary_cache` vs `lbf20n_lru` | 4 | 220.95 / 2176.39 (0.102×) | 2735.47 / 5044.65 (0.542×) | 5,970 / 52,968 (88.7%) | 4/4 |
| `inc_boundary_cache` vs `lbf20n_full` | 4 | 220.95 / 2550.87 (0.087×) | 2735.47 / 5851.19 (0.468×) | 5,970 / 67,488 (91.2%) | 4/4 |
| `inc_boundary_cache` vs `inc_direct_msg` | 4 | 220.95 / 2066.38 (0.107×) | 2735.47 / 5264.19 (0.520×) | 5,970 / 5,970 (0.0%) | 4/4 |
| `inc_boundary_cache` vs `transfer_dp` | 4 | 220.95 / 1866.63 (0.118×) | 2735.47 / 5033.21 (0.543×) | 5,970 / 52,968 (88.7%) | 3/4 |
| `staged_dispatch_fixed` vs `lbf20n_lru` | 4 | 231.70 / 2176.39 (0.106×) | 3708.32 / 5044.65 (0.735×) | 5,970 / 52,968 (88.7%) | 4/4 |
| `staged_dispatch_fixed` vs `inc_boundary_cache` | 4 | 231.70 / 220.95 (1.049×) | 3708.32 / 2735.47 (1.356×) | 5,970 / 5,970 (0.0%) | 1/4 |

### `high_width_distractor` (2 tasks)

| Arm | Exact / tasks | Oracle ver. | Cap reasons | Changed fac. | Recomp. msgs | Mean/Max rad | Cache KiB | Σ setup ms | Σ TTFA ms | Σ query ms | Σ total ms |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dfs_cover` | 0/2 | 0/0 | dfs_cutoff×2 | 0 | 0 | 0.00/0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.00 |
| `direct_bag6` | 0/2 | 0/0 | bag_cap×2 | 0 | 0 | 0.00/0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.00 |
| `direct_bag8` | 2/2 | 0/2 | - | 0 | 26,864 | 0.00/0 | 7.3 | 55.41 | 822.44 | 1215.14 | 1338.77 |
| `inc_boundary_cache` | 0/2 | 0/0 | selector_cap×2 | 0 | 0 | 0.00/0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.00 |
| `inc_direct_msg` | 0/2 | 0/0 | selector_cap×2 | 0 | 0 | 0.00/0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.00 |
| `lbf20m_components` | 0/2 | 0/0 | diagram_state_cap×2 | 0 | 0 | 0.00/0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.00 |
| `lbf20m_query_cache` | 0/2 | 0/0 | diagram_state_cap×2 | 0 | 0 | 0.00/0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.00 |
| `lbf20n_full` | 0/2 | 0/0 | selector_cap×2 | 0 | 0 | 0.00/0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.00 |
| `lbf20n_lru` | 0/2 | 0/0 | selector_cap×2 | 0 | 0 | 0.00/0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.00 |
| `staged_dispatch_fixed` | 2/2 | 0/2 | - | 0 | 26,864 | 0.00/0 | 7.3 | 57.14 | 1047.01 | 1217.09 | 1539.00 |
| `transfer_dp` | 0/2 | 0/0 | unsupported_topology×2 | 0 | 0 | 0.00/0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.00 |

| A vs B (matched exact tasks) | Tasks | Query ms A / B (ratio) | Total ms A / B (ratio) | Msgs A / B (% saved) | A faster total |
|---|---:|---:|---:|---:|---:|

### `mixed_hyper_boundary` (4 tasks)

| Arm | Exact / tasks | Oracle ver. | Cap reasons | Changed fac. | Recomp. msgs | Mean/Max rad | Cache KiB | Σ setup ms | Σ TTFA ms | Σ query ms | Σ total ms |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dfs_cover` | 0/4 | 0/0 | dfs_cutoff×4 | 0 | 0 | 0.00/0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.00 |
| `direct_bag6` | 4/4 | 4/4 | - | 0 | 155,480 | 0.00/0 | 26.8 | 174.40 | 470.89 | 2970.55 | 3351.16 |
| `direct_bag8` | 4/4 | 4/4 | - | 0 | 155,480 | 0.00/0 | 26.8 | 197.39 | 512.16 | 2744.77 | 3209.34 |
| `inc_boundary_cache` | 4/4 | 4/4 | - | 817 | 1,893 | 0.68/1 | 68.8 | 526.30 | 531.18 | 992.28 | 1562.29 |
| `inc_direct_msg` | 4/4 | 4/4 | - | 817 | 1,893 | 0.68/1 | 62.1 | 401.25 | 411.61 | 2264.54 | 2712.41 |
| `lbf20m_components` | 0/4 | 0/0 | lbf20m_nonbinary_factor×4 | 0 | 0 | 0.00/0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.00 |
| `lbf20m_query_cache` | 0/4 | 0/0 | lbf20m_nonbinary_factor×4 | 0 | 0 | 0.00/0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.00 |
| `lbf20n_full` | 4/4 | 4/4 | - | 0 | 75,518 | 0.00/0 | 61.3 | 550.66 | 562.18 | 2974.53 | 3713.25 |
| `lbf20n_lru` | 4/4 | 4/4 | - | 0 | 64,895 | 0.00/0 | 68.0 | 509.59 | 527.69 | 2507.04 | 3136.78 |
| `staged_dispatch_fixed` | 4/4 | 4/4 | - | 817 | 1,893 | 0.68/1 | 68.8 | 471.69 | 479.64 | 1137.82 | 1675.64 |
| `transfer_dp` | 0/4 | 0/0 | unsupported_topology×4 | 0 | 0 | 0.00/0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.00 |

| A vs B (matched exact tasks) | Tasks | Query ms A / B (ratio) | Total ms A / B (ratio) | Msgs A / B (% saved) | A faster total |
|---|---:|---:|---:|---:|---:|
| `inc_boundary_cache` vs `lbf20n_lru` | 4 | 992.28 / 2507.04 (0.396×) | 1562.29 / 3136.78 (0.498×) | 1,893 / 64,895 (97.1%) | 4/4 |
| `inc_boundary_cache` vs `lbf20n_full` | 4 | 992.28 / 2974.53 (0.334×) | 1562.29 / 3713.25 (0.421×) | 1,893 / 75,518 (97.5%) | 4/4 |
| `inc_boundary_cache` vs `inc_direct_msg` | 4 | 992.28 / 2264.54 (0.438×) | 1562.29 / 2712.41 (0.576×) | 1,893 / 1,893 (0.0%) | 4/4 |
| `inc_boundary_cache` vs `direct_bag6` | 4 | 992.28 / 2970.55 (0.334×) | 1562.29 / 3351.16 (0.466×) | 1,893 / 155,480 (98.8%) | 4/4 |
| `inc_boundary_cache` vs `direct_bag8` | 4 | 992.28 / 2744.77 (0.362×) | 1562.29 / 3209.34 (0.487×) | 1,893 / 155,480 (98.8%) | 4/4 |
| `staged_dispatch_fixed` vs `lbf20n_lru` | 4 | 1137.82 / 2507.04 (0.454×) | 1675.64 / 3136.78 (0.534×) | 1,893 / 64,895 (97.1%) | 3/4 |
| `staged_dispatch_fixed` vs `inc_boundary_cache` | 4 | 1137.82 / 992.28 (1.147×) | 1675.64 / 1562.29 (1.073×) | 1,893 / 1,893 (0.0%) | 1/4 |

### `ring4_alternating` (6 tasks)

| Arm | Exact / tasks | Oracle ver. | Cap reasons | Changed fac. | Recomp. msgs | Mean/Max rad | Cache KiB | Σ setup ms | Σ TTFA ms | Σ query ms | Σ total ms |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dfs_cover` | 0/6 | 0/0 | dfs_cutoff×6 | 0 | 0 | 0.00/0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.00 |
| `direct_bag6` | 4/6 | 4/4 | wall_cap_partial_4of5×2 | 0 | 155,862 | 0.00/0 | 150.4 | 1658.12 | 2581.87 | 4823.11 | 7027.61 |
| `direct_bag8` | 5/6 | 5/5 | wall_cap_partial_4of5×1 | 0 | 291,118 | 0.00/0 | 193.4 | 2335.98 | 3595.17 | 8851.19 | 12219.95 |
| `inc_boundary_cache` | 6/6 | 6/6 | - | 1,530 | 34,067 | 6.80/19 | 193.0 | 2009.47 | 2034.41 | 993.49 | 3309.97 |
| `inc_direct_msg` | 6/6 | 6/6 | - | 1,530 | 34,067 | 6.80/19 | 190.0 | 1932.65 | 1985.39 | 5905.41 | 8033.69 |
| `lbf20m_components` | 0/6 | 0/0 | lbf20m_non_singleton_mask×6 | 0 | 0 | 0.00/0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.00 |
| `lbf20m_query_cache` | 0/6 | 0/0 | lbf20m_non_singleton_mask×6 | 0 | 0 | 0.00/0 | 0.0 | 0.00 | 0.00 | 0.00 | 0.00 |
| `lbf20n_full` | 6/6 | 6/6 | - | 0 | 143,672 | 0.00/0 | 175.8 | 1836.85 | 1892.78 | 7429.26 | 9964.16 |
| `lbf20n_lru` | 6/6 | 6/6 | - | 0 | 111,542 | 0.00/0 | 178.8 | 1977.05 | 2046.26 | 6397.24 | 9406.69 |
| `staged_dispatch_fixed` | 6/6 | 6/6 | - | 1,530 | 34,067 | 6.80/19 | 193.0 | 2119.49 | 2144.31 | 1004.93 | 3335.61 |
| `transfer_dp` | 6/6 | 6/6 | - | 0 | 197,642 | 0.00/0 | 175.6 | 1716.81 | 1791.67 | 6087.01 | 8378.57 |

| A vs B (matched exact tasks) | Tasks | Query ms A / B (ratio) | Total ms A / B (ratio) | Msgs A / B (% saved) | A faster total |
|---|---:|---:|---:|---:|---:|
| `inc_boundary_cache` vs `lbf20n_lru` | 6 | 993.49 / 6397.24 (0.155×) | 3309.97 / 9406.69 (0.352×) | 34,067 / 111,542 (69.5%) | 6/6 |
| `inc_boundary_cache` vs `lbf20n_full` | 6 | 993.49 / 7429.26 (0.134×) | 3309.97 / 9964.16 (0.332×) | 34,067 / 143,672 (76.3%) | 6/6 |
| `inc_boundary_cache` vs `inc_direct_msg` | 6 | 993.49 / 5905.41 (0.168×) | 3309.97 / 8033.69 (0.412×) | 34,067 / 34,067 (0.0%) | 6/6 |
| `inc_boundary_cache` vs `transfer_dp` | 6 | 993.49 / 6087.01 (0.163×) | 3309.97 / 8378.57 (0.395×) | 34,067 / 197,642 (82.8%) | 6/6 |
| `inc_boundary_cache` vs `direct_bag6` | 4 | 340.79 / 4823.11 (0.071×) | 1551.27 / 7027.61 (0.221×) | 10,046 / 155,862 (93.5%) | 4/4 |
| `inc_boundary_cache` vs `direct_bag8` | 5 | 526.59 / 8851.19 (0.059×) | 1968.42 / 12219.95 (0.161×) | 18,818 / 291,118 (93.5%) | 5/5 |
| `staged_dispatch_fixed` vs `lbf20n_lru` | 6 | 1004.93 / 6397.24 (0.157×) | 3335.61 / 9406.69 (0.355×) | 34,067 / 111,542 (69.5%) | 6/6 |
| `staged_dispatch_fixed` vs `inc_boundary_cache` | 6 | 1004.93 / 993.49 (1.012×) | 3335.61 / 3309.97 (1.008×) | 34,067 / 34,067 (0.0%) | 3/6 |

## 6. Automatic Planning & Staged Dispatch Comparison (`134` Roots: `dev_stress` + `retro_20m`)

All planning, failed attempts, setup, and query time are charged explicitly.

| Source Cohort | Controller | Solved / roots | Σ plan ms | Σ failed ms | Σ exec ms | Σ total ms | Routed engines |
|---|---|---:|---:|---:|---:|---:|---|
| `dev_stress` | `auto_adaptive_20n` | 72/72 | 20806.77 | 0.00 | 8960.50 | 30351.31 | `lbf20n_lru`×72 |
| `dev_stress` | `staged_dispatch_auto` | 72/72 | 2562.38 | 0.00 | 8617.29 | 11349.43 | `staged(auto_degree)->inc_boundary_cache`×24, `staged(auto_degree)->lbf20m_query_cache`×32, `staged->direct_bag6(stage0)`×16 |
| `retro_20m` | `auto_adaptive_20n` | 62/62 | 8895.09 | 0.00 | 7378.68 | 16716.43 | `lbf20n_lru`×62 |
| `retro_20m` | `staged_dispatch_auto` | 62/62 | 1454.32 | 0.00 | 3558.94 | 5135.86 | `staged(auto_degree)->inc_boundary_cache`×3, `staged(auto_degree)->lbf20m_query_cache`×56, `staged(auto_minfill)->lbf20m_query_cache`×3 |

## 7. Preserved 170-Root LBF-20N Regression Cohort (`regression_20n_170`)

- Verified all **`170`** previous 20N roots (`62` `retro_20m` + `72` `dev_stress` + `36` `scale_extrapolation`): **`158/170`** exact (exact status parity with `lbf20n_lru`, `12` adversarial wide roots capped identically by both), **`0` mismatches**.
- Aggregate across `158` exact regression roots: `inc_boundary_cache` recomputed **`4,347`** selector messages vs **`72,222`** for `lbf20n_lru` (`94.0%` fewer messages); total time `27728.58 ms` vs `30267.17 ms`.

## 8. Honest Negative Findings, Controller Boundaries & Scope Limits

1. **Single-shot (`L = 1`) overhead:** On 1-shot queries (`chain6_local L=1`), `inc_boundary_cache` performs an initial two-pass selector calibration during setup plus one query delta, making its total time roughly at parity with `lbf20n_full` / `lbf20n_lru`. Accordingly, `staged_dispatch_fixed` and `staged_dispatch_auto` explicitly route `L < 8` to `lbf20n_full` (or `lbf20m_query_cache` on small singleton cutsets) and reserve `inc_boundary_cache` for `L >= 8`.
2. **Component caching is essential alongside incremental messages (`inc_direct_msg` vs `inc_boundary_cache`):** `inc_direct_msg` achieves the exact same massive selector-message reduction as `inc_boundary_cache`, yet re-evaluating all component boundaries on every query leaves `inc_direct_msg` several times slower than `inc_boundary_cache` at `k = 64..128`. Incremental message propagation and component-dirty delta tracking act synergistically.
3. **Global shock / alternating UNSAT waves (`ring4_alternating`, `chain6_sep_shock`):** Complete UNSAT contradictions (`{cut[0]: 0}`) and global retractions propagate across the entire selector diameter (higher `mean_radius` / `max_radius`), narrowing the message-reduction margin relative to localized streams — though `inc_boundary_cache` still outperforms full recalibration on both families.
4. **Cache thrashing (`cache_thrash` at `L = 1024`):** Under adversarial thrashing across 64 blocks with distinct masks, `lbf20n_full` (`wall_cap×1`), `lbf20n_lru` (`wall_cap_partial_4of5×1`), and `inc_direct_msg` (`wall_cap×1, wall_cap_partial_3of5×1`) hit wall caps at `k=64, L=1024`, whereas `inc_boundary_cache` (`11,177.83 ms`, `6/6` exact) and `transfer_dp` (`23,991.39 ms`, `6/6` exact) complete all 6 thrashing tasks, with `inc_boundary_cache` `2.15×` faster than `transfer_dp` because only the 2 touched blocks per query are re-evaluated.
5. **High-width distractors (`high_width_distractor`):** Embedded $K_7$ cliques cap all bag-6 supplied-cutset arms (`selector_cap`) and cap the independent AC+DFS oracle (`unverified_oracle_cap`), whereas `direct_bag8` and `staged_dispatch_fixed` (via fallback to `direct_bag8`, charging failed-attempt time explicitly) solve `2/2` with cross-arm agreement and validated witnesses (not counted as oracle-verified).
6. **No neural training justified yet:** Exact incremental propagation + cheap structural staged dispatch already achieve `97.30%` message reduction on localized streams (`L >= 64`), `7.39×` faster automatic planning with equal `134/134` coverage (`5.14 s` vs `16.72 s` total on `retro_20m`, `11.35 s` vs `30.35 s` on `dev_stress`), and `1.33 s` total (`~142 ms` query phase) at `k=128, L=1024`; `new_training_fits` remains `0`.

## 9. Receipts & Reproducibility Artifacts

- Aggregated summary JSON: `research/lite_braille_fresco/results/lbf20o/campaign_summary.json`
- Fresh stream paired timing CSV (`528` rows): `research/lite_braille_fresco/results/lbf20o/fresh_streams.csv`
- Auto-routing comparison CSV (`268` rows): `research/lite_braille_fresco/results/lbf20o/auto_routing.csv`
- 170-root 20N regression CSV: `research/lite_braille_fresco/results/lbf20o/regression_20n.csv`
- Lean 4.19.0 13-theorem proof log: `research/lite_braille_fresco/results/lbf20o/theory.log`
- File SHA-256 manifest: `research/lite_braille_fresco/results/lbf20o/SHA256SUMS.txt`
