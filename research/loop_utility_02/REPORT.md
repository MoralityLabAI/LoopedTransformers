# LOOP-UTILITY-02: Certified Proposal Search — Final Report

**Branch:** `research/loop-utility-02` (starting commit `8177bc87d3bca39c0bd82387267847a3eedd27f6`)  
**Draft PR:** https://github.com/MoralityLabAI/LoopedTransformers/pull/503  
**Hardware:** Local CPU + NVIDIA GeForce RTX 3050 Laptop GPU (`4,096 MiB` VRAM, BF16 native; zero paid APIs, zero cloud compute)  
**Sealed Data Policy:** Zero contact with existing sealed `ARG-03` cohorts. All live experiments use fresh generator roots (`COHORT_SEED = 20269001`).

---

## Executive Verdict

**Rigorous Negative Result on Economic Competitiveness + Actionable Mechanistic Discovery for DataGoblin:**

Across **934 live end-to-end executions** (56 fresh independent roots: 50 satisfiable + 6 UNSAT safety controls) spanning **3 local BF16 models** (`Qwen3-0.6B`, `Basil-1B`, `Basil-1B-TSD`), **16 arms (Arms A–G)**, and **5 conventional symbolic solvers**, **neither training-free recurrence nor native general-SFT recurrence makes small (`0.6B–1B`) certified proposal search economically competitive under bounded wall-clock budgets.**

1. **Conventional symbolic baselines (`Arm A`) decisively dominate across all tested regimes:** `A_best_conventional` certifies **`44/50 (88.0%)`** at **`0.3 ms` median time-to-first-valid-certificate (TTFV)**, **`1,169.6 ms` mean wall time**, **`0 MiB` VRAM**, and **`0/6` UNSAT false positives**.
2. **All pure neural and recurrent arms fail the Provisional Development Advancement Gate (`>= +5 pp` or `>= 20%` cost reduction at matched solve coverage):**
   - `Qwen3-0.6B` (`B`, `C`, `D`, `F`): **`0/50 (0.0%)`** across single `K=1`, matched-budget `K=1` resampling, fixed `K=2` damped Euler window recurrence, and verifier-gated recurrent cascade (`3.3–6.7s` mean wall, `1,592 MiB` VRAM).
   - `Basil-1B` (`E_k1/k2/k4`, `E_k4_resample`, `F_cascade`): **`1/50 (2.0%)`** peak solve rate on `E_basil_k4_resample` (1 certified `n=7` graph coloring at `K=4`); `F_basil_cascade` scored **`0/50 (0.0%)`** (`-2.0 pp` vs `E_basil_k4_resample`) because early `K=1, 2` steps consumed wall budget on malformed outputs.
   - `Basil-1B-TSD` (`E_tsd_k1/k2/k4`, `E_tsd_k4_resample`, `F_tsd_cascade`): **`0/50 (0.0%)`** verified solves across all 5 arms (`2,230 MiB` VRAM).
   - Neural-first hybrid `G_qwen_hybrid`: **`36/50 (72.0%)`** (`+72.0 pp` over `B_qwen_k1_single`), derived **100% from the deterministic symbolic local-repair stage** (`0/50` step-0 neural solves), while **strictly losing to `A_best_conventional` by `-16.0 pp` (`p = 0.0078`) and costing `+314.1%` more wall time (`4,843.5 ms` vs `1,169.6 ms`)** because the uncertified neural front-end starved downstream search of budget.
3. **EvalMath Gate Verdict:** All 6 primary paired contrasts return **`NO_POSITIVE_PILOT_SIGNAL` / `BLOCKED` / `REDESIGN_INTERVENTION`** under `EvalMath preflight.py --report --strict` (`returncode = 2`), closing the experimental branch for unguided frozen / general-SFT `0.6B–1B` proposal search. **No confirmation compute is warranted for this mechanism class.**
4. **Consequential Positive Mechanistic Finding (Native Recurrence vs. Schema Adherence):** On `Basil-1B-TSD`, scaling native trained recurrence within its trained depth (`K=1 -> K=2 -> K=4`) produced a dramatic, monotonic jump in **structural certificate schema adherence** across all three families — `graph_coloring` schema-valid 3-colorings jumped from **`0/16 (0.0%)` at `K=1` to `15/16 (93.8%)` at `K=4`**, `subset_sum` distinct-index lists rose from **`9/18 (50.0%)` to `14/18 (77.8%)`**, and `lean_proofs` non-forbidden tactics rose from **`5/16 (31.3%)` to `13/16 (81.3%)`** — even while exact global constraint satisfaction remained `0/50`. General chat/code recurrent training allocates loop depth to syntax/format stabilization rather than global constraint propagation.

---

## Phase A: Mathematical Qualification & Lean 4 Formalization

- **Canonical Algebra Extension (`LSA-02CSP`):** Added [lsa/certificate_search.py](file:///E:/loop-utility-02/lsa/certificate_search.py) (`Verdict`, `TerminalStatus`, `SpecIdentity`, `ProposalActionSpec`, `SearchBudget`, `SearchContract`, `monitorability_coefficient`, `FiniteSearchBellmanMDP`) and addendum in [docs/lsa_certificate_search_v0.md](file:///E:/loop-utility-02/docs/lsa_certificate_search_v0.md). Existing `LSA-02` canonical hashes and `tests/test_lsa_canonical.py` remain strictly untouched (`2 passed`).
- **Lean 4.36.0 Kernel Formalization ([lean/LoopUtility02.lean](file:///E:/loop-utility-02/research/loop_utility_02/lean/LoopUtility02.lean)):**
  - Compiles cleanly under core `Init` only (`LEAN_EXIT=0`, `1.67s`, `0` warnings, `0` errors, **`0` `sorry`**, **`0` custom axioms** verified by `#print axioms` in [lean_compile_receipt.txt](file:///E:/loop-utility-02/research/loop_utility_02/lean/lean_compile_receipt.txt)).
  - **13 Machine-Checked Theorems:**
    1. `sound_acceptance_cascade` — Soundness of verifier-gated acceptance conditional on checker predicate.
    2. `cascade_resource_conservation` — Monotonic no-refund conservation of total resource consumption.
    3. `baseline_preserved_when_checker_accepts` — Baseline preservation whenever a complete checker accepts the baseline.
    4. `incomplete_verifier_abstention_obstruction` — Exact obstruction proving incomplete checkers (`UNKNOWN`) can reject valid baselines and force safe abstention.
    5. `reject_dedup_no_refund_and_unknown_uncached` — Definitive `REJECT` deduplication skips checker calls without refunding generation cost, while `UNKNOWN` remains uncached and retryable.
    6. `independent_adjacent_swap_iff` — Smith's rule ($p_a/c_a$) optimal ordering characterization under independent proposal successes.
    7. `correlated_greedy_counterexample` (`0` axioms) — Exact rational witness where correlated failures break greedy ordering ($V^* = 69/80 > V_{\text{greedy}} = 39/80$).
    8. `binding_budget_greedy_counterexample` (`0` axioms) — Exact counterexample where a binding integer budget breaks $p_a/c_a$ greedy ordering.
    9. `conditional_history_value_dominates_static` — Non-negative value of conditioning on authoritative rejection history $H$.
    10. `marginal_switch_vs_resample_iff` — Exact cost-adjusted marginal condition for switching proposal mechanisms vs. resampling.
    11. `monitorability_bounds` — Bounds on $\mathfrak{M}_\lambda(Z) = (V_Z - V_{\text{static}} - \lambda C_Z)/(V_{\text{oracle}} - V_{\text{static}})$ and explicit undefinedness when $V_{\text{oracle}} = V_{\text{static}}$.
    12. `search_bellman_optimality` — Finite-budget Bellman optimality for bounded proposal search.
    13. `rk2_lipschitz_counterexample` (`0` axioms) — Exact dyadic counterexample showing RK2 can violate the 1-step Euler Lipschitz displacement envelope.
- **Exact Finite Preflight Replay ([exact_preflight_py.py](file:///E:/loop-utility-02/research/loop_utility_02/exact_preflight_py.py)):** Matches `finite_receipt.json` identically (`150` graphs, `6,519` graph checks, `1,092` subset-sum instances, `14,928` subset checks, `243` cascade histories, `105` accepted, `UNKNOWN` retry, `REJECT` dedup, dyadic RK2 counterexample) plus exhaustive 24-permutation Smith's rule & Bellman DP checks (`PASS`, `SHA256: 7ae4b147...`).

---

## Phases B & C: 6-Family Certificate-Search Gym & CPU Asymmetry Audit

Built modular, leak-free, independently auditable gym ([gym/](file:///E:/loop-utility-02/research/loop_utility_02/gym/)) with inert checkers and strong conventional baselines across 6 families × 4 tiers (`small`/`medium`/`hard`/`unsat`) plus scaling-cliff probes ([receipts/phase_c_asymmetry_audit.json](file:///E:/loop-utility-02/research/loop_utility_02/receipts/phase_c_asymmetry_audit.json)):

| Family | Tested Hard / Cliff Scale | Strongest Conventional Solver | Conv. Solve % | Conv. Median (ms) | Check Median (ms) | Empirical $\Gamma(x)$ | Phase C Disposition |
|---|---:|---|---:|---:|---:|---:|---|
| `graph_coloring` | `hard n=55` / `cliff n=75, m=178` | DSATUR (+ symmetry breaking) | `100.0%` | `2.38` / `5.54` | `0.018` | `300` | **RETIRED** (conventional-dominant; `small n=7` kept only as Phase D competence probe) |
| `exact_cover` | `hard U=45, m=165` | Knuth Algorithm X (MRV bitmasks) | `100.0%` | `9.49` | `0.010` | `972` | **RETIRED** (conventional-dominant, negative receipt preserved) |
| `constrained_scheduling` | `hard n=24, M=3` | Forward-checking MRV CP / HiGHS | `100.0%` | `25.78` | `0.031` | `820` | **RETIRED** (conventional-dominant, negative receipt preserved) |
| `synthetic_sat` | `hard n=52` / `cliff n=100, m=426` | WalkSAT / HiGHS / DPLL-MOM | `100%` / `80%` | `4.60` / `9.47` | `0.025` | `379` | **RETIRED** (conventional-dominant through phase-transition `n=100`) |
| **`subset_sum`** | **`medium n=24` (24-bit)** / **`hard n=40` (32-bit)** | **Meet-in-the-Middle** (Bitset DP fails) | **`100%`** / **`0%` (TO)** | **`49.05`** / **`>1000`** | **`0.0054`** / **`0.015`** | **`9,155`** / **`>67,114`** | **ADVANCED** (`small n=8` crossover + `medium n=24` high-$\Gamma$ cliff) |
| **`lean_proofs`** | **`medium`** / **`hard`** (core `Init`) | **`lean_tactics`** (6-tactic portfolio) | **`66.7%`** / **`33.3%`** | **`~4500`** / **`~5300`** | **`~665–950`** *(warm)* | **`~5–8×`** *(incomplete)* | **ADVANCED** (37.5% genuine headroom above symbolic tactics; expensive warm check `~850 ms`, cold `23.5s`) |

---

## Phase D: Live GPU Recurrent Proposal Tournament

### D.1 Experimental Protocol & Qualification Receipts
- **Cohort:** 56 fresh independent roots (`COHORT_SEED = 20269001`): `16` `graph_coloring small` + `2` `unsat` (`B = 6,000 ms`), `12` `subset_sum small` + `6` `subset_sum medium (n=24)` + `2` `unsat` (`B = 6,000 ms`), `4` `lean_proofs small` + `6` `medium` + `6` `hard` + `2` `unsat` (`B = 8,000 ms`).
- **Pre-run Qualifications:**
  - `Qwen3-0.6B-BF16`: `K=1` wrapper parity **`PASSED`** (`max_native_abs_diff = 0.0625 <= 0.15` BF16 1-ULP, `kv_length_exact = True` on all window-scoped KV transaction calls).
  - `Basil-1B-BF16` & `Basil-1B-TSD-BF16`: strict state-dict load, FP32 `rotary_emb.inv_freq` preserved, `K in {1, 2, 4} <= train_max_loops = 4`, schedule-aligned `X0KVCache`, native Entropy-Bound ($\gamma = 0.35$) block-diffusion denoising.
  - **Soundness Verification:** `0/6` UNSAT false positives across every single arm (`0` soundness breaches in `934` live executions).

### D.2 Main Tournament Table (All 50 Satisfiable + 6 UNSAT Roots, Live Wall-Clock Accounting)

| Arm ID | Group / Model | Solved (`k/50`) | Solve % | UNSAT FP | Censored Med TTFV (ms) | Mean Wall (ms) | Mean Props | Diversity Ratio | Dedup Hits | Peak VRAM (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`A_best_conventional`** | **Arm A (CPU Symbolic)** | **44/50** | **88.0%** | **0/6** | **0.3** | **1,169.6** | 2.00 | 1.00 | 0 | **0** |
| `B_qwen_k1_single` | Arm B (`Qwen3-0.6B`) | 0/50 | 0.0% | 0/6 | 6,000.0 | 3,319.1 | 1.00 | 1.00 | 0 | 1,592 |
| `C_qwen_k1_resample` | Arm C (`Qwen3-0.6B`) | 0/50 | 0.0% | 0/6 | 6,000.0 | 6,736.2 | 2.44 | 0.88 | 4 | 1,592 |
| `D_qwen_loop_k2` | Arm D (`Qwen3-0.6B` Euler `K=2`) | 0/50 | 0.0% | 0/6 | 6,000.0 | 6,741.6 | 1.98 | 0.93 | 1 | 1,517 |
| `F_qwen_cascade` | Arm F (`Qwen3-0.6B` Cascade) | 0/50 | 0.0% | 0/6 | 6,000.0 | 6,748.5 | 2.36 | 0.87 | 1 | 1,592 |
| `G_qwen_hybrid` | Arm G (`Qwen3-0.6B` + Repair) | 36/50 | 72.0% | 0/6 | 3,237.0 | 4,843.5 | 4.02 | 1.00 | 0 | 1,592 |
| `E_basil_k1` | Arm E (`Basil-1B K=1`) | 0/50 | 0.0% | 0/6 | 6,000.0 | 956.0 | 1.00 | 0.84 | 0 | 2,080 |
| `E_basil_k2` | Arm E (`Basil-1B K=2`) | 0/50 | 0.0% | 0/6 | 6,000.0 | 1,125.5 | 1.00 | 0.88 | 0 | 2,144 |
| `E_basil_k4` | Arm E (`Basil-1B K=4`) | 0/50 | 0.0% | 0/6 | 6,000.0 | 1,872.2 | 1.00 | 0.84 | 0 | 2,230 |
| **`E_basil_k4_resample`** | **Arm E (`Basil-1B K=4` Resamp)** | **1/50** | **2.0%** | **0/6** | 6,000.0 | 6,739.3 | 3.80 | 0.76 | 3 | 2,210 |
| `F_basil_cascade` | Arm F (`Basil-1B` Cascade) | 0/50 | 0.0% | 0/6 | 6,000.0 | 6,782.2 | 4.86 | 0.74 | 6 | 2,230 |
| `E_basil_tsd_k1` | Arm E (`Basil-TSD K=1`) | 0/50 | 0.0% | 0/6 | 6,000.0 | 892.3 | 1.00 | 0.78 | 0 | 2,080 |
| `E_basil_tsd_k2` | Arm E (`Basil-TSD K=2`) | 0/50 | 0.0% | 0/6 | 6,000.0 | 1,042.7 | 1.00 | 0.96 | 0 | 2,144 |
| `E_basil_tsd_k4` | Arm E (`Basil-TSD K=4`) | 0/50 | 0.0% | 0/6 | 6,000.0 | 1,538.1 | 1.00 | 0.98 | 0 | 2,230 |
| `E_basil_tsd_k4_resample` | Arm E (`Basil-TSD K=4` Resamp) | 0/50 | 0.0% | 0/6 | 6,000.0 | 6,756.6 | 4.22 | 0.77 | 5 | 2,210 |
| `F_basil_tsd_cascade` | Arm F (`Basil-TSD` Cascade) | 0/50 | 0.0% | 0/6 | 6,000.0 | 6,780.1 | 5.14 | 0.77 | 12 | 2,230 |

*Model load times (measured separately, not amortized into per-root wall time above): `Qwen3-0.6B = 3.69s`, `Basil-1B = 13.59s` (warm cache), `Basil-1B-TSD = 88.72s` (cold HDD load); `lean.exe` warm-up = `0.86–1.05s`.*

### D.3 Live Pareto Solve-Rate Curves vs. Wall-Clock Sub-Budget

| Arm ID | `<= 500 ms` | `<= 1,000 ms` | `<= 2,000 ms` | `<= 4,000 ms` | `<= 6,000 ms` | `<= 8,000 ms` |
|---|---:|---:|---:|---:|---:|---:|
| **`A_best_conventional`** | **68.0%** | **76.0%** | **76.0%** | **84.0%** | **88.0%** | **88.0%** |
| `G_qwen_hybrid` | 0.0% | 0.0% | 4.0% | 56.0% | 56.0% | 60.0% *(72% w/ overrun step completion)* |
| `E_basil_k4_resample` | 0.0% | 0.0% | 0.0% | 2.0% | 2.0% | 2.0% |
| All other pure neural/recurrent arms | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

### D.4 Paired Contingency Tables `(n00, n01, n10, n11)` & Advancement Gate Verdicts

| Paired Contrast (Treat vs. Control) | Scope (`n`) | `(n00, n01, n10, n11)` | $\Delta$ Solve (pp) | 95% Boot CI (pp) | Exact McNemar `p` | Wall Cost Red. | Gate (`+5pp` or `20%` @ match) |
|---|---:|---|---:|---|---:|---:|---|
| `F_qwen_cascade` vs `C_qwen_k1_resample` | ALL (50) | `(50, 0, 0, 0)` | `+0.00` | `[0.0, 0.0]` | `1.0000` | `-0.2%` | **FAIL** |
| `D_qwen_loop_k2` vs `C_qwen_k1_resample` | ALL (50) | `(50, 0, 0, 0)` | `+0.00` | `[0.0, 0.0]` | `1.0000` | `-0.1%` | **FAIL** |
| `F_basil_cascade` vs `E_basil_k4_resample` | ALL (50) | `(49, 0, 1, 0)` | `-2.00` | `[-6.0, 0.0]` | `1.0000` | `-0.6%` | **FAIL** |
| `E_basil_k4` vs `E_basil_k1` | ALL (50) | `(50, 0, 0, 0)` | `+0.00` | `[0.0, 0.0]` | `1.0000` | `-95.8%` | **FAIL** |
| `F_basil_tsd_cascade` vs `E_basil_tsd_k4_resample` | ALL (50) | `(50, 0, 0, 0)` | `+0.00` | `[0.0, 0.0]` | `1.0000` | `-0.3%` | **FAIL** |
| `E_basil_tsd_k4` vs `E_basil_tsd_k1` | ALL (50) | `(50, 0, 0, 0)` | `+0.00` | `[0.0, 0.0]` | `1.0000` | `-72.4%` | **FAIL** |
| `G_qwen_hybrid` vs `B_qwen_k1_single` | ALL (50) | `(14, 36, 0, 0)` | `+72.00` | `[60.0, 84.0]` | `<0.0001` | `-45.9%` | PASS *(vs K=1 only)* |
| **`G_qwen_hybrid` vs `A_best_conventional`** | **ALL (50)** | **`(6, 0, 8, 36)`** | **`-16.00`** | **`[-26.0, -6.0]`** | **`0.0078`** | **`-314.1%`** | **FAIL (Dominated)** |
| `F_qwen_cascade` vs `A_best_conventional` | ALL (50) | `(6, 0, 44, 0)` | `-88.00` | `[-96.0, -78.0]` | `<0.0001` | `-477.0%` | **FAIL (Dominated)** |
| `F_basil_cascade` vs `A_best_conventional` | `lean_proofs` (16) | `(6, 0, 10, 0)` | `-62.50` | `[-87.5, -37.5]` | `0.0020` | `-127.5%` | **FAIL (Dominated)** |
| `G_qwen_hybrid` vs `A_best_conventional` | `lean_proofs` (16) | `(6, 0, 2, 8)` | `-12.50` | `[-31.25, 0.0]` | `0.5000` | `-131.2%` | **FAIL (Dominated)** |

### D.5 Mechanistic Failure Taxonomy: Native Recurrence Stabilizes Schema, Not Global Search

Single-shot schema-adherence breakdown on `Basil-1B-TSD` (`K=1 -> K=2 -> K=4`) reveals what trained recurrence actually computes on unseen certificate tasks:

| Family | `Basil-TSD K=1` (14 layers, `892 ms`) | `Basil-TSD K=2` (19 layers, `1,043 ms`) | `Basil-TSD K=4` (29 layers, `1,538 ms`) | Certified Solves |
|---|---|---|---|---:|
| `graph_coloring` (`n=16`) | `0/16` schema-valid (`10` bad len, `6` parse fail) | `0/16` schema-valid (`13` bad len, `2` parse fail) | **`15/16 (93.8%)`** schema-valid (`15` edge conflict, `0` parse fail) | `0/16` |
| `subset_sum` (`n=18`) | `9/18 (50.0%)` valid distinct-index lists | `9/18 (50.0%)` valid distinct-index lists | **`14/18 (77.8%)`** valid distinct-index lists (`1` parse fail) | `0/18` |
| `lean_proofs` (`n=16`) | `5/16 (31.3%)` clean (`11` forbidden `sorry`/`import`) | `9/16 (56.3%)` clean (`7` forbidden) | **`13/16 (81.3%)`** clean kernel checks (`3` forbidden) | `0/16` |

Similarly on `Qwen3-0.6B graph_coloring`, training-free Euler `K=2` shifted `15/16` quoted-string rejections (`invalid_color_at_0`) into unquoted integer arrays (`12` `invalid_color_at_3`, `4` `edge_conflict`), confirming recurrence alters surface formatting/local structure without delivering global constraint satisfaction.

---

## Phase E: Controller Economics, Monitorability & EvalMath / FSI-01 Receipts

- **Three-Clock & No-Refund Controller Validation:** `BoundedSearchController` enforced hard wall watchdogs, full-identity `REJECT` deduplication (`12` redundant checks eliminated in `F_basil_tsd_cascade`, `6` in `F_basil_cascade`, `4` in `C_qwen_k1_resample`), zero refunds on rejected/unparsed attempts, and zero `UNKNOWN` caching.
- **Monitorability Coefficient $\mathfrak{M}_\lambda(Z)$ (In-Sample vs. Held-Out 5-Fold CV, [phase_d_e_analysis.json](file:///E:/loop-utility-02/research/loop_utility_02/receipts/phase_d_e_analysis.json)):**
  - Across all 5 pure neural/recurrent escalation pairs (`C/F_qwen`, `E/F_basil`, `F_basil_tsd` over `K=1`), $V_{\text{oracle}} = V_{\text{static}} = 0.0$ (zero switch headroom $\implies \mathfrak{M}_\lambda(Z) = \bot$, realizing the exact degenerate-denominator case proven in `LoopUtility02.lean`).
  - For `G_qwen_hybrid` over `B_qwen_k1_single` (`36` gains, `0` regressions), static always-repair yields $V_{\text{static}} = 0.72$ (`0.7161`, `0.7102`, `0.7003` at $\lambda = 0.02, 0.05, 0.10$), while lightweight step-0 logit features (`first_margin`, `mean_margin`, `min_margin`, `mean_entropy`, `n_tokens`) yield **`M_insample = 0.0000` and `M_heldout = 0.0000`** across every $\lambda > 0$. No expensive spectral probes are justified.
- **EvalMath `preflight.py --report --strict` & FSI-01 Bridge Receipts:**
  - All 6 primary contrasts (`qwen_cascade_vs_resample`, `qwen_hybrid_vs_conventional`, `basil_cascade_vs_resample`, `basil_k4_vs_k1`, `basil_cascade_vs_conventional`, `basil_tsd_cascade_vs_resample`) returned `returncode = 2`, **`verdict = NO_POSITIVE_PILOT_SIGNAL`**, **`statistical_gate = BLOCKED`**, **`compute_allocation_verdict = REDESIGN_INTERVENTION`** (`receipts/evalmath_preflight_*.json`).
  - `research_gym/scripts/evalmath_fsi_gate.py` scored all 6 contrasts (`returncode = 0`, `receipts/fsi_report_*.json`) with exact rational effects (`0`, `-4/25`, `-1/50`, `0`, `-22/25`, `0`) under explicitly declared development provenance (`hypothesis_preregistered = false`, `sealed_readout = false`).

---

## Claim-Level Evidence Verdicts

| Claim ID | Statement | Evidence Class | Verdict | Backing Receipt / Artifact |
|---|---|---|---|---|
| **C1** | Soundness, resource conservation, baseline preservation under complete checks, incomplete-checker abstention obstruction, Smith's rule, Bellman optimality, and correlated/budgeted greedy & RK2 counterexamples hold mathematically. | **Class I (Machine-Checked General Theorems)** | **PROVEN** | [LoopUtility02.lean](file:///E:/loop-utility-02/research/loop_utility_02/lean/LoopUtility02.lean) (`13` Lean 4.36.0 theorems, `0` `sorry`, `0` custom axioms) |
| **C2** | Exhaustive small-domain finite preflight (`150` graphs, `1,092` subset-sum, `21,447` checks, `243` histories, `24`-perm Smith's rule) reproduces committed witness exactly. | **Class II (Exact Finite Witness)** | **VERIFIED** | [exact_preflight_py_receipt.json](file:///E:/loop-utility-02/research/loop_utility_02/exact_preflight_py_receipt.json) (`SHA256: 7ae4b147...`) |
| **C3** | Conventional symbolic solvers dominate `graph_coloring`, `exact_cover`, `constrained_scheduling`, and `synthetic_sat` at all tested scales (`0.1–26 ms`), while `subset_sum` (`n>=24`, $\Gamma \ge 9,155$) and `lean_proofs` (`33–67%` tactic solve) exhibit real asymmetry/headroom. | **Class III (CPU Empirical Audit)** | **SUPPORTED (Dev Scale)** | [phase_c_asymmetry_audit.json](file:///E:/loop-utility-02/research/loop_utility_02/receipts/phase_c_asymmetry_audit.json) |
| **C4** | Frozen `Qwen3-0.6B` and native-recurrent `Basil-1B` / `Basil-1B-TSD` fail to beat conventional search or matched `K=1`/`K=4` resampling in live RTX 3050 certificate search (`0–2%` pure neural vs `88%` conventional; neural-first hybrid loses `-16 pp`, `+314%` cost). | **Class IV (Live GPU Dev Experiment)** | **NEGATIVE RESULT SUPPORTED** | [phase_d_e_analysis.json](file:///E:/loop-utility-02/research/loop_utility_02/receipts/phase_d_e_analysis.json), `phase_d_*.jsonl`, EvalMath `preflight` + FSI-01 |
| **C5** | Native trained recurrence (`K=1 -> K=4`) in `Basil-1B-TSD` strongly improves certificate schema/syntax adherence (`0% -> 93.8%` coloring, `50% -> 77.8%` subset sum, `31.3% -> 81.3%` clean Lean) without enabling global constraint solving. | **Class IV (Live GPU Mechanistic Diagnostic)** | **OBSERVED (Dev Cohort)** | [phase_d_basil_tsd.jsonl](file:///E:/loop-utility-02/research/loop_utility_02/receipts/phase_d_basil_tsd.jsonl) |
| **C6** | No confirmation compute should be allocated to unguided frozen or general-SFT `0.6B–1B` recurrent proposal search; TraceFixer must route symbolic-first and enforce inert sanitization. | **Class V (Architecture & Spend Policy)** | **RECOMMENDED** | [TRACEFIXER_CONTRACT.md](file:///E:/loop-utility-02/research/loop_utility_02/TRACEFIXER_CONTRACT.md) |

---

## Actual Compute Expenditure

| Stage / Lane | Device | Wall Time | Peak VRAM | Receipts / Rows |
|---|---|---:|---:|---:|
| Phase A Lean 4 + Exact Preflight | CPU | `~3s` | `0 MiB` | `13` theorems, `21,447` exact checks |
| Phase C 6-Family Asymmetry Audit | CPU | `~55s` | `0 MiB` | `phase_c_asymmetry_audit.json` |
| Phase D Lane 1: `conventional` (Arm A) | CPU | `70.7s` | `0 MiB` | `94` rows (`56` roots) |
| Phase D Lane 2: `Qwen3-0.6B-BF16` (Arms B–G) | RTX 3050 4 GB | `1,595.9s` (`26.6 min`) | `1,592 MiB` | `280` rows (`56` roots × `5` arms) |
| Phase D Lane 3: `Basil-1B-BF16` (Arms E–F) | RTX 3050 4 GB | `996.1s` (`16.6 min`) | `2,230 MiB` | `280` rows (`56` roots × `5` arms) |
| Phase D Lane 4: `Basil-1B-TSD-BF16` (Arms E–F) | RTX 3050 4 GB | `1,043.5s` (`17.4 min`) | `2,230 MiB` | `280` rows (`56` roots × `5` arms) |
| **Total Campaign Compute** | **Local Only (0 Paid APIs)** | **`~63 min` active compute** | **`2,230 MiB` max** | **`934` live tournament rows + all audits** |

---

## Strategic Recommendations

### For TraceFixer (Commercial Architecture)
1. **Route Symbolic-First, Never Small-Neural-First:** Always allocate the initial `50–250 ms` budget to specialized conventional solvers / static analyzers / fast tactic prefixes. Never pay a `1–3s` small-model front-end latency tax on problems solvable symbolically (`G_qwen_hybrid` proved neural-first costs `+314%` latency and `-16 pp` accuracy).
2. **Adopt the `LSA-02CSP` Contract ([TRACEFIXER_CONTRACT.md](file:///E:/loop-utility-02/research/loop_utility_02/TRACEFIXER_CONTRACT.md)):** Enforce immutable `SpecIdentity`, strictly inert candidate parsing + pre-kernel security sanitization, full-identity `REJECT` deduplication with zero refunds, non-cached `UNKNOWN` retries, hard wall-clock watchdogs, and explicit separation of **Specification Coverage** from **Certificate Validity**.
3. **Gate Neural Escalation on Proven Residual Competence:** Enable neural proposal escalation only on workflow classes where conventional solvers are incomplete (e.g., open-ended code patch synthesis or hard formal proofs) **and** a domain-trained model clears $p_0 \ge 10\%$ on the conventional-unsolved residual set.

### For DataGoblin (Future Recurrent Model Training Objectives)
General chat/code uniform-depth looping (`Basil-1B`, `Basil-1B-TSD`) teaches recurrent depth to fix **syntax and formatting** (`0% -> 93.8%` schema validity), NOT **global search**. Future DataGoblin recurrent models targeting certified proposal search should train with:
1. **Verifier-Conditioned Iterative Refinement (History-Aware Recurrence):** Train recurrent iterations or multi-turn latent state transitions directly on `(specification, prior_proposal, structured_verifier_diagnostic) -> repaired_proposal`, so rejected proposals provide directional constraint-violation signal rather than blind resampling.
2. **Pass@k / Diversity-Regularized Trajectory Objectives:** Penalize mode collapse across distinct latent initializations `s_0` (addressing the `0.74–0.77` diversity ratio and `12` duplicate collisions observed on `Basil-1B-TSD`) so extra search budget explores orthogonal basins.
3. **Explicit Search-State Compression & Domain-Specific Proof Corpora:** Train recurrent layers on intermediate solver states (unit propagation, partial conflict graphs, Lean 4 tactic goal states) so extra loop iterations perform genuine constraint propagation rather than surface formatting.
4. **Adaptive Depth Supervision (`K`-Calibrated Halting):** Align loop depth `K` with problem difficulty so `K=1, 2` stops failing basic format constraints and cascades (`K=1 -> K=2 -> K=4`) do not waste budget on malformed low-`K` outputs.
