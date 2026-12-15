# LOOP-UTILITY-01: Resolving the Training-Free Recurrence Lottery

> **Publication scope amendment (2026-12-15):** [PUBLICATION_SCOPE.md](PUBLICATION_SCOPE.md) supersedes broader mathematical, empirical and verifier-economic interpretations in this historical document. Original receipts are preserved.

**Consolidated Technical Report (Phases A–H)**  
**Repository:** `MoralityLabAI/LoopedTransformers` | **Branch:** `research/loop-utility-01` | **Draft PR:** `#502`  
**Starting Commit:** `21eec8939c21b5acdf2a6973e62b246822667e1a`  
**Confirmation Status:** **BLOCKED / UNOPENED** (EvalMath `preflight.py --strict`: `statistical_gate = BLOCKED` on all unverified contrasts; sealed ARG-03 cohorts untouched).

---

## Executive Resolution

**Research Question:** Does training-free transformer recurrence admit a computationally economical, generalizable policy for predicting when additional latent computation will improve or damage an answer?

**Verdict (Scoped Strictly by Evidence Class):**

1. **Mathematical & Information-Theoretic Obstruction (Class I — Lean 4.36.0 Kernel Proofs, 24 Theorems, 0 `sorry`, 0 Custom Axioms):**
   - Selectivity gain over the best feature-free static schedule (`baseline` or `always-loop`) is bounded above by the exact **Total-Variation Selectivity Ceiling** (`binary_selectivity_tv_ceiling`):
     $$V_Z - V_{\text{static}} \le \min(P, N)\,\mathrm{TV}(P_+, P_-) \le \pi_{\text{churn}}\sqrt{\frac{1}{2}\,I(Z;\,U \mid u \neq 0)}.$$
     A feature that detects *instability* (`|u| = 1`) without separating the *sign* of the flip (`u = +1` vs `u = -1`) contributes **zero** selectivity gain (`V_Z = V_static`).
   - Acquiring a richer observation `Z_2` at incremental compute cost `c_2 - c_1` is **provably net-harmful** (`costed_observation_obstruction`) whenever `c_2 - c_1 > V_oracle - V_{Z_1}`, even if `Z_2` were an omniscient label oracle.
   - Damped Euler recurrence `R_K[U]` strictly dominates naive repetition `U^K` in worst-case endpoint growth (`(1 + L/K)^K < (1 + L)^K`, `damped_strictly_beats_naive`), yet its displacement `(M/L)((1 + L/K)^K - 1 - L)` **increases monotonically with `K`** toward the continuous ODE flow `exp(F_U)` — and higher-order RK2 moves *even further* from the discrete trained map `U`.

2. **Empirical Resolution on Frozen Checkpoints Without External Verification (Class V — Development-Only Receipts, `Qwen3-0.6B` BF16 `n = 288` roots & `Qwen3-4B` parity-audited INT8-WO `n = 192` roots):**
   - **No tested unverified internal feature family delivers a generalizable, compute-economical gain over the best static baseline.**
   - On `Qwen3-0.6B` (`[12, 15]`, `n = 288`, base `41.32%`), every unconditional arm lost accuracy (`-1.74%` to `-7.99%`) despite `7.3%–29.5%` churn (`q = n01 / (n01 + n10) = 33%–45%`). The empirical displacement ordering matched Phase A theory identically (`anchored 5.41 < euler_k2 10.82 < euler_k3 13.43 < euler_k4 14.79 < rk2_k2 19.27 < naive_k2 34.65`). In-family CV8 gains on `euler_win_k2` (`residual_geometry` `+1.74%`, `pre_conf_res_weight` `+1.39%`) **collapsed under Leave-One-Family-Out (`LOFO`) to `-0.35%` and `-1.39%`** (`Churn-Sign AUROC = 0.269`), exposing a task-family confounder rather than a generalizable signed-utility signal.
   - On `Qwen3-4B` (`[15, 18]`, `n = 192`, base `55.73%`), churn contracted ~5× (`1.6%–6.2%`, with `knowledge_mc` at `98.4%` and `0.0%` churn on all damped arms). Every whole-window arm remained net-negative (`-0.52%` to `-3.12%`) with **oracle headroom `<= +1.56%` — strictly below the `+2.00%` provisional meaningful floor even for an omniscient oracle**. Layer-mode `euler_lay_k3` was net-positive (`+2.08%`, `7/3`, McNemar `p = 0.344`), demonstrating window-vs-layer non-equivalence at 4B scale. Crucially, across **all 64 `(arm, feature_family)` pairs** tested on `Qwen3-4B` (`4` arms × `16` feature sets), **zero selectors beat the best feature-free static policy (`NetS <= 0.00%` for 64/64)**. Baseline confidence exhibited high AUROC for *both* repairs (`0.68–0.84`) and regressions (`0.65–0.89`), confirming **instability detection with signed-utility blindness** (`Churn-Sign AUROC = 0.037–0.375`).
   - **Phase F Spectral / Transcendgram Stop Decision:** Adding Fourier, Transcendgram trajectory width, low-rank DMD non-normality, certified bounds, or observability probes to `(confidence + residual_geometry)` failed to justify its compute cost across all 4 `Qwen3-4B` arms (strictly lowering `V(0.005)`) and across almost all `Qwen3-0.6B` arms (Fourier lift `0.000` at `+11.7` to `+20.0` extra layers). **Stop scaling unverified spectral probes.**

3. **Two Mechanisms That *Do* Break the Training-Free Lottery (Class V & Class VI):**
   - **Mechanism 1 — Recurrence Training (`Phase G`, `Basil-1B` & `Basil-1B-TSD`, native BF16 `n = 192`):** Training weights explicitly for recurrence (`P2 C5^K D7`, `K <= 4`) flips the beneficial churn rate `q` from `~33%` (frozen) to **`80.8%–93.8%`**, yielding statistically significant static gains from `K=1` to `K=4` (`Basil-1B`: `32.8% -> 41.1%`, `+8.33%`, `21/5`, `p = 0.0025`; `Basil-1B-TSD`: `32.3% -> 39.6%` at `K=2`, `+7.29%`, `15/1`, `p = 0.0005`) with contractive fixed-point trajectories (`step_contraction_ratio -> 0.196`). However, once extrapolated beyond `train_max_loops = 4` (`K=4 -> K=8`), churn reverts to symmetric/negative (`q = 40%–50%`) and signed-utility blindness returns (`Churn-Sign AUROC = 0.125–0.484`). Moreover, naive coda-based adaptive stopping on `Basil-1B` is **Pareto-dominated by static `K=3`/`K=4`** because each intermediate `D7` coda costs `7` layers vs `5` layers per `C5` core step.
   - **Mechanism 2 — Sound External Verification (`Phase H`, TraceFixer Demo):** On independently verifiable arithmetic and symbolic tasks, replacing unverified neural gating with **verifier-gated escalation and rollback** reverses the sign of training-free recurrence at *both* scales with **zero regressions (`n10 = 0`)**:
     - `Qwen3-0.6B` (`n = 192`): unverified loop `0.00%` (`15/15`) vs TraceFixer single-arm **`+7.81%` (`15/0`, 31% fewer extra layers)** and cascade **`+8.85%` (`17/0`)**.
     - `Qwen3-4B` (`n = 128`): unverified loop `-0.78%` (`2/3`) vs TraceFixer single-arm **`+1.56%` (`2/0`)** and cascade **`+5.47%` (`7/0`)**.

---

## 1. Evidence-Class Taxonomy

All claims in this report belong to one of six strictly separated evidence classes:

| Class | Label | Verification Standard | Permitted Claims |
| --- | --- | --- | --- |
| **I** | General Mathematical Theorems | Lean 4.36.0 kernel (`LoopUtility01.lean`), `#print axioms`, 0 `sorry` | Universal algebraic, order-theoretic, and DP inequalities |
| **II** | Exact Finite Witnesses | Exact `Fraction` / `BigInt` (`exact_witness_extended.py`, `transcendgram_spectral_theory.py`) | Exhaustive finite-domain verification & counterexample constructions |
| **III** | Analytic Corollaries | Classical Pinsker / information-theoretic derivation (`math_audit.md`) | Upper bounds linking TV, mutual information, and selectivity |
| **IV** | Native Qualification | CPU/GPU `K=1` parity, double replay, KV transaction checks (`cpu_qualify_qwen3_0p6b.py`) | Implementation fidelity, deterministic replay, exact visit counts |
| **V** | Development Empirical Receipts | Fresh 3-family roots (`n = 288` / `n = 192`), CV8 & LOFO, EvalMath `preflight.py --strict` | Directional development findings, confound diagnosis, negative results |
| **VI** | Verifier-Scoped Demo | Deterministic external verifiers on benign arithmetic/symbolic workflows (`tracefixer_demo.py`) | Reliability strictly under sound, available external verification |

---

## 2. Phase A: Independent Mathematical Audit & Lean 4 Formalization

### 2.1 Audit of `docs/lsa_training_free_utility_v0.md`
Full line-by-line audit is recorded in [`math_audit.md`](math_audit.md). Six core findings:

1. **A1 (`K=1` Identity & Tuple Preservation):** Leaving `A = (S, Phi, w, rho, g, sigma, pi)` untouched and layering inference recurrence in `R = (A_pre, theta_star, Xi, E_eval)` preserves all LSA-02 hashes and `kappa_g` training semantics.
2. **A2 (Lie-Trotter Window vs Layer Non-Equivalence):** Whole-window Euler integrates `F_{U_I} = U_b o U_a - id`, converging to `exp(F_{U_I})`, whereas layer-mode Euler integrates `F_{U_a}` then `F_{U_b}`, converging to `exp(F_{U_b}) o exp(F_{U_a})`. They differ by both commutator `[F_{U_a}, F_{U_b}]` and composition distortion. Empirically confirmed at 4B scale (`euler_win_k3 = -1.04%` vs `euler_lay_k3 = +2.08%`).
3. **A3 (Stage-0 Free Anchor Reuse):** Because stage `j = 0` of `R_K[U](z_0)` already computes `U(z_0)`, caching it in one `B x S x d` scratch buffer computes `H_{K,beta}[U](z_0) = beta U(z_0) + (1 - beta) z_K` in **`K * m` layer evaluations instead of `(K + 1) * m`**. Verified `0.0` max diff on `Qwen3-0.6B` CPU (`32` vs `36` layers).
4. **A4 (Theorem U1 Directionality & RK2 Paradox):** The U1 displacement ceiling `(M/L)((1 + L/K)^K - 1 - L)` strictly *increases* with `K` toward the continuous ODE flow `(M/L)(e^L - 1 - L)`. Higher-order RK2 midpoint integration tracks the continuous ODE flow even more closely, producing *larger* displacement from the discrete 1-step trained map `U` than Euler at the same `K`. Confirmed empirically on both `Qwen3-0.6B` (`19.27` vs `10.82`) and `Qwen3-4B` (`17.15` vs `11.31`).
5. **A5 (Strict Damped-over-Naive Dominance):** For every `K >= 2` and `L >= 1`, `(1 + L/K)^K < (1 + L)^K` strictly (`damped_strictly_beats_naive`), explaining why naive repetition explodes exponentially while damped Euler stays uniformly bounded by `e^L`.
6. **A6 (Logit-Margin Certificate Scope):** Factor `2` in `2 H ||E_K(z)|| < m(z)` is tight under `ell_infty`-Lipschitz class logits; local point-Jacobian estimates at `U(z)` are diagnostics rather than uniform segment certificates (empirically confirmed: `margin_cert_safe` still flipped on `22.7%–45.5%` of safe-flagged `Qwen3-0.6B` cases and `4.3%` of `Qwen3-4B` cases).

### 2.2 Lean 4 Kernel Verification & Axiom Audit (Class I)
Source: [`lean/LoopUtility01.lean`](lean/LoopUtility01.lean) | Receipt: [`lean/lean_compile_receipt.txt`](lean/lean_compile_receipt.txt)  
Compiler: `Lean 4.36.0` (`LEAN_EXIT=0`, `2.99s`, core `Init` only, 0 external packages, 0 warnings, 0 `sorry`, 0 custom axioms).

| Group | Lean 4 Theorems Formalized (24 Total) | Axioms Used |
| --- | --- | --- |
| **Paired Transition Identities** | `paired_count_partition`, `paired_signed_utility_sum`, `paired_churn_sum`, `paired_accuracy_and_oracle_identities` | `[propext, Quot.sound]` |
| **Multi-Action Optimality** | `multi_action_oracle_optimality`, `baseline_zero_implies_oracle_nonneg`, `optimal_feature_constrained_selection`, `VFeatureOpt_nonneg_with_baseline` | `[propext, Classical.choice, Quot.sound]` |
| **Irreducible Regret & TV Ceiling** | `multi_action_irreducible_regret_decomp`, `binary_irreducible_regret_exact`, `observational_equivalence_regret_obstruction`, `binary_selectivity_tv_ceiling` | `[propext, Quot.sound]` (+ `Classical.choice` for max/if) |
| **Blackwell, Refinement & VoI** | `blackwell_garbling_monotonicity`, `partition_refinement_monotonicity`, `sufficient_statistic_invariance`, `costed_observation_obstruction` | `[propext, Classical.choice, Quot.sound]` |
| **Endpoint Bounds & Margins** | `endpoint_displacement_U1`, `endpoint_displacement_L0_and_K1`, `damped_strictly_beats_naive`, `anchored_endpoint_displacement`, `logit_margin_preservation`, `anchored_logit_margin_preservation` | `[propext, Quot.sound]` (+ `Classical.choice` for norms) |
| **Finite Witness & Bellman DP** | `exact_finite_witnesses` (**0 axioms**), `bellman_optimality_and_baseline_dominance` | `[]` / `[propext, Classical.choice, Quot.sound]` |

### 2.3 Extended Exact Finite Witnesses (Class II)
Source: [`exact_witness_extended.py`](exact_witness_extended.py) | Receipt: [`exact_witness_extended_receipt.json`](exact_witness_extended_receipt.json) — **PASS**.
- Replayed all original remote-pinned checks identically in exact `fractions.Fraction`: `1,364` binary tables, `112,344` gate/cost pairs, `4,092` feature-partition checks, `8,316` affine endpoint checks.
- Extended checks: `4,092` exact regret identity checks (`V_oracle - V_Z = sum_z min(P_z, N_z)`), `4,092` TV selectivity ceiling checks, `1,302` Pinsker rate-distortion checks, `250` multi-action Blackwell garbling & costed-VoI obstruction checks, scalar integrator ordering (`base=2 < anchored=17/8 < euler=9/4 < rk2=5/2 < naive=4`), and exhaustive 27-policy verification of the budgeted Bellman DP (`V*(3, s0) = 1/20 > 0 > -1/10`).

---

## 3. Phase B: Extended Inference-Controller Algebra

Documents: [`docs/lsa_inference_controller_v1.md`](../../docs/lsa_inference_controller_v1.md), addendum in [`docs/lsa_training_free_utility_v0.md`](../../docs/lsa_training_free_utility_v0.md), implementation in [`lsa/retrofit.py`](../../lsa/retrofit.py), unit tests in [`tests/test_lsa_retrofit_controller.py`](tests/test_lsa_retrofit_controller.py) (6/6 pass).

- **Canonical Tuple Preserved:** `A = (S, Phi, w, rho, g, sigma, pi)` and all existing `algebra_hash`, `model_hash`, `run_hash`, and gradient-visibility symbols (`g`, `kappa_g`) are untouched (`91/91` core algebraic tests in `tests/test_lsa*.py` pass).
- **Controller Object:** $\mathcal K = (\mathcal Z, \mathcal A, \nu, d, \ell)$ specifies observable information cuts (`Z_pre`, `Z_mid`, `Z_post`, `Z_ver`), admissible action schedules `A` (mandatory zero-cost baseline `a_0`), explicitly costed observation actions `nu` (treating coda evaluation as a costed probe), decision policy `d`, and compute-weighted objective $\ell(a, o) = u_a - \lambda \Delta C(a, o)$.
- **Three Orthogonal Clocks & No-Refund Rollback:** `(t_rec, t_obs, t_ver)` separate latent recurrence steps, internal neural probes, and external verification calls. `TrajectoryControllerRuntime` enforces shared-prefix preservation, isolated branch forking/rollback without refunding expended clocks or compute, and strict **authority membrane protection**: neural coda/probe observations (`t_rec`, `t_obs`) can *never* modify certified candidate sets (`modifies_authority=True` with `verifier_cost=0` raises `ValueError`).
- **Budgeted Bellman DP:** `FiniteBellmanMDP` implements exact rational finite-horizon DP over `(remaining_budget, observable_state)` matching Lean theorem `bellman_optimality_and_baseline_dominance`.

---

## 4. Phase C: Native Instrumentation & Qualification (Class IV)

Wrapper: [`wrapper.py`](wrapper.py) | Benchmarks: [`benchmarks.py`](benchmarks.py) | Features: [`features.py`](features.py) | CPU Script: [`cpu_qualify_qwen3_0p6b.py`](cpu_qualify_qwen3_0p6b.py) | Receipt: [`receipts/cpu_qualification_qwen3_0p6b.json`](receipts/cpu_qualification_qwen3_0p6b.json).

- **Supported Operators:** Unmodified baseline, naive repeated window, damped Euler window-mode, damped Euler layer-mode, anchored Euler with exact stage-0 anchor reuse (`beta in [0, 1]`), RK2 midpoint, adaptive residual-step early termination, costed intermediate coda readouts, batched multi-arm coda (`run_coda_batched`), and per-row symmetric INT8 weight-only quantization (`Int8WOLinear`).
- **Fresh 3-Family Independently Verifiable Suite:** `arithmetic_chain` (multi-step exact arithmetic), `symbolic_state` (deterministic state machine / register updates), and `knowledge_mc` (benign factual 4-way MC). `96` roots/family = `288` unique roots (`0` root collisions; `suite_sha256 = 3d90bd13...` for `n=288`, `844190f9...` for `n=192`). Deterministic AST/interpreter external verifiers (`verify_item_choice`) validated `100%` true-positive / `0%` false-positive on all distractors.
- **CPU Qualification on Real `Qwen3-0.6B` (FP32) — PASS:**
  - `K=1` native parity across all 3 families: `max_native_abs_diff <= 1.05e-5` (threshold `1e-4`), exact argmax match, exact `28` layer visits.
  - Deterministic double replay: `max_replay_abs_diff = 0.0` on all 3 prompts.
  - Stage-0 anchor reuse parity: `max_abs_diff = 0.0`, reducing total layer visits from `36` to `32`.
  - Independent KV-cache transaction qualification (`kv_snapshot_restore` and `kv_first_commit`): `K=1` greedy generation matched `model.generate(..., use_cache=True)` token-for-token (`[17607, 16141, 510]`); `K=2` preserved exact KV sequence length with `9` snapshots taken and zero cache pollution.
- **Unit Regression Suite:** `17/17` tests in [`tests/`](tests/) pass (`16.64s`).

---

## 5. Phase D: Local GPU Empirical Results (Class V — Development Only)

### 5.1 Hardware & Precision Disclosure
- **Local GPU:** NVIDIA GeForce RTX 3050 Laptop GPU (`4,096 MiB` VRAM), 24 GB host RAM, 12 logical CPUs. **An RTX 5080 16 GB is not attached to this host** (verified via `nvidia-smi` and network status); existing idle GPU process PID `22024` (`177 MiB`, `0%` util) was left untouched.
- **`Qwen3-0.6B` (`28` layers, `d = 1024`):** Executed in **native BF16** on RTX 3050 (`peak_torch_allocated_mib = 1473.32 MiB`, GPU `K=1` parity `0.00e+00`, `n = 288` primary roots on `[12, 15]` + `n = 96` roots each on `[8, 11]`, `[16, 19]`, `[20, 23]`).
- **`Qwen3-4B` (`36` layers, `d = 2560`):** Executed locally via **parity-audited CPU-streamed per-row symmetric INT8 (`int8_wo_cpu`)** with GPU-resident 4-layer window and batched coda (`peak_torch_allocated_mib = 2623.46 MiB`, `n = 192` primary roots on `[15, 18]` + `n = 48` roots each on `[11, 14]` and `[19, 22]`). Prior to the sweep, a 3-family layer-streamed native BF16 reference audit (`142.6s`) verified **`1.0` argmax agreement** (`bf16_vs_int8_max_abs_logit_diffs = [0.5, 0.5, 0.25]`), exact `K=1` wrapper parity (`0.00e+00`), and `1`-ULP BF16 batched-coda parity (`0.125`, exact argmax match). Native BF16 replication on an RTX 5080 requires only `--quant none` on [`run_qwen3_4b_study.py`](run_qwen3_4b_study.py).

### 5.2 Complete Primary-Window Results — `Qwen3-0.6B` (`[12, 15]`, `n = 288` roots, Native BF16)

Base accuracy = `41.32%` (`119/288`). Root-macro and case-weighted effects are identical (1 case per unique root).

| Arm | `(n00, n01, n10, n11)` | Cand Acc | Net Δ | Churn | `q = n01/churn` | Oracle+ | Mean Disp | McNemar `p` | Layers | ms/case |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `anch_win_k2_b05` | `(161, 8, 13, 106)` | 39.58% | -1.74% | 7.29% | 38.1% | +2.78% | 5.41 | 0.3833 | 32.0 | 73.9 |
| `anch_win_k3_b05` | `(158, 11, 20, 99)` | 38.19% | -3.12% | 10.76% | 35.5% | +3.82% | — | 0.1496 | 36.0 | 90.0 |
| `euler_lay_k2` | `(155, 14, 27, 92)` | 36.81% | -4.51% | 14.24% | 34.1% | +4.86% | — | 0.0596 | 32.0 | 77.4 |
| `euler_lay_k3` | `(153, 16, 31, 88)` | 36.11% | -5.21% | 16.32% | 34.0% | +5.56% | — | 0.0400 | 36.0 | 92.4 |
| `naive_win_k2` | `(151, 18, 33, 86)` | 36.11% | -5.21% | 17.71% | 35.3% | +6.25% | 34.65 | 0.0489 | 32.0 | 71.3 |
| `euler_win_k2` | `(151, 18, 36, 83)` | 35.07% | -6.25% | 18.75% | 33.3% | +6.25% | 10.82 | 0.0198 | 32.0 | 73.5 |
| `euler_win_k3` | `(147, 22, 39, 80)` | 35.42% | -5.90% | 21.18% | 36.1% | +7.64% | 13.43 | 0.0396 | 60.0* | 182.8 |
| `euler_win_k4` | `(146, 23, 41, 78)` | 35.07% | -6.25% | 22.22% | 35.9% | +7.99% | 14.79 | 0.0328 | 40.0 | 104.7 |
| `euler_win_k4_adapt005` | `(146, 23, 41, 78)` | 35.07% | -6.25% | 22.22% | 35.9% | +7.99% | 14.79 | 0.0328 | 40.0 | 105.4 |
| `naive_win_k3` | `(131, 38, 47, 72)` | 38.19% | -3.12% | 29.51% | 44.7% | +13.19% | — | 0.3855 | 36.0 | 86.3 |
| `rk2_win_k2` | `(140, 29, 52, 67)` | 33.33% | **-7.99%** | 28.12% | 35.8% | +10.07% | 19.27 | **0.0140** | 40.0 | 104.4 |

*\*`euler_win_k3` includes 2 costed intermediate coda readouts (`+24` coda layers) for `Z_mid` trajectory telemetry.*

**Per-Family Asymmetry (`Qwen3-0.6B`, `[12, 15]`, `n = 96` each):**
- `knowledge_mc` (base `62.5%`): catastrophic regressions under `euler_win_k2` (`-18.75%`, `3/21`), `rk2_win_k2` (`-19.79%`, `7/26`), `euler_lay_k3` (`-14.58%`, `5/19`); `naive_win_k3` produced `39.6%` symmetric churn (`19/19`, `0.00%` net, `+19.8%` oracle headroom).
- `arithmetic_chain` (base `34.4%`): uniformly negative (`-1.04%` to `-6.25%`, `n01 = 2..12`, `n10 = 3..18`).
- `symbolic_state` (base `27.1%`): positive under `euler_win_k2` (`+6.25%`, `13/7`), `euler_lay_k3` (`+4.17%`, `9/5`), and anchored arms (`+2.08%`), negative under naive (`-3.12%`) and RK2 (`-2.08%`).

**Secondary Windows (`Qwen3-0.6B`, `n = 96` each, base `41.67%`):**
- `[8, 11]`: `euler_win_k2/k3` `+4.17%` (`13/9`, `14/10`) vs **catastrophic naive collapse**: `naive_win_k2` **`-10.42%`** (`18/28`, `47.9%` churn) and `naive_win_k3` **`-13.54%`** (`17/30`, `49.0%` churn, `75.0%` conditional regression rate!).
- `[16, 19]`: all arms negative (`-1.04%` to `-6.25%` Euler; **`-12.50%`** `naive_win_k2` `10/22`, **`-9.38%`** `naive_win_k3` `18/27`).
- `[20, 23]`: low churn (`2.1%–13.5%`), `euler_win_k2/k3` `+2.08%` (`5/3`, `7/5`), naive `-3.12%` / `-2.08%`.

### 5.3 Complete Primary-Window Results — `Qwen3-4B` (`[15, 18]`, `n = 192` roots, Parity-Audited INT8-WO)

Base accuracy = `55.73%` (`107/192`: `arithmetic_chain 34.4%`, `symbolic_state 34.4%`, `knowledge_mc 98.4%`).

| Arm | `(n00, n01, n10, n11)` | Cand Acc | Net Δ | Churn | `q = n01/churn` | Oracle+ | Mean Disp | McNemar `p` | Layers | ms/case |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `anch_win_k2_b05` | `(84, 1, 2, 105)` | 55.21% | -0.52% | 1.56% | 33.3% | +0.52% | 5.65 | 1.0000 | 40.0 | 161.2 |
| `anch_win_k3_b05` | `(84, 1, 2, 105)` | 55.21% | -0.52% | 1.56% | 33.3% | +0.52% | — | 1.0000 | 44.0 | 211.1 |
| `euler_win_k2` | `(83, 2, 3, 104)` | 55.21% | -0.52% | 2.60% | 40.0% | +1.04% | 11.31 | 1.0000 | 40.0 | 160.0 |
| `euler_win_k3` | `(83, 2, 4, 103)` | 54.69% | -1.04% | 3.12% | 33.3% | +1.04% | 13.15 | 0.6875 | 61.0* | 208.4 |
| `euler_win_k4` | `(83, 2, 5, 102)` | 54.17% | -1.56% | 3.65% | 28.6% | +1.04% | 13.95 | 0.4531 | 48.0 | 258.4 |
| `euler_win_k4_adapt005` | `(83, 2, 5, 102)` | 54.17% | -1.56% | 3.65% | 28.6% | +1.04% | 13.95 | 0.4531 | 48.0 | 266.5 |
| `rk2_win_k2` | `(82, 3, 7, 100)` | 53.65% | -2.08% | 5.21% | 30.0% | +1.56% | 17.15 | 0.3438 | 48.0 | 258.4 |
| `naive_win_k2` | `(82, 3, 7, 100)` | 53.65% | -2.08% | 5.21% | 30.0% | +1.56% | 23.34 | 0.3438 | 40.0 | 157.2 |
| `naive_win_k3` | `(82, 3, 9, 98)` | 52.60% | **-3.12%** | 6.25% | 25.0% | +1.56% | — | 0.1460 | 44.0 | 207.0 |
| `euler_lay_k2` | `(80, 5, 3, 104)` | 56.77% | +1.04% | 4.17% | 62.5% | +2.60% | — | 0.7266 | 40.0 | 164.1 |
| `euler_lay_k3` | `(78, 7, 3, 104)` | 57.81% | **+2.08%** | 5.21% | 70.0% | +3.65% | — | 0.3438 | 44.0 | 211.2 |

**Critical Structural Findings at 4B Scale:**
1. **Oracle Headroom Ceiling Below Floor on All Whole-Window Arms:** Every whole-window arm (`anch`, `euler_win`, `rk2`, `naive`) has `V_oracle <= +1.56% < +2.00%`, proving by `V_Z <= V_oracle` that **no selector of any kind** can hit the `+2 pp` provisional floor on canonical `[15, 18]` whole-window recurrence.
2. **Granularity Sign Reversal (Window vs Layer):** On `[15, 18]`, `euler_lay_k3` achieved `+2.08%` (`4/1` on `arithmetic_chain`, `3/2` on `symbolic_state`, `0/0` on `knowledge_mc`; McNemar `p = 0.344`), while `euler_win_k3` lost `-1.04%` (`2/4`).
3. **Secondary Windows (`Qwen3-4B`, `n = 48` each, base `52.08%`):** `[11, 14]` favored `euler_lay_k2` (`+6.25%`, `3/0`) and `euler_lay_k3` (`+4.17%`, `2/0`); `[19, 22]` favored `euler_win_k2/k3` (`+4.17%`, `2/0`) while `euler_lay_k2/k3` were flat (`0.00%`, `1/1`). All secondary counts are tiny (`<= 3` flips) and inside sampling noise.
4. **Adaptive Residual-Step Exit (`tol = 0.05`):** Early-stopped on **`0/288` (`0.6B`) and `0/192` (`4B`)** cases because frozen residual steps do not contract below `0.05`.

---

## 6. Phase E: Mechanistic Utility Prediction Tournament & Statistical Discipline

Script: [`run_prediction_tournament.py`](run_prediction_tournament.py). Each feature family trains separate L2-regularized predictors for `p_+(Z) = Pr(u = +1 | Z)` and `p_-(Z) = Pr(u = -1 | Z)` with signed decision score `s(Z) = p_+(Z) - p_-(Z)` under both **8-fold Root-Grouped CV (`CV8`)** and **Leave-One-Family-Out (`LOFO`)**, charging full observation and coda costs.

### 6.1 Head-to-Head Feature Tournament Summary (`CV8` vs `LOFO`)

| Model & Arm | Feature Family | Availability Cut | `AUC+` | `AUC-` | `Sign AUC` (CV8 / LOFO) | `NetB` (CV8 / LOFO) | `NetS` (CV8) | Brier+ / ECE+ | `V(0.005)` |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`0.6B` `euler_win_k2`** | `confidence` | `Z_pre_with_coda` | 0.562 | 0.728 | 0.137 / 0.179 | -0.69% / -3.82% | -0.69% | .0595 / .0193 | -0.35% |
| `(Base 41.3%, Loop 35.1%,` | `residual_geometry` | `Z_pre_no_coda` | 0.594 | 0.440 | **0.731 / 0.597** | **+1.74% / -0.35%** | +1.74% | .0586 / .0252 | +1.65% |
| `n01=18, n10=36)` | `weight_geometry` | `Z_pre_no_coda` | 0.625 | 0.453 | 0.699 / 0.194 | +0.35% / -1.39% | +0.35% | .0592 / .0226 | +0.30% |
| | `pre_conf_res_weight` | `Z_pre_with_coda` | 0.621 | 0.606 | **0.676 / 0.269** | **+1.39% / -1.39%** | +1.39% | .0598 / .0182 | +0.97% |
| | `local_dynamics` | `Z_pre_probe` | 0.436 | 0.544 | 0.282 / 0.221 | -0.69% / -5.90% | -0.69% | .0610 / .0036 | -0.49% |
| | `observability` | `Z_pre_coda_probe` | 0.619 | 0.452 | 0.773 / 0.650 | +0.35% / -0.35% | +0.35% | .0580 / .0180 | +0.05% |
| | `trajectory_history` | `Z_post_rollout` | 0.628 | 0.431 | 0.784 / 0.802 | +1.74% / +0.35% | +1.74% | .0580 / .0178 | +1.45% |
| | `spectral_dynamics` | `Z_post_spectral` | 0.601 | 0.464 | 0.742 / 0.596 | +0.69% / -1.04% | +0.69% | .0586 / .0243 | +0.41% |
| **`0.6B` `euler_win_k3`** | `confidence` | `Z_pre_with_coda` | — | — | 0.255 / 0.337 | -1.04% / -2.78% | -1.04% | .0721 / .0333 | -1.05% |
| `(n01=22, n10=39)` | `pre_conf_res_weight` | `Z_pre_with_coda` | — | — | 0.490 / 0.350 | -0.35% / -2.43% | -0.35% | .0731 / .0298 | -0.41% |
| | `trajectory_history` | `Z_post_rollout` | — | — | 0.645 / 0.641 | +0.35% / +0.35% | +0.35% | .0687 / .0176 | -0.44% |
| **`4B` `euler_win_k2`** | `confidence` | `Z_pre_with_coda` | 0.682 | 0.878 | 0.167 / — | -0.52% | **-0.52%** | — | -0.57% |
| `(Base 55.7%, Loop 55.2%,` | `pre_conf_res_weight` | `Z_pre_with_coda` | 0.395 | 0.810 | 0.000 / — | -1.56% | **-1.56%** | — | -1.61% |
| `n01=2, n10=3)` | `spectral_dynamics` | `Z_post_spectral` | 0.079 | 0.279 | 0.000 / — | -1.04% | **-1.04%** | — | -1.33% |
| **`4B` `euler_lay_k3`** | `confidence` | `Z_pre_with_coda` | **0.837** | **0.728** | 0.333 / — | +2.08% | **+0.00%** | — | +1.36% |
| `(Base 55.7%, Loop 57.8%,` | `residual_geometry` | `Z_pre_no_coda` | 0.512 | 0.400 | 0.048 / — | +2.08% | **+0.00%** | — | +1.30% |
| `n01=7, n10=3)` | `pre_conf_res_weight` | `Z_pre_with_coda` | 0.801 | 0.734 | 0.143 / — | +0.52% | **-1.56%** | — | +0.37% |
| | `local_dynamics` | `Z_pre_probe` | 0.730 | 0.115 | 0.571 / — | +1.56% | **-0.52%** | — | +1.30% |
| | `spectral_dynamics` | `Z_post_spectral` | 0.589 | 0.263 | 0.524 / — | +1.56% | **-0.52%** | — | +1.21% |
| **`4B` `naive_win_k3`** | `confidence` | `Z_pre_with_coda` | **0.817** | **0.648** | 0.037 / — | -0.52% | **-0.52%** | — | +0.00% |
| `(n01=3, n10=9)` | `pre_conf_res_weight` | `Z_pre_with_coda` | 0.658 | 0.749 | 0.481 / — | -1.04% | **-1.04%** | — | -0.57% |

*(Full 16-row CV8 and LOFO receipts for all 7 arms are stored in `receipts/tournament_cases_*.json`.)*

**Two Decisive Mechanistic Findings:**
1. **LOFO Confounder Exposure (`Qwen3-0.6B`):** On `euler_win_k2`, `residual_geometry` (`+1.74%`, `Sign=0.731`) and `pre_conf_res_weight` (`+1.39%`, `Sign=0.676`) in CV8 dropped to `-0.35%` and `-1.39%` (`Sign=0.269`) under LOFO because residual norms implicitly identified the task family (`symbolic_state` `+6.25%` vs `knowledge_mc` `-18.75%`). Once family identity is held out, pre-incremental signed-utility prediction fails completely.
2. **Instability Detection vs Sign Blindness (`Qwen3-4B`):** Across every arm on `Qwen3-4B`, `confidence` achieved `AUC+ = 0.68–0.84` AND `AUC- = 0.65–0.89`, yet `Churn-Sign AUROC <= 0.375` and **`NetS <= 0.00%` across all 64 tested `(arm, feature)` combinations**. Low baseline margin detects that an answer is *fragile*, not whether looping will fix or break it — an exact empirical realization of our Phase A mutual-information obstruction (`I(Z; |U|) >> 0` while `I(Z; U | churn) ~ 0`).

### 6.2 EvalMath `preflight.py --strict` and `evalmath_fsi_gate.py` Gate Verdicts
All 7 primary pre-incremental contrasts (`pre_conf_res_weight` vs `baseline` and vs `always_loop`) were executed directly through EvalMath's `preflight.py --report --strict` and `evalmath_fsi_gate.py` (`alpha = 0.05`, `m = 2`, provisional floor `+0.02`, `sealed_readout = false`):

- **Every single contrast vs baseline (`7/7`):** `evalmath_fsi_gate = inconclusive` (`p_bonf = 0.500–1.000`, effects `-1.56%` to `+1.39%`, all `< +2.00%`); `preflight = BLOCKED` (`NO_POSITIVE_PILOT_SIGNAL` on 5/7, `PILOT_EFFECT_BELOW_FLOOR` on 2/7).
- **Contrasts vs always-loop:** `Qwen3-0.6B euler_win_k2` (`+7.64%`, `p_bonf = 0.0006`, `fsi = suggestive`) and `euler_win_k3` (`+5.56%`, `p_bonf = 0.0518`) simply reflect avoiding a badly destructive loop (`-6.25%`); `baseline` itself beats `always_loop` by `+6.25%` at zero extra compute.
- **Methodological note on per-root binary shams:** For 1-case-per-root binary correctness, individual-root sham shifts take values in `{0, 1}`, making the 95/95 per-world order statistic `1.0` whenever churn × coverage `> 0.05`. Cohort-level matched-coverage random-permutation shams (and exact McNemar + cluster bootstrap CIs) independently confirm that no unverified selector exceeds the `+2.0%` floor.
- **Provisional Floor Reassessment:** Reassessing `+2.0 pp` on development data shows it is **scientifically appropriate as a minimum compute-justifying deployment floor** (since looping adds `14%–100%+` layer visits), and **not reachable** by unverified frozen recurrence (blocked even at the oracle ceiling `<= +1.56%` on `Qwen3-4B` whole-window arms).

---

## 7. Phase F: Transcendgram & Spectral Geometry Audit

Theory witness: [`transcendgram_spectral_theory.py`](transcendgram_spectral_theory.py) -> [`receipts/phase_f_spectral_theory_witness.json`](receipts/phase_f_spectral_theory_witness.json) (Class II).  
Empirical VoI & lazy two-stage gating: [`run_prediction_tournament.py`](run_prediction_tournament.py) -> [`receipts/consolidated_diagnostics.json`](receipts/consolidated_diagnostics.json) (Class V).

### 7.1 Three Structural Obstructions (Class II Exact Witnesses)
1. **Non-Normal Transient Growth (`3x3` Nilpotent Jordan Shear, `gamma = 4`):** Spectral radius `rho(J) = 0.0` is completely blind to quadratic Euler displacement `((K-1)/(2K)) gamma^2` (`4.0, 5.33, 6.0, 7.0` for `K=2,3,4,8`) and RK2 jump `0.5 gamma^2 = 8.0`. Henrici non-normality (`5.66`) and Transcendgram trajectory width (`4.0–6.32`) *do* detect this shear.
2. **Dark-Fiber Blindness (`d_state = 6, d_obs = 2`):** A `20x` larger displacement (`10.0`) inside `ker(O)` causes `0.0` logit shift while a `0.5` displacement in `range(O^T)` shifts logits by `0.5`. Unprojected residual norms and Fourier energy conflate dark-fiber and observable-subspace motion.
3. **Short-Trajectory Nyquist Aliasing:** At `K = 2` (`T = 3` trajectory points), centered `rfft` has **literally 1 non-DC bin** (`100%` trivial energy, zero spectral-shape information beyond scalar curvature). Even at `K = 3, 4` (`T = 4, 5`), there are only `2` non-DC bins.

### 7.2 Empirical Incremental VoI Over `(Confidence + Residual Geometry)` (Class V)

| Model & Arm | Spectral Instrument Added | Δ Churn-Sign AUROC | Δ Net Acc (`λ=0`) | Δ Extra Layers | Δ `V(0.005)` | Cost-Justified? |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `0.6B euler_win_k2` | `+ Fourier` | +0.000 | +0.00% | +11.7 | -0.22% | **NO** |
| | `+ Transcendgram width` | +0.028 | +0.00% | +11.7 | -0.22% | **NO** |
| | `+ DMD & Henrici non-normal` | +0.020 | +0.69% | +11.7 | +0.48% | marginal (CV8 only) |
| | `+ Certified U1/margin bounds` | -0.011 | -0.35% | +11.7 | -0.56% | **NO** |
| `0.6B euler_win_k3` | `+ Fourier` | +0.008 | -1.39% | +16.6 | -1.00% | **NO** |
| | `+ DMD & Henrici` | +0.034 | -1.04% | +16.6 | -0.65% | **NO** |
| | `+ Observability` | +0.096 | -1.74% | +13.2 | -0.93% | **NO** |
| `4B euler_win_k2` | `+ Fourier / Width / DMD / Obs` | +0.000 | +0.00% | +7.6–+14.0 | -0.23% to +0.28% (all `< -1.3%`) | **NO** |
| `4B euler_lay_k3` | `+ Fourier` | +0.000 | +0.00% | +8.3 | -0.20% | **NO** |
| | `+ Transcendgram width` | +0.143 | +0.00% | +8.3 | -0.20% | **NO** |
| | `+ DMD & Henrici` | +0.048 | +0.00% | +8.3 | -0.20% | **NO** |
| | `+ Observability` | -0.048 | -1.04% | +16.6 | -1.80% | **NO** |

- **Lazy Two-Stage Spectral Probing** (probing only lowest-margin quantiles `q15, q25, q40, q60`) capped at `+0.35%` net (`V(0.001) = +0.19%`) on `Qwen3-0.6B` and was non-positive on `Qwen3-4B`.
- **Phase F Conclusion:** While Henrici non-normality and Transcendgram trajectory width are mathematically sound *diagnostic* tools (catching non-normal shear missed by eigenvalues), **expensive spectral features fail to justify their measurement cost as an inference-time utility gate**. Per protocol, we stop scaling them here.

---

## 8. Phase G: Trained Native Recurrence Comparison (`Basil-1B`, `Basil-1B-TSD`, and LSA Registry)

Scripts: [`run_basil_study.py`](run_basil_study.py), [`run_basil_tournament.py`](run_basil_tournament.py).  
Receipts: `receipts/summary_basil_1b*.json`, `receipts/tournament_cases_basil_1b*.json`.  
Both `Rhine-AI/basil-1b` (`4a6f256d`) and `Rhine-AI/basil-1b-tsd` (`d7b35d41`) ran in **native BF16** on RTX 3050 (`peak_vram = 2061.0 MiB`, exact `0.0` native `K=4` parity against `BasilInference.block_hidden`, exact `0.0` double-replay diff, schedule-aligned `X0KVCache` per `K`) on the identical `192` independent roots (`64`/family).

### 8.1 Native Loop Scaling (`K in {1, 2, 3, 4, 6, 8}`, `train_max_loops = 4`)

| Model | Arm | Acc | Net vs `K=1` | `(n01, n10)` vs `K=1` | Churn | `q = n01/churn` | McNemar `p` | Step Contraction | Norm Growth | Layers |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Basil-1B`** | `native_k1` | 32.81% | +0.00% | `(0, 0)` | 0.0% | — | 1.0000 | 1.000 | 1.000 | 14.0 |
| | `native_k2` | 36.98% | +4.17% | `(13, 5)` | 9.4% | 72.2% | 0.0963 | 1.000 | 1.130 | 19.0 |
| | `native_k3` | 40.62% | **+7.81%** | `(18, 3)` | 10.9% | **85.7%** | **0.0015** | 0.682 | 1.136 | 24.0 |
| | `native_k4` | 41.15% | **+8.33%** | `(21, 5)` | 13.5% | **80.8%** | **0.0025** | 0.419 | 1.134 | 29.0 |
| | `native_k6` | 39.58% | +6.77% | `(20, 7)` | 14.1% | 74.1% | 0.0192 | 0.251 | 1.147 | 39.0 |
| | `native_k8` | 40.10% | +7.29% | `(21, 7)` | 14.6% | 75.0% | 0.0125 | **0.198** | 1.149 | 49.0 |
| **`Basil-1B-TSD`** | `native_k1` | 32.29% | +0.00% | `(0, 0)` | 0.0% | — | 1.0000 | 1.000 | 1.000 | 14.0 |
| | `native_k2` | 39.58% | **+7.29%** | `(15, 1)` | 8.3% | **93.8%** | **0.0005** | 1.000 | 1.143 | 19.0 |
| | `native_k3` | 38.54% | +6.25% | `(13, 1)` | 7.3% | **92.9%** | **0.0018** | 0.638 | 1.145 | 24.0 |
| | `native_k4` | 39.06% | +6.77% | `(16, 3)` | 9.9% | 84.2% | 0.0044 | 0.388 | 1.143 | 29.0 |
| | `native_k6` | 39.58% | +7.29% | `(17, 3)` | 10.4% | 85.0% | 0.0026 | 0.234 | 1.158 | 39.0 |
| | `native_k8` | 39.06% | +6.77% | `(20, 7)` | 14.1% | 74.1% | 0.0192 | **0.196** | 1.164 | 49.0 |

### 8.2 Frozen Retrofit vs Trained Recurrence — Seven-Axis Comparison

| Axis | Frozen Retrofit (`Qwen3-0.6B` / `Qwen3-4B`) | Trained Recurrence (`Basil-1B` / `Basil-1B-TSD`) |
| --- | --- | --- |
| **Correctness churn & sign** | Destructive on whole-window arms (`q = 25%–45%`, net `-0.5%` to `-8.0%`); factual `knowledge_mc` collapses `-18.8%` on `0.6B` | Strongly constructive inside trained `K <= 4` (`q = 81%–94%`, net `+6.8%` to `+8.3%`, `p <= 0.004`); `knowledge_mc` gains `+14%` to `+21.9%`! |
| **Extrapolation past training** | N/A (all `K >= 2` is out-of-distribution) | `K=4 -> K=8`: `Basil-1B` `-1.04%` (`4/6`), `Basil-1B-TSD` `0.00%` (`8/8`) — stable (no collapse), reverts to symmetric churn (`q = 40%–50%`) |
| **Utility predictability** | Fails to beat static (`NetS <= 0.00%` on 64/64 `4B` configs; LOFO collapses on `0.6B`) | Inside `K <= 4`, static `K=4` already captures `76%–81%` of oracle (`NetS = 0.00%`); on `K=4 -> K=8` extrapolation, signed-utility blindness returns (`Sign AUROC = 0.125–0.484`, LOFO `-0.52%`) |
| **Trajectory stability** | Non-contractive (`adapt005` triggers on `0%` of inputs); displacement grows with `K` and RK2 | True fixed-point contraction: `rel_last_step` drops `0.38 -> 0.06` (`step_contraction = 0.196`), norm bounded `1.13x–1.16x`, DMD `rho ~ 0.98–1.00` |
| **Observable quotient** | `knowledge_mc` brittle on `0.6B`, saturated (`98.4%`) on `4B`; arithmetic/symbolic churn unmonitored | `knowledge_mc` constructively refined; 1-token no-think `arithmetic_chain` stays at chance (`26.6%`) with `0.0%` churn |
| **Adaptive stopping value** | Unverified residual/margin gating yields `0.00%` to `-0.78%` | **Pareto-dominated by static `K=3`/`K=4` when charging `D7` coda**: e.g., `Basil-1B` `tau=1.0` gets `38.5%` at `24.0` layers vs static `K=3` `40.6%` at `24.0` layers; `Basil-1B-TSD` static `K=2` (`39.6%` at `19` layers) dominates every `tau`! |
| **Observation cost** | Coda costs `12` (`0.6B`) or `17` (`4B`) layers — `3x–4.25x` a 4-layer window | Coda `D7` (`7` layers) costs `1.4x` a core loop (`C5`, `5` layers), PLUS schedule-indexed `X0KVCache` (`O(T * n_core * L)`) prevents free cross-`K` KV reuse |

### 8.3 Source-Verified LSA Registry Coverage (`lsa/retrofit.py`)
`recurrent_extension_registry()` adds six source-verified LSA rows with unsupported implementation cells explicitly marked `FILL`: `Basil-1B`, `Basil-1B-TSD`, `FERN-125M` (constant `O(L+W)` dual-bank KV + zero-homogeneous anchoring), `Huginn-125M` (`O(T*n_core*L)` `HuginnCache`, `_step_core` prelude adapter), `Ouro-125M` (branch sandwich norm; `input`/`g`/`pi` marked `FILL`), and local `Foundry-5M Faithful-TRM` (`d=448`, `vocab=64` synthetic error-repair checkpoint with `use_halting_head=True`; `pi`/`rho` marked `FILL`). Local natural-language checkpoints for `FERN`, `Huginn`, and `Ouro` were not present on this host and `Foundry-5M` uses a 64-token synthetic vocabulary, so neural execution on the 3-family NL suite was restricted to `Basil-1B` and `Basil-1B-TSD`.

---

## 9. Phase H: TraceFixer Resource-Aware Control Demo (Class VI — Verifier-Scoped)

Script: [`tracefixer_demo.py`](tracefixer_demo.py) | Contract: [`TRACEFIXER_INTERFACE.md`](TRACEFIXER_INTERFACE.md) | Receipts: `receipts/tracefixer_demo_cases_qwen3_{0p6b,4b}.json`.

Evaluated strictly on the independently verifiable subset (`arithmetic_chain + symbolic_state`, deterministic AST/interpreter verifiers; `n = 192` on `0.6B`, `n = 128` on `4B`):

| Model | Controller | Base Acc | Final Acc | Net Gain | Repairs (`n01`) | Regressions (`n10`) | Escalation % | Mean Extra Layers | Mean `t_ver` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Qwen3-0.6B`** | `baseline_k1` | 30.7% | 30.7% | +0.00% | 0 | 0 | 0.0% | 0.0 | 0.00 |
| `(n = 192)` | `unconditional_loop` (`euler_win_k2`) | 30.7% | 30.7% | +0.00% | 15 | 15 | 100.0% | 16.0 | 0.00 |
| | `unverified_margin_gating` | 30.7% | 30.7% | +0.00% | 7 | 7 | 35.9% | 5.8 | 0.00 |
| | **`tracefixer_single_arm`** | 30.7% | **38.5%** | **+7.81%** | **15** | **0** | 69.3% | **11.1** | 1.23 |
| | **`tracefixer_cascade`** | 30.7% | **39.6%** | **+8.85%** | **17** | **0** | 69.3% | 42.9 | 1.30 |
| **`Qwen3-4B`** | `baseline_k1` | 34.4% | 34.4% | +0.00% | 0 | 0 | 0.0% | 0.0 | 0.00 |
| `(n = 128)` | `unconditional_loop` (`euler_win_k2`) | 34.4% | 33.6% | -0.78% | 2 | 3 | 100.0% | 21.0 | 0.00 |
| | `unverified_margin_gating` | 34.4% | 33.6% | -0.78% | 2 | 3 | 38.3% | 8.0 | 0.00 |
| | **`tracefixer_single_arm`** | 34.4% | **35.9%** | **+1.56%** | **2** | **0** | 65.6% | **13.8** | 1.04 |
| | **`tracefixer_cascade`** | 34.4% | **39.8%** | **+5.47%** | **7** | **0** | 65.6% | 56.7 | 1.16 |

**Scope Limit:** Zero regressions (`n10 = 0`) holds **strictly** when a sound, independent external verifier exists (`V` never passes an incorrect answer). On unverified open-domain prompts, TraceFixer must abstain from unverified escalation (`VERIFIER_UNAVAILABLE`) and return baseline.

---

## 10. Claim-Level Evidence Verdict Table

| # | Claim | Evidence Class | Verdict | Supporting Artifact |
| --- | --- | --- | --- | --- |
| C1 | Paired identities, multi-action optimality, exact regret `sum min(P_z, N_z)`, TV selectivity ceiling, Blackwell monotonicity, costed-VoI obstruction, U1/anchored/margin bounds, Bellman optimality | **Class I** (Lean 4) | **PROVED** | [`lean/LoopUtility01.lean`](lean/LoopUtility01.lean) |
| C2 | Stage-0 anchor reuse saves `m` layers with `0.0` numerical diff; `K=1` wrapper matches native inference and KV greedy generation | **Class IV** (Native Qual) | **VERIFIED** | [`receipts/cpu_qualification_qwen3_0p6b.json`](receipts/cpu_qualification_qwen3_0p6b.json) |
| C3 | Training-free whole-window recurrence produces substantial net-negative churn (`-0.5%` to `-8.0%`) following `anchored < euler < rk2 < naive` displacement ordering | **Class V** (Dev Empirical) | **SUPPORTED (Dev)** | `receipts/summary_qwen3_{0p6b,4b}.json` |
| C4 | Cheap internal probes (confidence, residual/weight geometry, Jacobian, observability, spectral/Transcendgram) predict generalizable signed utility above `+2 pp` without an external verifier | **Class V** (Dev Empirical) | **REFUTED ON TESTED DEV SUITE** (`0/64` beat static on `4B`; LOFO collapses on `0.6B`; EvalMath `BLOCKED`) | `receipts/tournament_cases_qwen3_*.json` |
| C5 | Expensive Phase F spectral/Transcendgram features justify their compute cost over `(confidence + residual_geometry)` | **Class V** (Dev Empirical) | **REFUTED ON TESTED DEV SUITE** (stop scaling) | [`receipts/consolidated_diagnostics.json`](receipts/consolidated_diagnostics.json) |
| C6 | Native recurrence training (`Basil-1B`/`TSD`) converts destructive churn into constructive contractive refinement (`+6.8%` to `+8.3%`, `q = 81%–94%`) inside `K <= 4`, while coda-based adaptive stopping is compute-dominated by static `K=3`/`K=4` | **Class V** (Dev Empirical) | **SUPPORTED (Dev)** | `receipts/summary_basil_1b*.json`, `tournament_cases_basil_1b*.json` |
| C7 | Verifier-gated escalation + rollback (`TraceFixer`) converts training-free recurrence churn into zero-regression gains (`+5.5%` to `+8.9%` cascade) | **Class VI** (Verifier-Scoped) | **SUPPORTED (Scoped to Sound Verifiers)** | `receipts/tracefixer_demo_cases_qwen3_*.json` |

---

## 11. Compute Recommendation

**Recommendation: DO NOT allocate further confirmation compute to unverified training-free recurrence selectors on frozen checkpoints.**

1. **Unverified frozen-checkpoint gating (`Phases D–F`) — STOP:** Every EvalMath `preflight.py --strict` contrast is `BLOCKED`, `Qwen3-4B` whole-window oracle headroom (`<= +1.56%`) lies below the `+2.0 pp` meaningful floor, and `0/64` feature configurations beat the best feature-free static schedule on `Qwen3-4B`. Opening sealed confirmation cohorts or buying cloud compute to tune unverified probes is unwarranted.
2. **Two narrowly justified follow-up allocations (if and only if desired later):**
   - **RTX 5080 BF16 spot-check of `Qwen3-4B euler_lay_k3` (`--quant none`):** Only to verify whether the `+2.08%` (`7/3`, `p = 0.344`) layer-mode signal on `[15, 18]` persists in native BF16 and under larger `n`, recognizing that even there it is a *static* schedule rather than a selective policy (`NetS = 0.00%`).
   - **Verifier-gated TraceFixer cascades (Phase H) & lightweight halting heads on natively trained recurrent models (`FERN`/`Basil` with cheap 1-layer halters, not 7-layer codas):** Both address the exact mathematical bottlenecks proved in Phase A (supplying external verification authority `t_ver` or reducing observation cost `c_obs` below core-step cost).

---

## 12. Unresolved Mathematical Questions

1. **Tight Non-Uniform Margin Certificates:** Can a cheap low-rank operator bound along the segment `[U(z), R_K[U](z)]` certify argmax preservation without requiring full-coda backprop or paying `> m` layers? (Our empirical test showed local point-Jacobians fail on `4.3%–45.5%` of safe-flagged cases.)
2. **Layer-Mode vs Window-Mode Lie-Trotter Sign Mechanism:** Why did layer-mode `euler_lay_k3` flip positive (`+2.08%`) on `Qwen3-4B` `[15, 18]` while whole-window `euler_win_k3` lost `-1.04%`? Characterizing the sign of the commutator error `[F_{U_a}, F_{U_b}]` on residual streams remains open.
3. **Optimal Halting-Head Architecture Under `costed_observation_obstruction`:** Given a trained contractive recurrent core `C` with step cost `c_step` and coda cost `c_coda > c_step`, what is the minimal mutual information `I(h_halt(z_k); Y | z_k)` needed for a lightweight latent halter (cost `c_halt << c_step`) to strictly Pareto-dominate static `K*`?
4. **Autoregressive Multi-Token Generation vs Prefill:** Our empirical sweeps tested single-token MC prefill; whether KV-transaction recurrence (`kv_snapshot_restore`) during multi-token chain-of-thought generation alters the repair/regression ratio `q` when coupled with a final-answer verifier remains an open experimental question.
