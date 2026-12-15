# Independent Mathematical Audit of LSA-02U (Phase A)

> **Publication scope amendment (2026-12-15):** [PUBLICATION_SCOPE.md](PUBLICATION_SCOPE.md) supersedes broader mathematical, empirical and verifier-economic interpretations in this historical document. Original receipts are preserved.

**Target audited:** [`docs/lsa_training_free_utility_v0.md`](../../docs/lsa_training_free_utility_v0.md) at starting commit `21eec8939c21b5acdf2a6973e62b246822667e1a`.  
**Lean 4 formalization:** [`research/loop_utility_01/lean/LoopUtility01.lean`](lean/LoopUtility01.lean) (Lean 4.36.0, 24 theorems, `LEAN_EXIT=0`, zero `sorry`, zero custom axioms; see [`lean_compile_receipt.txt`](lean/lean_compile_receipt.txt)).  
**Extended exact witness:** [`research/loop_utility_01/exact_witness_extended.py`](exact_witness_extended.py) (exact `fractions.Fraction` replay + multi-action / Blackwell / TV / Bellman checks; see [`exact_witness_extended_receipt.json`](exact_witness_extended_receipt.json)).

---

## 1. Evidence-Class Separation

All statements below are partitioned into three strictly disjoint classes:

| Class | Scope | Verification Mechanism | What It Does **Not** Establish |
| --- | --- | --- | --- |
| **Class I: General Mathematical Theorems** | All finite probability/sample spaces `(N, M, K)`, arbitrary nonnegative weights `w`, arbitrary Markov kernels `G`, arbitrary `L`-Lipschitz fields, arbitrary finite-horizon budgeted MDPs | Lean 4.36.0 kernel (`LoopUtility01.lean`) + `#print axioms` audit | Any empirical claim about a trained transformer checkpoint |
| **Class II: Exact Finite Witnesses** | Exhaustive small-domain enumerations and exact rational arithmetic (`Fraction` / `BigInt`) | `finite_witness.mjs` & `exact_witness_extended.py` | Generalization beyond the enumerated domain or neural predictability |
| **Class III: Information-Theoretic Corollaries (Analytic)** | Pinsker / Le Cam / Rate-Distortion upper bounds over discrete distributions | Ordinary mathematical derivation (explicitly separated from Lean core theorems) | Tightness on any specific neural distribution |

---

## 2. Line-by-Line Audit of LSA-02U (`docs/lsa_training_free_utility_v0.md`)

### Finding A1 — Architecture Tuple Preservation & `K = 1` Identity (VERIFIED)
- Retaining `A = (S, Phi, w, rho, g, sigma, pi)` untouched and placing inference-time recurrence in `R = (A_pre, theta_star, Xi, E_eval)` preserves every existing LSA-02 architecture hash and gradient-visibility invariant (`kappa_g` remains strictly a training statistic).
- At `K = 1`, `D_1[U](z) = z + (U(z) - z) = U(z)`, so `R_1[U] = U` and `H_{1,beta}[U] = U` for all `beta in [0, 1]`. Formalized in `endpoint_displacement_L0_and_K1`.

### Finding A2 — Window vs Layer Mode Non-Equivalence (VERIFIED + LIE-TROTTER DIAGNOSIS)
- LSA-02U's exact witness (`U_a(z) = z + 1`, `U_b(z) = 2z`, `z = 1`, `K = 2`) yields base `4`, whole-window Euler `19/4`, and layer-mode Euler `9/2` (`exact_finite_witnesses` in Lean 4).
- **Mechanistic diagnosis:** Whole-window Euler integrates the composite discrete field `F_{U_I}(z) = U_b(U_a(z)) - z = F_{U_a}(z) + F_{U_b}(z + F_{U_a}(z))` from `t = 0` to `t = 1` (converging as `K -> infty` to `exp(F_{U_I})`), whereas layer-mode integrates `F_{U_a}` completely before `F_{U_b}` (converging to `exp(F_{U_b}) o exp(F_{U_a})`). These differ both by the commutator `[F_{U_a}, F_{U_b}]` and by the non-additive composition distortion `F_{U_I} - (F_{U_a} + F_{U_b})`.

### Finding A3 — Stage-0 Free Anchor Reuse (COST-ACCOUNTING REFINEMENT)
- LSA-02U §1 warns to "count any anchor evaluation... overhead as implemented."
- **Audit finding:** Because `z_0 = z`, stage `j = 0` of `R_K[U](z)` computes `U(z_0) = U(z)` to form `z_1 = z_0 + (1/K)(U(z_0) - z_0)`. Caching `U(z_0)` in a single `B x S x d` residual buffer yields the exact anchor `H_{K,beta}[U](z) = beta U(z_0) + (1 - beta) z_K` at **zero extra layer calls** (`K * m` total layer evaluations instead of `(K + 1) * m`). The same reuse applies per layer in anchored layer-mode. Our native wrapper implements and asserts exact stage-0 anchor reuse while explicitly recording the scratch-buffer memory cost.

### Finding A4 — Theorem U1 Proof Audit & Direction of `K`-Dependence (VERIFIED + CRUCIAL CLARIFICATION)
- Theorem U1 states `||E_K(z)|| <= (M / L)((1 + L / K)^K - 1 - L)` for `L > 0` (`E_K(z) = R_K[U](z) - U(z)`, `M = ||F_U(z)||`).
- **Lean verification:** Proved in exact cleared-denominator form for every `K >= 1`, `L >= 0`, `M >= 0` in `endpoint_displacement_U1`:
  $$L K^K \|E_K(z)\| \le M \bigl((K + L)^K - (1 + L) K^K\bigr).$$
  The key lemma `geom_telescope_scaled` eliminates division entirely via an exact finite telescoping identity.
- **Crucial conceptual clarification:** For fixed `L > 0, M > 0`, the bound `(M/L)((1 + L/K)^K - 1 - L)` is **strictly increasing in `K`**, rising from `0` at `K = 1` to `M L / 4` at `K = 2` and monotonically approaching the finite continuous-flow ceiling `(M/L)(e^L - 1 - L)` as `K -> infty`. Thus `R_K[U]` does *not* converge back to the trained discrete map `U` as `K` grows; rather, it converges to the continuous ODE flow `Phi_1(z)` of `dz/dt = F_U(z)` while remaining uniformly bounded away from explosion.

### Finding A5 — Why Naive Repetition Blows Up While Damped Euler Stays Bounded (NEW THEOREM)
- Under naive repetition (`h = 1`, `U^K(z)`), the analogous recursion yields `||U^K(z) - U(z)|| <= (M / L)((1 + L)^K - 1 - L)`, which grows **exponentially** in `K` as `(1 + L)^K`.
- By contrast, damped Euler is bounded by `(1 + L/K)^K < e^L` uniformly in `K`.
- Formalized in `damped_strictly_beats_naive`: for every `K >= 2` and `L >= 1`, `(K + L)^K < (K(1 + L))^K`, i.e., `(1 + L/K)^K < (1 + L)^K` strictly. This mathematically explains why naive repetition exhibits catastrophic accuracy collapse at `K = 3, 4` even on windows where damped Euler remains stable.

### Finding A6 — Logit-Margin Preservation & Factor-2 Tightness (VERIFIED + REFINEMENT)
- `logit_margin_preservation` and `anchored_logit_margin_preservation` formalize `2 H ||E_K(z)|| < m(z)` and `2(1 - beta) H ||E_K(z)|| < m(z)` in Lean 4.
- **Sharpness note:** Factor `2` is tight under an `ell_infty`-Lipschitz hypothesis on the class logit vector `g = q o C` (the winner can drop by `H delta` while the runner-up rises by `H delta`). When the pairwise difference `g_{y*} - g_c` has a tighter Lipschitz constant `H_{diff} < 2 H` (e.g., via `||(w_{y*} - w_c)^T J_C||`), the certificate sharpens to `H_{diff} ||E_K(z)|| < m(z)`. As LSA-02U correctly emphasizes, local Jacobian estimates at `U(z)` are **diagnostics**, not uniform Lipschitz certificates on the segment `[U(z), R_K[U](z)]`.

---

## 3. Multi-Action Theory, Blackwell Order, Irreducible Regret & Rate-Distortion Limits

### 3.1 Multi-Action Cost-Adjusted Selection (Formalized in Lean 4 §2)
Let `A = {a_0, a_1, ..., a_M}` be a finite set of candidate inference schedules, where baseline `a_0` satisfies `u_{a_0} = 0` and `Delta C_{a_0} = 0`. For each `a in A`, define cost-adjusted utility `v_a = u_a - lambda Delta C_a`. Given observation `Z`:
$$V_{\text{oracle}} = \mathbb E\!\left[\max_{a \in \mathcal A} v_a\right], \qquad
V_Z = \mathbb E\!\left[\max_{a \in \mathcal A} \mathbb E[v_a \mid Z]\right], \qquad
V(d) = \mathbb E\bigl[v_{d(Z)}\bigr].$$
Proved in Lean 4 (`multi_action_oracle_optimality`, `baseline_zero_implies_oracle_nonneg`, `optimal_feature_constrained_selection`, `VFeatureOpt_nonneg_with_baseline`):
$$0 \le \max_{a \in \mathcal A} \mathbb E[v_a] \le V_Z \le V_{\text{oracle}},$$
with `V(d) <= V_Z` for every `Z`-measurable policy `d`, attained exactly by the Bayes selector `d^*(z) in argmax_a E[v_a | Z = z]`.

### 3.2 Exact Irreducible Regret & Total-Variation Selectivity Ceiling (Formalized in Lean 4 §3)
For multi-action selection, `multi_action_irreducible_regret_decomp` proves the exact non-negative fiber decomposition:
$$V_{\text{oracle}} - V_Z = \sum_z \left(\mathbb E\!\left[\max_a v_a \mathbf 1_{Z=z}\right] - \max_a \mathbb E[v_a \mathbf 1_{Z=z}]\right) \ge 0.$$
In the binary action setting (`A = {baseline, M}`, `v = u_M - lambda Delta C`), writing `P_z = E[max(v, 0) 1_{Z=z}]` and `N_z = E[max(-v, 0) 1_{Z=z}]`, `binary_irreducible_regret_exact` proves the **exact identity**:
$$V_{\text{oracle}} - V_Z = \sum_z \min(P_z, N_z).$$
Consequently (`observational_equivalence_regret_obstruction`), whenever two observationally equivalent inputs (`Z(x_1) = Z(x_2)`) have opposite-signed utilities, **every** `Z`-measurable selector suffers strictly positive irreducible regret `>= min(w_1 v_1, w_2(-v_2)) > 0`.

Even more sharply, let `P = sum_z P_z` and `N = sum_z N_z` (when `lambda = 0`, `P = pi_+ = Pr(repair)` and `N = pi_- = Pr(regression)`), and let `V_static = max(P - N, 0)` be the best feature-free static policy. Then `binary_selectivity_tv_ceiling` proves in Lean 4:
$$V_Z - V_{\text{static}} = \frac{1}{2}\left(\sum_z |P_z - N_z| - |P - N|\right) \le \min(P, N) \cdot \mathrm{TV}(P_+, P_-),$$
where `P_+(z) = P_z / P`, `P_-(z) = N_z / N`, and `TV(P_+, P_-) = (1/2) sum_z |P_+(z) - P_-(z)|`. Equality holds whenever churn is balanced (`pi_+ = pi_-`).

### 3.3 Analytic Rate-Distortion / Mutual-Information Corollary (Class III — Analytic)
Condition on the churn event `E_churn = {u_M != 0}` (probability `pi_churn = pi_+ + pi_-`), set `q = pi_+ / pi_churn`, and let `a(Z) = Pr(u_M = +1 | Z, E_churn)` with `E[a(Z) | E_churn] = q`. For `lambda = 0`:
$$\frac{V_Z - V_{\text{static}}}{\pi_{\text{churn}}} = \mathbb E\bigl[|a(Z) - \tfrac{1}{2}| \,\big|\, E_{\text{churn}}\bigr] - \bigl|q - \tfrac{1}{2}\bigr| \le \mathbb E\bigl[|a(Z) - q| \,\big|\, E_{\text{churn}}\bigr] = \mathrm{TV}\bigl(P_{Z, U \mid \text{churn}},\, P_{Z \mid \text{churn}} \otimes P_{U \mid \text{churn}}\bigr).$$
Applying Pinsker's inequality `TV(P, Q) <= sqrt(KL(P || Q) / 2)` gives the **Rate-Distortion Ceiling on Selective Recurrence**:
$$V_Z - V_{\text{static}} \le \pi_{\text{churn}} \sqrt{\frac{1}{2}\, I(Z;\, U \mid u_M \neq 0)}.$$
**Quantitative implication for the +2 pp provisional meaningful floor:**
- If a frozen-checkpoint recurrence arm has churn `pi_churn = 0.15` (e.g., `pi_+ = 0.075, pi_- = 0.075`), clearing `+0.02` over the best static policy *before subtracting observation cost* requires:
  1. `TV(P_+, P_-) >= 0.02 / 0.075 = 0.267`, AND
  2. `I(Z; U | churn) >= 2 * (0.02 / 0.15)^2 = 0.0356 nats = 0.0513 bits` specifically about the **sign** of the flip.
- A feature that only detects *instability* (`|u_M| = 1`, high entropy, large `||E_K||`) can have arbitrarily high `I(Z; |U|)` while having `I(Z; U | churn) = 0`, in which case `V_Z = V_static` identically (zero selectivity gain!).

### 3.4 Blackwell Ordering, Sufficient Statistics & Costed Observation Obstruction (Formalized in Lean 4 §4)
- **Blackwell Garbling (`blackwell_garbling_monotonicity`):** For any stochastic channels `P_1, P_2` with `P_1 = P_2 o G` for a Markov kernel `G`, `V(P_1) <= V(P_2)` for every multi-action payoff matrix `v`.
- **Partition Refinement (`partition_refinement_monotonicity`):** Deterministic refinement `Z_1 = phi o Z_2` is a special case (`G(y, z) = 1[phi(y) = z]`), yielding `V_{Z_1} <= V_{Z_2}`.
- **Sufficient Statistics (`sufficient_statistic_invariance`):** When `Z_1 = phi o Z_2` is decision-sufficient (the `Z_1`-optimal action remains optimal on every `Z_2`-subfiber), `V_{Z_1} = V_{Z_2}`: finer observations carry zero gross VoI.
- **Costed Observation Obstruction (`costed_observation_obstruction`):** Accounting for observation acquisition costs `c_1, c_2` (in utility units `lambda Delta C_obs`):
  $$(V_{Z_2} - c_2) - (V_{Z_1} - c_1) \le (V_{\text{oracle}} - V_{Z_1}) - (c_2 - c_1).$$
  Whenever `c_2 - c_1 > V_oracle - V_{Z_1}`, acquiring `Z_2` is **provably net-harmful** even if `Z_2` were an omniscient label oracle. For expensive probes (such as multi-pass coda evaluations, finite-difference Jacobians, or full trajectory spectral decompositions), this provides an exact, falsifiable compute-efficiency stop rule.

### 3.5 Finite-Horizon Bellman Optimality (Formalized in Lean 4 §6)
For sequential observation acquisition + recurrence continuation under bounded compute budget `b in N` and observable state `s`, `bellman_optimality_and_baseline_dominance` proves in Lean 4 that the finite-horizon Bellman value function `bellmanV M b s`:
1. Dominates every non-anticipating adaptive policy `pi`: `evalPolicy M pi b s <= bellmanV M b s`;
2. Is attained exactly by the greedy Bellman policy `bellmanPolicy M`;
3. Always dominates immediate baseline commitment (`termVal s`).

---

## 4. Lean 4 Theorem & Axiom Audit Summary

All 24 theorems in [`lean/LoopUtility01.lean`](lean/LoopUtility01.lean) compiled cleanly under Lean 4.36.0 (`LEAN_EXIT=0`, `2.99s`, zero warnings, zero `sorry`, zero custom axioms). Standard Lean axioms used:
- Constructive / zero axioms: `exact_finite_witnesses`
- `[propext, Quot.sound]` only: `paired_count_partition`, `paired_signed_utility_sum`, `paired_churn_sum`, `paired_accuracy_and_oracle_identities`, `binary_irreducible_regret_exact`, `endpoint_displacement_L0_and_K1`, `damped_strictly_beats_naive`, `anchored_endpoint_displacement`
- `[propext, Classical.choice, Quot.sound]`: remaining 15 theorems (via `if` / decidable predicates over arbitrary types).
