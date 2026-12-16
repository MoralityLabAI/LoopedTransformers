# LSA-02U v1: Inference-Time Controller Algebra, Three-Clock Semantics, and Budgeted Bellman Formulation

**Status:** additive mathematical and type-level extension of [LSA-02U v0](lsa_training_free_utility_v0.md) and [LSA-02](lsa_typed_architecture_calculus_v0.md), 2026-12-15.  
**Backward compatibility:** The canonical architecture tuple $A = (S, \Phi, w, \rho, g, \sigma, \pi)$, existing `lsa.canonical.algebra_hash` digests, gradient-visibility symbols ($g$, $\kappa_g$, $\sigma$, $\pi$), and all sealed cohorts remain **strictly unchanged**.  
**Companion artifacts:** Lean 4 kernel proofs in [`research/loop_utility_01/lean/LoopUtility01.lean`](../research/loop_utility_01/lean/LoopUtility01.lean); typed reference implementation in [`lsa/retrofit.py`](../lsa/retrofit.py).

---

## 1. Preserving $A$ and Adding the Controller Object $\mathcal K$

Retain the trained architecture record verbatim:
$$A_{\text{pre}} = (S, \Phi, w, \rho, g, \sigma, \pi),$$
where $g$ is strictly the training gradient-visibility mask, $\kappa_g$ is strictly a training-visit gradient-alignment statistic, $\sigma$ names training loss sites, and $\pi$ is the inter-segment carry rule.

A **controlled inference-retrofit record** extends LSA-02U v0's $R = (A_{\text{pre}}, \theta^\star, \Xi, E_{\text{eval}})$ by pairing the operator family $\Xi$ with an explicit controller object $\mathcal K$:
$$R_{\text{ctrl}} = (A_{\text{pre}}, \theta^\star, \Xi, \mathcal K, E_{\text{eval}}), \qquad \mathcal K = (\mathcal Z, \mathcal A, \nu, d, \ell).$$

| Field | Mathematical Type | Role and Accounting Rule |
| --- | --- | --- |
| $\mathcal Z = (\mathcal Z_t)_{t \ge 0}$ | Typed observable filtration / quotient family | Declares the information available at each decision cut ($\mathcal Z_{\text{pre}}, \mathcal Z_{\text{mid}}, \mathcal Z_{\text{post}}$), equipped with Blackwell order $\preceq_{\text{BW}}$. |
| $\mathcal A$ | Finite admissible action set containing baseline $a_0$ | Candidate recurrence schedules `(I, K, mu, T_int, beta)`, incremental stage steps, rollback/commit operators. Baseline $a_0$ satisfies $u_{a_0} \equiv 0$, $\Delta C_{a_0} \equiv 0$. |
| $\nu$ | Observation-acquisition policy $(h_t, B_t) \mapsto \omega_t \in \Omega_{\text{obs}}$ | Selects which measurement to acquire next (`none`, residual norm, coda readout, directional Jacobian, spectral summary, external verifier) subject to budget $B_t$, charging exact cost $c_{\text{obs}}(\omega_t)$. |
| $d$ | Conditional schedule / stopping policy $(h_t, B_t) \mapsto a \in \mathcal A$ | Decides whether to stop and commit a preserved candidate branch or execute another recurrence/branch step. |
| $\ell$ | Resource-sensitive objective $(u, \Delta C) \mapsto u - \lambda \Delta C$ (or Pareto vector) | Evaluates realized correctness utility minus predeclared incremental compute penalty (charging **all** executed steps, probes, coda readouts, rejected branches, and verifier calls). |

---

## 2. Three Orthogonal Clocks: $(t_{\text{rec}}, t_{\text{obs}}, t_{\text{ver}})$

Inference control separates three fundamentally different computational and epistemic operations into distinct non-negative integer clocks:

1. **Recurrence clock $t_{\text{rec}}$:** increments solely on latent transformer block applications inside the intervened window (or native recurrent core). Measures forward latent depth expenditure.
2. **Observation clock $t_{\text{obs}}$:** increments solely on internal measurement actions executed by $\nu$ (e.g., coda evaluations `q o C`, finite-difference Jacobian-vector products, trajectory DFT/DMD projections, weight-subspace projections). Never modifies the latent state or authority.
3. **Verification clock $t_{\text{ver}}$:** increments solely on calls to an **environment-owned, sound external verifier** $\mathcal V$ (e.g., arithmetic checker, symbolic trace validator, Lean kernel). Model-produced text or hidden states **never** advance $t_{\text{ver}}$ or alter verification authority.

Total incremental resource consumption is a vector
$$\Delta C = \bigl(\Delta \text{layer\_visits},\; \Delta \text{coda\_calls},\; \Delta \text{head\_calls},\; \Delta \text{verifier\_calls},\; \Delta \text{scratch\_bytes},\; \Delta \text{kv\_bytes},\; \Delta \text{wall\_ms}\bigr),$$
projected to a scalar penalty $\lambda \cdot \Delta C$ only when a predeclared trade-off vector $\lambda \ge 0$ is registered.

---

## 3. Operational Semantics of Controlled Latent Trajectories

Let the typed runtime state be
$$\Sigma = (z,\; \kappa_{\text{KV}},\; \eta_{\text{route}},\; \alpha_{\text{cand}},\; B,\; \tau),$$
where $z \in X$ is the vector-space residual register, $\kappa_{\text{KV}}$ is the explicit KV-cache register (empty/`None` in cache-disabled prefill), $\eta_{\text{route}}$ holds MoE/routing decisions if present, $\alpha_{\text{cand}} \in \mathcal L = \prod_s \mathcal P(D_s)$ is the LSA-02 certified candidate lattice state, $B \ge 0$ is the remaining compute budget, and $\tau = (t_{\text{rec}}, t_{\text{obs}}, t_{\text{ver}})$ is the three-clock vector.

### 3.1 Shared-Prefix Computation & Stage-0 Anchor Reuse
- Prelude $P(x)$ is evaluated **once**, producing the shared root state $z_{\text{pre}} = P(x)$.
- All candidate recurrence arms originating at window entry $a$ share $z_{\text{pre}}$ without re-executing $P$.
- **Stage-0 anchor reuse (Audit Finding A3):** Evaluating the first Euler substep $z_1 = z_{\text{pre}} + \frac{1}{K}(U_I(z_{\text{pre}}) - z_{\text{pre}})$ already computes $z_{\text{base}} = U_I(z_{\text{pre}})$. Retaining $z_{\text{base}}$ in a scratch register allows both:
  1. Exact anchored endpoints $H_{K,\beta}[U_I](z_{\text{pre}}) = \beta z_{\text{base}} + (1 - \beta) z_K$ at **zero extra layer calls** ($K m$ instead of $(K+1)m$), and
  2. Zero-cost rollback to the exact $K=1$ baseline endpoint $z_{\text{base}}$ if a candidate branch is rejected.

### 3.2 Branching Latent Trajectories, Partial Rollout, and Transactional Rollback
- **Snapshot (`snap`):** Captures an immutable deep copy of `(z, kv_snapshot, router_snapshot)` under a fresh `branch_id`, incrementing `scratch_bytes` explicitly.
- **Branch (`fork`):** Creates child branch $b'$ from a snapshot `snap(b)` without mutating parent branch $b$. Two branches `(K=2 Euler)` and `(K=2 Layer)` evolve independently from `z_pre`.
- **Partial rollout (`step`):** Advances branch $b$ by one stage $j \to j+1$ (incrementing $t_{\text{rec}}$ by window width $m$ or layer width $1$ and decrementing $B$).
- **Rollback (`restore`):** Discards branch $b'$ and restores `snap(b)`. Crucially, **rollback restores state but NEVER refunds clocks or budget**: the expended $(t_{\text{rec}}, t_{\text{obs}}, t_{\text{ver}})$ and $\Delta C$ of rejected rollouts remain permanently charged to the controller ledger.
- **KV-cache transaction contract (generation regime):** Autoregressive generation must explicitly declare whether $\kappa_{\text{KV}}$ uses `snapshot_restore` (re-evaluating K/V per stage into isolated scratch and committing only the final accepted stage's K/V), `first_commit` (freezing stage-0 K/V across stages), or `cache_disabled_prefill`. Blending KV tensors across stages is forbidden.

### 3.3 Coda Evaluation as an Information-Acquisition Action
Evaluating the suffix readout on any intermediate or branch state $z_b$ is modeled as an explicit observation action
$$\omega_{\text{coda}}(b) : \Sigma \mapsto \bigl(q(C(z_b)),\; \Sigma'\bigr),$$
where $\Sigma'$ preserves $(z_b, \kappa_{\text{KV}}, \eta_{\text{route}}, \alpha_{\text{cand}})$ identically, increments $t_{\text{obs}} \leftarrow t_{\text{obs}} + 1$, and charges the exact coda layer visits $|C|$ plus LM-head projection cost to $\Delta C$ and $B$.
- **Pre-incremental vs post-coda distinction:** Using baseline margin $m(x)$ from $q(C(U_I(z_{\text{pre}})))$ to gate recurrence *is* an observation action that has already paid one full baseline pass $P + U_I + C + q$. It cannot be accounted as "zero-cost pre-window routing."

### 3.4 Certified Candidate-State Preservation
Following LSA-02 §5, neural branches may propose candidate answers $y_b = \arg\max q(C(z_b))$ with provenance tag `NEURAL_PROPOSAL`.
- No transition of $t_{\text{rec}}$ or $t_{\text{obs}}$ may narrow or overwrite $\alpha_{\text{cand}}$.
- Only an authoritative external verification action ($t_{\text{ver}} \leftarrow t_{\text{ver}} + 1$) returning a verified constraint $q_{\text{ver}}$ may update $\alpha_{\text{cand}} \leftarrow \alpha_{\text{cand}} \wedge q_{\text{ver}}$.
- Under a sound verifier $\mathcal V$, an escalate-and-fallback controller that commits $y_{\text{loop}}$ only when $\mathcal V(x, y_{\text{loop}}) = \text{PASS}$ and $\mathcal V(x, y_{\text{base}}) = \text{FAIL}$ guarantees **zero verified regressions** ($n_{10}^{\text{ctrl}} = 0$) by construction, converting the recurrence lottery into bounded-cost verified search whose net value is governed by verifier cost vs repair rate.

### 3.5 Information Refinement and Attainable Utility
Along a controller episode, observation actions refine the controller's observable filtration $\mathcal Z_0 \preceq_{\text{BW}} \mathcal Z_1 \preceq_{\text{BW}} \dots \preceq_{\text{BW}} \mathcal Z_T$.
By the Lean-verified theorems in [`LoopUtility01.lean`](../research/loop_utility_01/lean/LoopUtility01.lean):
1. **Blackwell monotonicity (`blackwell_garbling_monotonicity`):** Gross attainable utility is non-decreasing: $V_{\mathcal Z_t} \le V_{\mathcal Z_{t+1}} \le V_{\text{oracle}}$.
2. **Irreducible regret (`binary_irreducible_regret_exact`):** At cut $t$, remaining headroom is bounded exactly by $\sum_z \min(P_z, N_z)$.
3. **Costed observation obstruction (`costed_observation_obstruction`):** Whenever an observation action $\omega$ costs $\lambda c(\omega) > V_{\text{oracle}} - V_{\mathcal Z_t}$, executing $\omega$ is **provably net-suboptimal** regardless of its predictive power.

---

## 4. Finite-Horizon Bellman Formulation over Observable State and Compute Budget

Let $h \in \mathcal H$ denote the controller's finite observable summary state (e.g., discretized `(confidence_bin, residual_norm_bin, stage_index, verified_flag)`), and let $B \in \mathbb N$ denote the remaining integer compute budget. Let $\mathcal A_{\text{commit}}(h)$ be the preserved candidate branches available for immediate commit (always containing baseline $a_0$), and let $\Omega(h, B) = \{\omega : 1 \le c(\omega) \le B\}$ be the affordable observation or recurrence continuation actions.

Define the terminal commit value and Bellman recursion:
$$J_0(h) = \max_{a \in \mathcal A_{\text{commit}}(h)} \mathbb E[v_a \mid h],$$
$$J_B(h) = \max\!\left\{\, J_0(h),\; \max_{\omega \in \Omega(h, B)} \Bigl(\mathbb E\bigl[J_{B - c(\omega)}(h') \mid h, \omega\bigr] - \lambda c(\omega)\Bigr) \right\}.$$

**Verified properties (`bellman_optimality_and_baseline_dominance` in Lean 4):**
1. $J_B(h)$ dominates every non-anticipating adaptive stopping and observation policy within budget $B$;
2. The greedy Bellman policy $\pi^\star(B, h)$ attains $J_B(h)$ exactly;
3. Because immediate baseline commit is always admissible, $J_B(h) \ge J_0(h) \ge 0$ (baseline dominance).

**Scope & Tractability Boundary (Negative/Limitation Analysis):**
- **When Bellman DP is useful:** When $\mathcal H$ is a small finite observable quotient (e.g., 2–4 stage selective escalation: `cheap pre-window norm -> optional baseline coda -> optional K=2 loop -> optional verifier/K=3 fallback`, giving $|\mathcal H| \le 10^2$ and $B \le 8$). Here exact backward induction runs in microseconds and cleanly reveals whether intermediate observations justify their cost.
- **When Bellman DP breaks down:** On raw continuous hidden states $z \in \mathbb R^d$ ($d \ge 1024$), the transition kernel $P(h' \mid h, \omega)$ is unknown, high-dimensional, and non-Markovian once compressed into lossy scalar summaries (a lossy quotient violates the Markov property unless it is a sufficient statistic for future transitions and payoffs). Fitting a Bellman value table on finite neural development data can easily overfit; therefore any learned controller must be evaluated strictly out-of-sample across held-out independent roots and families.

## Successor: LSA-02CSP

See [bounded certified proposal search](lsa_certificate_search_v0.md) for an orthogonal certificate-search contract, cost-adjusted monitorability diagnostic, explicit abstention and budget semantics. The [LU01 publication scope audit](../research/loop_utility_01/PUBLICATION_SCOPE.md) clarifies the theorem and verifier scope of this document; [LU02](../research/loop_utility_02/README.md) contains a finite preflight and development-only protocol. Existing architecture identities remain unchanged.
