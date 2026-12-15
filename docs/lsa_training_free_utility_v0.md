# LSA-02U: Frozen-checkpoint recurrence, endpoint displacement and paired utility

Status: additive mathematical and evaluation notation, 2026-12-15. Ordinary mathematical arguments plus independently executable finite witnesses in [LOOP-UTILITY-01](../research/loop_utility_01/README.md). No trained-model results or Lean proofs. The [LSA-02 typed calculus](lsa_typed_architecture_calculus_v0.md) remains canonical; previous registry identities, gradient alignment and sealed outcomes are unchanged.

Source: Chen, Li, Liang, Lao and Liu, [Training-Free Looped Transformers, arXiv:2605.23872v1](https://arxiv.org/html/2605.23872v1), §§2.1–2.3, Eq. (1)–(16), Appendices C, G, N. Their frozen mid-stack retrofit distinguishes whole-window and single-layer repetition, damping and endpoint anchoring. The motivating Feijiang Han post ([X](https://x.com/feijianghan/status/2132668400056885753)) describes substantial answer-level churn; its counts are illustrative here. We have no raw outcomes, denominator, independently reproduced experiment, or verified review scores.

## 1. Architecture versus inference wrapper

Retain A=(S, Phi, w, rho, g, sigma, pi): S is the register interface, Phi the physical modules, w the execution word, rho the residual parameterization, g the gradient-visibility mask, sigma the loss sites, and pi the carry rule. In particular, g is never a window map, pi is never a stopping policy, and kappa_g remains a training-visit gradient-alignment statistic.

Let A_pre and theta_star denote the architecture and parameter checkpoint that were trained. An inference-retrofit record is

    R = (A_pre, theta_star, Xi, E_eval)
    Xi = (I, K, mu, T_int, eta, chi, tau)

I=[a,b] is an inclusive, zero-based window, K is an integer stage budget, mu is the granularity (window or layer), T_int is the integrator and coefficient schedule, eta specifies routing (including whether decisions are frozen or recomputed), chi is cache transaction semantics, and tau is the exit rule. E_eval names the prompt, positions, readout, scoring procedure and replay environment. Record actual executed visits, stage budgets, precision, RNG, checkpoint and tokenizer hashes separately. Inference runs have no parameter gradients; the training g and sigma remain historical metadata rather than claiming those gradients were evaluated.

For a fixed input and declared auxiliary context, write the full residual-state maps in execution order as P (prelude), U_I=U_b o ... o U_a (window), C (coda), and q (actual scoring readout). The baseline output is q o C o U_I o P. If all maps are deterministic, side-effect-free on the intervened state and have common typed residual domain X, define

    F_U(z) = U(z) - z
    D_h[U](z) = z + h F_U(z)
    R_K[U] = D_(1/K)[U]^K
    H_(K,beta)[U](z) = beta U(z) + (1-beta) R_K[U](z), 0 <= beta <= 1.

The subtraction and interpolation require a vector-space register (or explicitly declared chart), not an arbitrary typed state product. For other registers use explicit read, write, snapshot/restore and commit rules. Never blend cache tensors, token indices, router choices or certified candidate states through this formula by implication.

For the naive strategy (h=1), whole-window word (a ... b)^K and layer word a^K ... b^K instantiate ordinary LSA powers. Damped whole-window execution evaluates U_I into scratch then combines its input and output at each stage. This differs from damping each constituent layer. Parameter tying is unchanged among repeated evaluations of the same physical module.

    window-mode: M = R_K[U_I]
    layer-mode:  M = R_K[U_b] o ... o R_K[U_a]
    evaluated output: q o C o M o P

Use H instead of R for anchored endpoints, with beta applied at the specified granularity. More general tableaux, heavy-ball and stopping variants require their stage dependencies and scratch registers in T_int. An identity cache policy for a cache-disabled, full-sequence prefill run is a separate execution regime from generation. For generation, specify snapshot, restore, first/last committed KV, position IDs, and routing scope. K=1 reduces to the base map in the above formulas; actual wrapper equivalence requires a replay test over the full interface. Stage-level MoE routing cannot be inferred from the layer word alone.

Exact witness: U_a(z)=z+1, U_b(z)=2z, z=1, K=2. The base window endpoint is 4, whole-window Euler yields 19/4, and layer-mode yields 9/2. The same K and physical modules admit distinct outputs. With a window of m layers, both unanchored Euler modes use Km logical layer applications when there is no early exit; count any anchor evaluation, head calls, caching, routing and scratch overhead as implemented.

## 2. Displacement from the trained endpoint

Define E_K(z)=R_K[U](z)-U(z). This is endpoint displacement from the discrete trained computation, distinct from numerical error against an ODE solution. For an autonomous L-Lipschitz residual field F_U on a domain containing the starting state and all stages, put M=||F_U(z)||, h=1/K. The following holds for any norm:

    ||E_K(z)|| <= (M/L) ((1+L/K)^K - 1 - L),  L>0.        (U1)

For L=0 the displacement is zero. To prove U1, let z_0=z and z_(j+1)=z_j+h F_U(z_j). The recurrence

    ||z_(j+1)-z|| <= (1+hL)||z_j-z|| + hM

gives ||z_j-z|| <= (M/L)((1+hL)^j-1). Subtract the trained endpoint from the substepped endpoint and sum h(F_U(z_j)-F_U(z)) over j=0,...,K-1. The geometric sum gives U1. A nonnegative scalar linear slope attains equality, including an affine constant term. The anchored displacement is exactly (1-beta) E_K(z). In the scalar U(z)=2z case at z=1, R_2(z)=9/4 and lim_K R_K(z)=e, whereas U(z)=2. A scalar threshold of 17/8 changes the predicted class at K=2. The direction of correctness depends on the task label.

If the complete suffix readout q o C is H-Lipschitz into the infinity norm on the relevant pair of endpoints, and the baseline winning score exceeds every competitor by margin m(z)>0, then

    2 H ||E_K(z)|| < m(z)

is sufficient for preserving that baseline's unique winner; use (1-beta)||E_K|| for anchoring. This follows from the triangle inequality on the two class scores. A baseline prediction can already be incorrect. This certificate only preserves that prediction under the stipulated norm bound, precision, cache/routing context and score semantics; an estimated Jacobian at one point is not a uniform Lipschitz certificate. Computing the base coda and margin may itself consume significant compute. Autoregressive sequence equality would require per-prefix invariance plus deterministic decoding and cache consistency.

## 3. Paired correctness ledger

Fix the checkpoint, input x, target y, scoring function, base action B and candidate action M. Define binary outcomes c_B(x), c_M(x) and signed intervention utility

    u_M(x) = c_M(x)-c_B(x) in {-1,0,+1}.
    n_ij = count(c_B=i, c_M=j), i,j in {0,1}.

For n scored cases, report accuracy change (n_01-n_10)/n, repair mass n_01/n, regression mass n_10/n, and correctness churn (n_01+n_10)/n. Among changed cases the beneficial fraction is n_01/(n_01+n_10); mark it undefined for no changes. Also report conditional repair n_01/(n_00+n_01) and conditional regression n_10/(n_10+n_11) with the same zero-denominator convention. Separately log output changes among 00 and 11: correctness ties can conceal different answers.

An oracle selecting B or M with the true label has accuracy (n_01+n_10+n_11)/n. Its gain over baseline is n_01/n, over always-M is n_10/n. This is candidate-specific headroom rather than an attainable controller. Han's illustrative 30 repairs and 25 regressions give five net additional correct answers and 55 correctness flips. Oracle headroom is 30 additional correct answers; unconditional gains can be small despite extensive churn. No accuracy rate or significance follows without a denominator and sampling design.

For an independently sampled root r, aggregate its paired case utilities first. Population claims use the equal-root macro estimator and a separately reported case-weighted measure, following FSI-01. Do not discard n_00 or n_11.

## 4. Selector value and observable quotients

Let Z(x) be a declared feature record available at a particular decision cut; a selector d(Z) in {0,1} chooses the loop action. Let v(x)=u_M(x)-lambda DeltaC(x) for a nonnegative predeclared incremental resource penalty in consistent units. One may instead use the accuracy/resource Pareto ledger. Then

    V(d) = E[d(Z)v]
    V_oracle = E[max(v,0)]
    V_Z = E[max(E[v | Z],0)]
    V_oracle - V(d) = E[max(v,0)-d(Z)v] >= 0.

The feature-constrained optimum follows by conditioning on Z and choosing the sign of the conditional mean. Jensen's inequality gives V_Z <= V_oracle. With lambda=0, write E[u_M|Z]=Pr(repair|Z)-Pr(regression|Z). A predictor of instability or discordance alone can fail to estimate that signed difference.

For an exact finite feature partition, multiply by n: optimal feature-gated value is the sum over fibers of max(0,sum of v in the fiber). Opposite-signed utilities within a fiber induce irreducible regret for a selector restricted to that feature. This complements the [EVALSA finite observability work](../research/evalsa_linear/README.md): equivalence is relative to the declared information and decision objective. Mixed outcomes for one observed feature do not establish impossibility for all internal information. Feature-conditioned optimum with labels is a descriptive oracle ceiling on the evaluated sample; estimating it on finite bins can overfit.

Use Z_pre, Z_mid and Z_post for respectively before incremental loop work, after a partial rollout, and after completing candidate evaluation. Charge all feature extraction, coda evaluations, rejected proposals and fallback computation to the actual policy. A post-hoc selector using both completions addresses answer selection; its cost includes both evaluated paths (shared-prefix accounting permitted). No compute-saving claim is valid from an oracle evaluated after paying for the work it purports to avoid.

## 5. Evidence classes

Endpoint displacement, norm, cosine, Jacobian and Fourier summaries are forward-state measurements, distinct from kappa_g and from proof of improved reasoning. Paired outcome differences measure behavioral intervention effects under a fixed protocol. A calibrated predictor of such effects is observational unless a separately registered matched causal intervention supports mediation. Certified external answer verification has its own stated soundness/completeness conditions. The above propositions and exact finite witnesses establish algebraic laws, not empirical predictability or neural reliability. The new protocol leaves every existing sealed cohort untouched.

## 6. Addendum LSA-02U v1: Controller Object and Three-Clock Extension (2026-12-15)

See [LSA-02U v1 inference-time controller algebra](lsa_inference_controller_v1.md) and [`lsa/retrofit.py`](../lsa/retrofit.py). It retains $A=(S,\Phi,w,\rho,g,\sigma,\pi)$ and all existing architecture hashes untouched while adding the controller object $\mathcal K=(\mathcal Z,\mathcal A,\nu,d,\ell)$, transactional branching/rollback semantics, stage-0 anchor reuse, three orthogonal clocks $(t_{\mathrm{rec}},t_{\mathrm{obs}},t_{\mathrm{ver}})$, certified candidate-state preservation, Blackwell/VoI bounds, and a finite-horizon budgeted Bellman DP formulation (kernel-verified in [`research/loop_utility_01/lean/LoopUtility01.lean`](../research/loop_utility_01/lean/LoopUtility01.lean)).
