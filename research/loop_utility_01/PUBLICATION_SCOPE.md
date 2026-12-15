# LOOP-UTILITY-01: publication scope audit (LSA-02U)

Applies to the immutable completed bundle at ad3da71f152fa6b2d7eed0c7d23db161bf2e8bc1. This addendum supersedes broader wording in its report, mathematical audit and proposed interface. Historical receipts, canonical identities, tests and sealed cohorts are unchanged. Remote source inspected; Lean and native runs have not been independently replayed in this audit.

## Mathematical scope

- The Lean endpoint theorem endpoint_displacement_U1 is an integer, cleared-denominator recurrence inequality given hstep and htele. It does not formalize general real normed spaces, ODE existence or Euler convergence. The normed-space argument in LSA-02U is an ordinary analytic derivation under its stated Lipschitz hypotheses. The Pinsker consequence is likewise analytic, not a Lean-kernel theorem. Read every Lean signature for its domain and assumptions.
- The U1 upper bound is strictly increasing with K when L,M>0. Actual endpoint displacement need not increase. Damped-versus-naive worst-case bounds do not order all realized trajectories or their accuracy. Midpoint RK2 had larger measured displacement in the tested windows and has this ordering for some scalar examples; a universal RK2-vs-Euler displacement inequality is false.
- Exact counterexample: let F be continuous piecewise linear with F(0)=1, F(1/4)=1, F(1/2)=3, F(5/4)=1, extended constantly on both outside rays. This is globally Lipschitz. U(z)=z+F(z), z=0, K=2, h=1/2. Baseline U(0)=1. Euler visits 0,1/2,2; midpoint RK2 visits 0,1/2,1. Thus their distances to the trained endpoint are respectively 1 and 0. Increased integration order need not increase displacement.
- The finite TV ceiling applies to the positive and negative utility-weighted feature distributions (if either total mass is zero, static is optimal and no conditional TV is needed). With uncosted signed binary correctness, these are conditional repair/regression distributions. Mutual-information version uses the distribution conditioned on discordance, natural-log information units. The finite proof and analytic corollary have separate evidence classes.
- Declining observed relative-step ratios and local DMD eigenvalues on Basil trajectories are local measurements, not a certified contraction map on an invariant domain. Comparisons between different checkpoints do not isolate recurrence training as a causal intervention.

## Empirical scope

All neural outcomes are development evidence. Exact McNemar p-values, even small ones, are nominal diagnostics under the assumed sampling design. FSI confirmation remains BLOCKED. Observed oracle headroom is a ceiling on that finite evaluated set for that action (or declared action set); it is not a population upper bound. The failed feature tournament supports the reported negative development result, not impossibility for all neural selectors. The 4B results were weight-only INT8 on RTX 3050 with a finite BF16 parity audit. No claim of full BF16 parity, 5080 throughput or multi-token generation follows.

## TraceFixer scope and economics

tracefixer_demo.py reads precomputed model candidate receipts, reconstructs benchmark instances, invokes the external checker, and accounts for logical layer visits and verifier calls. It is a replayed policy demonstration, not a live cascade latency benchmark; sharing, caching and resource accounting need native validation. Its fixed finite arm sequence is a bound on attempts, not an enforced wall-clock budget.

benchmarks.py:verify_item_choice computes the exact arithmetic expression or simulates the symbolic state machine before comparing a proposed option. The direct solver can therefore return that answer itself. Include solver-only, verifier-only enumeration where appropriate, standard resampling, native recurrence and exact/specialized search as comparators. There is no demonstrated neural economic advantage from this demo.

A sound checker guarantees that every accepted candidate satisfies the checked predicate. To guarantee preservation of baseline correctness, retain the original answer if no candidate is accepted, or assume the checker accepts every correct baseline and commit it immediately. If unresolved/unknown emits abstention scored as failure, soundness alone does not guarantee zero baseline regressions; report acceptance, coverage, abstention and raw correctness separately. A checker for a partial specification certifies only that predicate; requirement completeness is a separate obligation. A rejected candidate may only be deduplicated if the checker returned a definitive stable rejection under the same full instance/specification/checker identity. UNKNOWN or timeout is not a negative certificate.

## Successor

Retain the frozen-selector stop decision. LOOP-UTILITY-02 tests certificate proposal search on public synthetic mathematical tasks where checking an explicitly proposed witness may be materially cheaper than constructing one. Measure that asymmetry, never assume it. Preserve all legacy receipts.
