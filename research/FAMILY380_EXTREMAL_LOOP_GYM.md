# EXTREMAL-01 / FIXPOINT-01 recurrent inference

Canonical executable suite: [EvalMath family 380 branch](https://github.com/MoralityLabAI/EvalMath/tree/research/family380-certificate-first-20261129/gyms/Family380). Use its exact verifier as environment-owned truth. No protected roots or model rollouts have been used.

## Sources and scope

- [Kalai, 2026-11-28](https://gilkalai.wordpress.com/2026/11/28/the-polynomial-hirsch-conjecture-is-false-and-other-big-news-on-linear-programming/)
- [OpenAI LP manuscript and source](https://github.com/openai/math/tree/main/preprints/Strongly-polynomial-linear-programming-November-24-2026)
- [Extremal prices theorem and proof overview](https://github.com/openai/math/blob/main/preprints/Strongly-polynomial-linear-programming-November-24-2026/build/overview.tex)
- [OpenAI Hirsch manuscript and source](https://github.com/openai/math/tree/main/preprints/Superpolynomial-graph-diameter-of-simple-polytopes-November-24-2026)
- [Lean formalization scope/comparators](https://github.com/openai/math/blob/main/lean/docs/380.md)

The upstream rational RAM formalization covers feasibility and optimization certificates, polynomial instruction count and polynomial intermediate bit lengths. The paper also claims real-coefficient LP and convex QP, deterministic mean-payoff games in strongly polynomial time, and rational stochastic games in polynomial bit time. The latter extensions are not listed as formalized in the scope document. Hirsch is formalized for bounded simple rational polytopes, including low-dimensional face moves and objective-gap-separated vertices. A long path under one pivot rule does not establish a large graph diameter. A strongly polynomial algorithm need not be a practically fast solver. We reviewed statements/scope and selected proof primitives, not the entire upstream proof or a Lean replay.

Environment: public price p, observed label z, transcript, remaining query budget; hidden demands never enter the policy. The teacher enumerates consistent hypotheses on the small domain and emits a certificate x that satisfies all of them. Each loop selects a price or stops and returns x. Include a reject action when budget is exhausted. Store actual query/answer bits and verifier work. Native checkpoint arms: fixed depth, recurrence with adaptive stop, transcript-only equal-token baseline, random-price sham, analytical minimax ceiling. Compare adaptive policy to nonadaptive pair-separation (19 worst-case versus adaptive 7 on finite development fixtures); the latter is not an optimal static bound. Test arbitrary legal nuisance responses and tied extrema, random permutations, scaled demand ranges and unseen support. Do not give model hidden sign, true demand, candidate count from privileged verifier, or target certificate.

FIXPOINT extension: scalar and coupled rational affine contractions; query state and oracle T(x), certificate residual and known Lipschitz bound. The sign of residual is trustworthy at a maximal-error coordinate; it is not reliable on every coordinate. Test loop stopping under exact residual, fixed depth, ordinary iteration, scalar bracket, and sound coupled solver. Freeze precision and oracle-bit budgets. 

Native causal work is blocked until independent development roots, physical dose, matched sham, source-safe controls, preflight and sealed confirmation plan are available. Proposed primary is +8pp certificate-valid success over strongest matched baseline. Follow EvalMath FSI-01; 59 fresh sham worlds minimum for a 95/95 sample-max floor; no protected roots touched. Current evidence exact finite-domain only.

## EXTREMAL-03 exact compactification primitive

The EvalMath branch contains cell_moments.mjs, implicit_market.mjs, market_1d.mjs. They test exact fixed-dimensional counts and first moments, tied option gains, shared wealth, and parent/child wealth recombination. Consider a recurrent memory that stores observable comparison-cell identities and per-cell wealth rather than individual demand guesses. Use exact aggregation to check each loop's utility and update; approximate cell merging must report its certificate failures. Compare to explicit experts under matched query budgets and report actual wall time and bytes separately. The symbolic finite reference is not evidence of an implemented neural mechanism. A general multidimensional implicit market optimizer and full recursive algorithm remain open. No training or protected data access.


## EXTREMAL-04: feedback starvation at short recurrent budgets

The exact finite reduced recursive schedule [3,1,1] consumed nine queries at the origin and returned an invalid certificate (63 unsatisfied survivors), while a flat market with nine queries produced a valid certificate. All local market optimum and wealth invariants held. This supplies a deterministic structural failure fixture for internal median aggregation and short-loop credit assignment. It does not demonstrate a trained neural failure or a failure of the paper's full schedule. A follow-up should compare budget allocation, flat query policy, adaptive novelty-triggered fallback based only on observed history, and a no-information sham. Match actual oracle calls, token/compute cost and physical intervention dose; do not use hidden verifier state as policy features. Preserve existing sealed cohorts and prospective root-level evidence gates.


## EXTREMAL-05/06: transcript-envelope memory

In 39 public development traces, novelty-triggered flat fallback recovered flat performance with extra market work. Exact terminal envelope extraction repaired five median failures (24/39 to 29/39) without further oracle calls; ten recursive traces were infeasible. New midpoint reference: given public-history greatest compatible demands, equalize opposing surpluses at each coordinate and query. The maximum positive conflict drops by >=1, yielding a tight 2R query bound. This is a strong exact finite-range baseline for recurrent policies. Maintain the transcript constraints plus envelope, since the envelope alone does not generally preserve future consistency. Test learned query/stop policies against midpoint, flat market and exact extractor under matched actual compute and query budgets. Compare error caused by acquisition versus readout; reserve unseen independent roots before training. No native mechanism claim; pseudopolynomial descent and linear-in-R query complexity remain limitations.


## EXTREMAL-07/08: range-sensitive recursive computation

The strongest exact reference now includes a graph envelope (negative-cycle detection, witness branching) and recursive slice bisection in EvalMath PR #122. The latter solves a lower-dimensional shifted-demand problem to obtain a reliable last-coordinate label, then bisects and recurses on the remaining coordinates. Its fixed-N query upper bound is O_N((1+log R)^N) and it returns an integer certificate. Hybrid dispatch selects min(2R,Q(N,R)). Compare learned policies to both exact references across dimension and range-bit strata, report oracle calls separately from arithmetic, and distinguish source-safe transcript memory from explicit enumeration in the external verifier. The all-positive large-range 2D fixture uses 10,914 queries at R=10^30. This is a deterministic exact reference, not a trained loop result. Native causal claims and confirmation remain blocked.


## EXTREMAL-09: exact reuse gate and elimination

EvalMath PR #122 now includes source-safe slice memory with a universal dominance check, block freezing, adaptive coordinate ordering, and bounded upper-cap propagation before expensive graph search. A returned cached slice can be reused only if the current full transcript rules out every positive nuisance surplus dominating all focus surpluses. Unknown proof status triggers the original slice solver. All 54 small public ablations pass; joint max conflict uses 242 vs 587 original slice oracle calls (additional proof work; midpoint remains preferable at small R). In the selected all-positive 2D R=10^30 trace, 206 vs 10914 calls and a single graph node, plus 31415 cap row checks. Three selected asymmetric histories exercise ordering; max-conflict 326 vs reverse 409 subsequent queries, but seeded legal cases favor min conflict. No native-model or universal ordering/speed claim. For neural policies, separate proposing cache reuse from external verification and hard-promote only certified memory.


## EXTREMAL-11: proof amortization and recurrent memory

A cached safe interval of a focus price remains safe under transcript refinement while nuisance prices are unchanged. The exact solver in EvalMath PR #122 uses anchored minimal-support witnesses to compute the full unsafe union; intervals may contain holes, so endpoint-only interpolation is unsound. 240 cases with 2220 explicit point checks pass. Eager cache construction is inefficient for nine sparse online fixtures (1748 vs 362 graph nodes at 242 oracle calls), while lazy promotion preserves baseline graph cost. On a separate dense 40-point fixed-transcript workload at ranges 16,1024,10^30, point/eager/lazy graph nodes are 320/34/63. All exact. This suggests a learned memory proposal/eviction or promotion policy with external certificate gate and separate cost accounting. Do not transfer unsafe labels to a refined history; safe reuse is monotone. The reference stores proof receipts rather than a succinct formal proof and the branch solver remains exponential in worst case. No native-model or held-out result.
