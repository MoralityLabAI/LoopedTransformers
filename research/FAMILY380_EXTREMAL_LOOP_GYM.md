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


## EXTREMAL-12/13: universal polyhedral memory and incremental repair

EvalMath PR #122 implements a universal anchor frontier supporting changing nuisance prices and focus subsets, with exact unsafe witness polyhedra and disjoint safe-box complements. 1920 point and 2240 block-grid checks pass. A favorable changing-price analytic workload at R up to 10^30 needs 80 universal construction nodes versus 1259 pointwise, plus 118 lookup comparisons; scoped construction needs 60 nodes. Prefix transport certifies safe regions monotonically and revalidates negative witnesses; unknown uses exact fallback. Dirty-anchor repair reuses all still-valid witnesses and skips anchors whose complete cover survives; 360 repairs match cold reconstruction, 4733 vs 10022 graph nodes, 131 zero-node updates. Treat this as a source-safe symbolic memory/control target, not neural causal evidence. Test learned promotion/eviction and repair scheduling with exact gates, measured bytes/compute, explicit unknown and stale-witness costs, and strong exact comparators. No protected confirmation roots opened.


## EXTREMAL-14: learned cache admission and scope control

EvalMath PR #122 now has a stateful fitted 17-feature/four-head cost selector and exact frontier resource gym. 24 public training roots, 288 action costs, 12 separate development roots. All 396 classifications per arm verify. Fitted work 26133 vs pointwise 43356, but fixed build-once transport 25582 wins overall. At retained serialized caps 512/1024/4096, preferred policy changes from pointwise to scoped to transport. Expensive rejected builds are an observed failure mode. Cross-scope opt-in projects covered anchor witnesses without graph search (36 pure universal-to-scoped cases), but rebuilding incompatible anchors and comparing records may cost more. Train an admission/promotion/eviction proposal model with exact external verifier and costs for failed proposals, compare strongest fixed controls, retain root-level separation. This is symbolic development evidence, not a recurrent neural mechanism or measured runtime result. Existing confirmation seals remain intact.


## EXTREMAL-15: preconstruction cache gate

Cap-aware pilot in EvalMath PR #122 learns four action costs and two candidate-byte estimates using 26 public features (162 coefficients). A deterministic lower-bound gate uses known-possible anchors from singleton hypotheses and prior valid witnesses. At 1 KiB retained JSON limit, learned gate work 33441 vs fixed scoped 42093 on 12 fresh public roots; fixed point or transport remains stronger at the other caps. All 14256 arm decisions exact, no over-cap retained payloads. Actual runtime overhead not included in the proxy; audit shows false admit and false reject predictions. Keep independent proof/byte checks on actual construction and train policy as a proposal only. Follow-up finite-horizon objective should account for future reuse, not simply current-batch cost. Native mechanisms and confirmation remain untested.


## EXTREMAL-16: planning cache reuse across epochs

Exact finite-horizon teacher in EvalMath PR #122 gives continuation cost for each P/T/U/S action using future requests offline. Student observes public current/past inputs and horizon only. Matched fitted immediate/horizon models use 25 features and 104 coefficients; 931 training states from 24 public roots, 3724 action pairs. Fresh 12-root development gives 190649 immediate vs 223938 horizon work in aggregate; exact myopic 141629, DP 137900. At 2048 the horizon fit improves by 14.26%, but at 4096 it changes scope on three roots and incurs a severe shifting-scope tail. All exact optimum costs are unchanged at those caps. Use as a negative control for raw cost-to-go distillation; test advantage-centered and cap-conditioned targets under fresh public roots and preserve verifier gates. No measured neural improvement, runtime or protected confirmation.


## EXTREMAL-17: advantage-label and invariance controls

New public matched fits in EvalMath #122 compare immediate, raw horizon, common-centered log, relative and absolute regret, and pairwise gaps. 936 training states/3744 labels; 16 new development roots; all 29568 arm decisions verify. Raw Q improves 3.67% vs immediate proxy; normalized/pairwise targets have little additional gain; sqrt absolute loses. Common log centering exactly preserves rankings for equally regularized linear heads, so use it as an algebraic null. Saturating cap features at 2048 yields identical 2048/4096 decisions when full reachable transition graphs match (all 16 new roots); this is a conditional invariance control, not a universal cap theorem. Fitted work remains above privileged myopic/DP, and 512-byte construction rejection is a negative result. Integrate admission prediction and exact byte/verification gate prospectively; report controller and true compute costs. No native recurrent mechanism or scientific confirmation.


## EXTREMAL-18: gate overhead and simple-policy comparator

EvalMath #122 combines a saturated relative-horizon fit (104 coefficients) with two candidate-size heads (64 coefficients) and lazy exact preconstruction bounds. 934 training states, 16 new public development roots, all 21120 selected decisions exact. Gating reduces rejected builds from 36 to 12, or 3 with pointwise guard at 512. Strong cap-band still wins raw proxy 149076 vs guarded 157487; adding explicitly counted but uncalibrated gate/controller overhead makes the gap larger. At 1024 only, raw size-gated work beats fixed transport, but the augmented proxy loses. All high-cap equal transition graphs preserve action sequence. This supplies a negative resource-control comparator: do not equate extra recurrent decision complexity with net speed. Next optimize canonical receipt encoding and incremental admission; measure actual compute before proposing physical neural effect. No native mechanism, protected roots or paid inference.


## EXTREMAL-19: compact symbolic recurrent memory

EvalMath #122 replaces repeated receipt metadata with a canonical self-contained varint/mask witness encoding. Derive anchor demand/relative values from witness vectors; preserve history and lookup order. 98 candidate receipts 73424 -> 3749 bytes, all 25344 selected classifications exact, maximum compact candidate 83 bytes. Binary transport at cap128 proxy 37382 vs pointwise 60048, zero failed admissions. Incremental byte spans reuse exact retained records/history; row validation and decoding still cost work. At very tight caps use sound preconstruction lower bound, not speculative learned prediction. Next direct packed lookup and actual native CPU measurements; do not interpret serialized bytes as neural memory or process RSS. No native causal experiment or scientific confirmation.


## EXTREMAL-20: executable sparse witness memory

Packed F3/v1 direct lookup in EvalMath #122 streams present demands using support masks and validates history once per view, checking stale counterexamples against appended observations. Exact Number arithmetic is gated by conservative scaled-surplus safe-integer bounds; BigInt fallback otherwise. 3527 lookup and 768 matched policy-epoch checks pass, 25344 classifications exact, no witness materialization in status-only mode. Transport at cap128 needs no expanded record decode; repair still uses expanded solver. Prior native codec benchmark passed with binary median elapsed 7.72ms vs pointwise 8.76ms, but CPU time higher and unrestricted JSON 6.96ms, so no robust speed conclusion. New direct packed native timing pending. Preserve exact external gate and distinguish compact serialized memory from neural or resident-memory effects. No protected confirmation or causal result.


## EXTREMAL-21: packed selective memory repair

EvalMath #122 revalidates old packed witnesses against suffix, keeps exact clean anchor groups as byte spans, materializes only valid dirty seeds, and runs explicitly partial graph reconstruction with global record-cap offset. 771 repair and 576 policy-epoch comparisons exact, 25344 selected classifications. At cap128 universal 216 expanded prior record decodes become 15 dirty materializations, scoped 111 becomes 1. Scope changes cold rebuild; exact cap/status handling. Previous native packed-streaming benchmark is negative against expanded lookup (74.80 vs 31.91ms high-reuse median wall). Storage and execution representations should be separated: transient sparse index and memoized suffix status are the next controls. New packed repair timing pending; no neural effect or scientific confirmation.


## EXTREMAL-22: execution index and immutable-history memo

EvalMath #122 separates F3/v1 retained bytes from transient sparse typed execution rows. Each demand decoded once; lazy suffix-validity memo preserves first failure and exact logical counters, bound to one immutable prepared history. All 38016 policy classifications and 10581 indexed transport comparisons pass. Actual suffix scans 8176 -> 489 on repeated audit; transport cap128 777 -> 180 with max 42 retained bytes and 120 typed index bytes excluding object overhead. Repair remains separately gated; empty-suffix fresh repairs get no suffix scan reduction. Previous native repair timing favors expanded baseline; new indexed timing pending. This is deterministic symbolic state reuse, not evidence of neural memory or mechanism. No protected confirmation.


## EXTREMAL-23: prepared expanded recurrent-state control

EvalMath #122 retains compact F3/v1 bytes and uses an opt-in expanded execution view with one prefix check and lazy per-record immutable suffix memo. 25344 policy classifications exact, 6986 prepared full + 6986 status-only comparisons. Memo scans 8408 -> 515; matched expanded and sparse memo transport both use 188 vs 842 suffix scans at cap128. Previous native indexed timing still favors expanded reference (25.35 vs 47.31ms repeated lookup median), motivating this direct representation control. Native prepared timing pending; no learned mechanism, timing improvement or resident-memory claim. All prior defaults unchanged.
