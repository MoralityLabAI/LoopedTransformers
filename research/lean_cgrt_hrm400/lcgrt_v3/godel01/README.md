# LCGRT-GODEL-01 · What did the prover need?

**One local proof, or one more tactic, was enough to rescue a real failure.** On the 20 originally loaded Arm 3C roots, increasing learned recurrent depth from 1 to 10 did not add a certified solve in either seed. Do not scale this recurrence variant on the present evidence. Test binding and closure on fresh modules before training a larger model.

[Methods](METHODS.md) · [Reproduction](REPRODUCE.md) · [Audit by theorem](results/audit.json) · [Hashes](manifest.json) · [Frozen development plan](PLAN.md)

## A small counterexample to the binding mechanism

The original hybrid failed on `single_punctured_abs`. The six-program grammar also failed. A follow-up matched the goal's sum with an earlier evaluation lemma and a bound on the resulting expression. A bare rewrite and application left precisely `ringChar L ≠ 2` open. The local context already contained `hL` with that type.

| Rewrite arguments, same two premises | Certified |
|---|---|
| None, or four holes | No in both cases |
| `L _ a b` | No |
| [`_ hL _ _`](results/Binding-6252c5f82e286e11-proof_only.lean) | Yes |
| [`L hL a b`](results/Binding-6252c5f82e286e11-bound.lean) | Yes |
| [No explicit arguments, then one extra assumption step](results/Binding-6252c5f82e286e11-one_more_step.lean) | Yes |

These [six fresh standalone runs](results/binding.json) isolate a binding/computation tradeoff in one template. The failing no-argument and all-hole forms rule out zero explicit values at fixed length in this family. The successful one-value form establishes a minimum of one. One closing tactic reduces that minimum to zero. The theorem and controls were selected during diagnosis. All are excluded from the policy score. There is no claim of proof-length minimality in Lean.

## Which extra observation is sufficient?

A decision is one of [six fixed programs](replay.py) that may use the causal environment. The coarse observation φ is the comparison marker extracted from a masked statement. Exact equality of that discrete output says nothing about equality of learned vectors. No continuous collision is claimed.

* Among 22 roots, 14 had empty success sets, seven had fully enumerated nonempty sets and one had certified successes but an unresolved action. [Six witness pairs](results/finite.json) have identical φ and disjoint, independently checked nonempty sets. [Lean](results/Replay.lean) checks disjointness, feasibility, the deterministic obstruction and restoration for each pair.
* For example, φ is ≤ for both [singularDeviation_nonneg](results/certificates/twingold/d79e1e7d1fb07132-positive.lean) and [familyLocalMean_abs](results/certificates/twingold/dbce98b695758d38-apply.lean). The former accepts positivity or split, the latter only application. Restoring the absolute-bar bit raises one-shot completion from 1/2 to 2/2, swapping it gives 0/2. On the other 20 attempted roots, restoring versus masking the bit changed **zero** outcomes. [Paired ablation](results/bit.json).
* On the seven fully classified solvable roots, exactly one of twelve fixed bits separates all required decisions. It asks whether the goal suffix contains more than five distinct ASCII identifiers. The fitted coarse lookup solves 4/7 and its refinement solves 7/7. It fails on `substitution_constant`, where the ring action rejects and two other actions certify. Application reaches Lean's default 200,000-heartbeat limit. The timeout remains unknown.
* [Sensitivity audit](results/sensitivity.json) includes all eight known-solvable roots. Both optimistic and conservative tables admit zero single-predicate solutions and five of 66 two-predicate solutions. [Lean bounds](results/Bounds.lean) prove that no single fixed dictionary predicate suffices even allowing the unknown action. A policy using two predicates succeeds using only verified positives. It inspects absolute bars on ≤ and derivative notation on equality. Since φ picks the predicate, **one additional Boolean output per decision suffices**. The distinction is between dictionary size and bits returned. These are selected, finite-domain bounds. The proofs assume fidelity of the external compiler log and action interpretation. [The independent binary proof](Obstruction.lean) derives its uniform continuation sets directly.

## Matched decision results

The endpoint is a standalone proof with a clean axiom report. All rows use the original 20 loaded development roots in eight modules. Times are summed seconds from common-cost replay including scoring and charged verification. Each entry gives seed 17 followed by 29. The primary one-shot ceiling is 30 seconds per theorem. One call means one full `lake env lean` process. [Seed 17](results/summary-17.json) · [Seed 29](results/summary-29.json).

| Policy | Solves | Verifier calls | Sum of seconds |
|---|---:|---:|---:|
| Flat-4L refit | 3 / 3 | 20 / 20 | 141.5 / 142.4 |
| Additive K6 | 4 / 3 | 20 / 20 | 137.5 / 138.8 |
| Dense stabilized K6 | 3 / 3 | 20 / 20 | 140.4 / 141.5 |
| Typed soft K6 | 3 / 3 | 20 / 20 | 140.4 / 142.4 |
| Shuffled edges K6 | 3 / 3 | 20 / 20 | 140.4 / 142.4 |
| Persistent binding K6 | 3 / 3 | 20 / 20 | 137.7 / 141.5 |
| Typed soft K10 | 3 / 3 | 20 / 20 | 140.5 / 141.5 |
| K1 with K10 elapsed allowance per root | 3 / 3 | 34 / 35 | 140.5 / 141.5 |
| K1 search, six calls allowed | 7 / 7 | 84 / 85 | 503.5 / 509.2 |
| K10 search, six calls allowed | 7 / 7 | 84 / 84 | 503.5 / 503.5 |
| Syntax control | 7 / 7 | 20 / 20 | 155.5 / 155.5 |
| Adaptive absolute-bar rule | 8 / 8 | 20 / 20 | 141.0 / 141.0 |

Dense versus Flat, soft versus dense, graph versus shuffle, binding versus reset or shuffled writes, and K10 versus K1 each had zero paired wins and losses in both seeds. Dense versus additive lost one case at seed 17 and tied at seed 29. Syntax versus dense had four wins and zero losses. The adaptive bit gained one without losses over syntax, entirely on the selected witness.

A wider search gained four over one-shot K10 at the same ceiling but used substantially more time. Reinvesting only the actual K10 time gave no extra solves. Calls started before cutoff count even when interrupted. With equal six-call windows K1 and K10 tied. The 22-root frontier for K1 at 30 seconds was 3, 4, 5 and 7 solves at caps of 1, 2, 3 and 6 calls for both seeds. At a 60-second accounting window with six calls, both reached the observed ceiling of 8. The extra two original load failures never solved under this grammar.

In the 21 fully classified rows, the three adjacent depth transitions per row produced zero corrected or lost top decisions for the soft model. Six transitions retained success. Of 57 failing transitions, 52 and 55 repeated the same wrong action. Top-premise retrieval occasionally improved [without a corresponding completion gain](METHODS.md). These observations do not identify hidden-state information loss.

## Scope of the evidence

The [archived hybrid](../arm3c_twingold_v4/npu_hybrid_receipts.json) achieved 5/20. The adaptive rule retained those five and added `linear_family_wronskian`, `familyLocalMean_abs` and `auxiliary_cross`. All three were available at ranks 5, 2 and 5 respectively under the fresh K6 soft policy in both seeds. The other twelve archived misses had no certified continuation in the six programs. Reference-only replay recovered all 15 hybrid misses and both previous load failures. This is an oracle ceiling, never a model result. The historical hybrid had different hardware and its discarded branches were not logged. Its exact first divergences, stage-by-stage independent causal effects and a matched XDNA2 comparison remain unresolved.

The [TwinGold](results/twingold.json) and [Resolutions](results/resolutions.json) audits used their original Lean and Mathlib pins. Across 132 independent program checks, 12 certified, 119 rejected and one was censored. Total standalone time was 928.87 seconds. Each success reported only propext, Classical.choice and Quot.sound. Negative logs can include Lean's error-recovery sorryAx and never count. The two residual-goal reclassifications retain both original and corrected statuses. During installation the cache unpacker initially used its own worker pool. It was pinned to two cores when detected. Research models used CPU FP32 and two threads throughout. No GPU job or sealed readout was used.

The full allowance of 64 FSI analyses was used. It comprises one archived contrast, 14 lexical comparisons, 44 completion contrasts across two seeds and two nested cohorts, and five adaptive bit contrasts. There were 61 inconclusive and three suggestive verdicts, zero confirmations. The module-level completion shams showed zero variation in this small pilot. A reliable 95/95 sham bound is unavailable, independence is unverified, and the sample was reused. [Strict preflight](results/pilot-17-soft6.preflight.json) blocks confirmation. No powered equivalence or extrapolation to unseen modules follows.
