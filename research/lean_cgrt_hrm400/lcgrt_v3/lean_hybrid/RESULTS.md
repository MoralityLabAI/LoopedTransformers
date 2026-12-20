# Typed Lean retrieval and proof search

**The looped worker improved reference retrieval on the new development statements. Both 27B search policies proved the same one statement out of 24.** The looped policy used 474 more controller tokens and 21 more Lean actions. These data give no evidence of a proof-solving or efficiency advantage.

A separate rule for applying retrieved theorems to local typeclass instances produced a second checked proof on an earlier example. Simple name matching supplied enough information for an even shorter proof. The rule is exploratory and the results do not establish a new mathematical theorem.

## What the controller achieved

All 24 new target statements came from Desingularization modules with distinct immediate parent files. Both policies received identical statement prefixes, local premise and tactic workers, action templates, a 1,500-byte evidence budget, and the same frozen Ternary Bonsai 2.5 27B PTQ1_0 model. Only the ranking of external Mathlib premises changed. Both policies could include full types. The control scored theorem names against the query. The looped worker also used typed overlap, prior examples and a learned reranker.

| Paired search | Looped ranking | Name ranking |
|---|---:|---:|
| Lean-certified proofs | 1/24 | 1/24 |
| Initial goals loaded | 21 | 21 |
| Controller calls | 20 | 20 |
| Prompt and completion tokens | 11,755 | 11,281 |
| Lean action attempts | 391 | 370 |
| Nonterminal state changes | 63 | 56 |
| MCP requests | 71 | 65 |
| Evidence bytes | 103,612 | 92,715 |
| Action budget reached | 16 | 14 |
| Search exhausted | 3 | 3 |
| Timed out | 1 | 3 |
| Initial load failed | 3 | 3 |

In both runs, `simp_all` closed `coaction_one_component` on the first attempt before the controller ran. The two source files are byte-identical. This case used a shortened prefix, as described below. None of the 20 calls per policy resulted in a completed proof.

The packets differed on all 21 paired loads. Parsed controller scripts differed on nine and executed tactic sequences on 18. The looped policy returned four measured references at the first live request and five across all requests. The control returned one and two respectively. Of the 24 measured references, 23 belonged to statements that loaded.

Search allowed depth six, 20 action attempts and one controller request of up to 112 generated tokens with seed 17 and temperature zero. Policy order alternated across tasks. The 90-second limit was checked between operations. Loading and waiting for a running worker can extend elapsed time. Machine load varied, so elapsed times are unsuitable for a speed claim.

EvalMath FSI-01 returned **inconclusive** with 24 tied pairs. This was unsealed development work without preregistration or attestations of independent roots and exchangeable labels. The comparison has a five-percentage-point effect floor. It cannot establish equivalence or superiority. See `paired-typed/plan.json`, `totals.json`, `diagnostics.json`, `paired.jsonl` and `fsi.json` in that directory.

## What changed in retrieval

The offline test used statement headers, up to ten names, and no earlier local declarations in the packet. The live controller instead saw the current Lean goal, local variables and up to two local declarations in the same ten slots. These are separate measurements.

| Ranking | New panel, hits out of 24 references | New statements with hits | Previous panel, hits out of 34 references | Previous statements with hits |
|---|---:|---:|---:|---:|
| Name similarity | 1 | 1 | 1 | 1 |
| Printed type similarity | 2 | 1 | 2 | 2 |
| Weighted combination with training examples | 4 | 2 | 6 | 4 |
| Linear reranker | 4 | 3 | 9 | 5 |
| Looped reranker | 7 | 4 | 8 | 5 |

The reference counts cover distinct indexed qualified names per source proof. Only nine new and 13 previous statements had any such references. Unqualified names, alternative proofs and implicit uses are missed. The 240 rankings were saved before the scoring routine read the labels. The earlier panel had already been explored. On the new panel, eight of the 24 references reached the combined shortlist, so most of the remaining misses occurred before reranking. The linear model led by one reference on the earlier panel.

The lattice operates over the allowed display formats for each selected name. The host computes the exact difference in serialized bytes and rules out any upgrade that cannot fit. Dynamic programming then selects feasible types to maximize a fixed rank-weighted utility. With identical loop-ranked names, this approach included **111 full printed types** across the new panel, versus 96 in rank order. Both included the full types for three measured references. On the earlier panel the counts were 109 versus 98, with six measured references fully printed in both. More printed types did not improve that proxy. See `typed-coverage/coverage.json` and `allocation.json`.

## A separately verified proof

The new instance rule looks for a retrieved implication whose premise matches a local typeclass assumption. It tries to simplify extra operators using relevant equalities in the ranked list. I developed the rule after examining the earlier Hausdorff example and the retrieval results. It inspects up to 32 ranked names through a separate interface. The paired search above did not use this rule.

Across the 48 source headers, the rule proposed exactly one script. Lean accepted it for `iInf_span_pow_eq_bot`, which states that the intersection of all powers of a principal ideal is zero under the given Hausdorff condition. The standalone custom solver also produced the same source through MCP with zero controller calls.

```lean
simpa only [Ideal.mul_top, Ideal.smul_eq_mul] using
  IsHausdorff.iInf_pow_smul (inferInstance : IsHausdorff (Ideal.span {T}) O)
```

The looped ranking supplied the three names at ranks 8, 30 and 2 in script order. The linear ranking supplied them at 8, 32 and 6. I compiled all five distinct variants. With `simpa only`, removing either rewrite or both caused a type mismatch. With Lean's default simplifier the name, type and combined policies each produced this shorter successful script.

```lean
simpa using IsHausdorff.iInf_pow_smul (inferInstance : IsHausdorff (Ideal.span {T}) O)
```

Thus the default simplifier already supplied what was needed for this example. The successful scripts are two proofs of the same statement and cannot be counted as separate successes. The new expert abstained on the other 47 statements. See `instances/`, `typed-example/` and `variants/`.

The accepted targets reported only `propext`, `Classical.choice` and `Quot.sound` under Lean 4.33.1. All accepted targets are existing results.

## Data and model boundaries

- A local export of 4,256 eligible modules supplied the source pool. The selection required a single parent importing Mathlib alone and one to eight reference tactic blocks. To keep more training data, it preferred modules with smaller sets of downstream importers, using hashes for within-module selection and tie-breaking. Each target used a different immediate parent. The sample is intentionally selected and may have related mathematics.
- The training split excluded the current and previous query modules and their transitive importers. Parent files may be training sources. Removing target short names left 3,349 rows from 410 modules. Of these, 1,481 rows supplied 4,109 qualified references. The shortlist reached 2,501 references on 1,232 rows with usable positives. When generating training features, an example's entire module was excluded from frequency and similarity votes.
- Mathlib supplied 98,837 printed theorem types with no printing failures. Filtering retained 88,178 declarations in selected development families. Only printed statements entered the index. The model uses sparse lexical and type similarity, neighbor votes and training frequency. Its 5,121 parameters implement two rounds of two latent updates and one answer update with a shared gated block. The linear control has 27 parameters. Both used the same 26 features, candidate lists, 14 epochs and seed 53. This is a TRM-style model with a budget-constrained output stage. It is not a comparison against a full reference TRM or LDT implementation.
- The source reconstruction inlined the immediate dependency in a separate Lean section. Fifteen initial prefixes loaded. Of nine failures, eight allowed removal of earlier lemma blocks without later explicit uses, and six more loaded. This can change the simplifier environment. The selected target header stayed unchanged, and Lean rechecked the retained declarations. All three remaining failures count against both policies. The comparison measures the reconstructed environments, without claiming exact replay of the original upstream project.

The next useful test is whether more relevant **combinations** of premises lead to additional certified proofs on separate modules. The current results support keeping the cheap name and linear controls, checking candidate coverage before reranking, and measuring proof completion separately from token savings.
