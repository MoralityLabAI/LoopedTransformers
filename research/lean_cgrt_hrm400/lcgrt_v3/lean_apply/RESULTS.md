# Which Lean arguments should the worker supply?

**Keep the simple argument matcher and test access to imported lemmas next.** The matcher reproduced 61 of 66 argument lists, compared with 59 for each neural ensemble. No learned argument list added a complete proof on the frozen panel. When I looked at five failures and gave the worker access to imported lemmas, four proofs used those lemmas successfully. A separate hand-written rule closed the fifth. All five examples influenced the design.

## Why premise coverage matters

Two goals express the rank of a union as a sum in different matroids. In both cases an earlier declaration in the same file relates the two closure operators. That fact is only useful once the controller has a theorem turning the closure identity into a rank equality. The rank theorem was in an imported file, outside the original local candidate pool.

The new MCP tool places one rule from the import context next to local support in a three-name packet. Here is the actual script for the first rank goal, with line breaks for readability.

```lean
apply eRk_union_eq_eRk_add_of_closure_eq <;>
  first
  | rfl
  | assumption
  | solve_by_elim [closure_closureField, coe_closureField]
  | (intros; solve_by_elim [closure_closureField, coe_closureField])
```

Both rank statements passed on the first attempt using the same outer rule. The second packet contained `closure_matroid_intermediateField` and `sup_adjoin_subset_closure`. Lean checks the complete proof. A successful tactic with two hints does not establish that it used both.

## Frozen local trial

I used the existing development partition, with 410 modules eligible for training and 158 disjoint modules eligible for evaluation. The extraction included term-style proofs as well as tactic blocks. The argument worker received 285 application examples from 246 statements in 105 training modules. It has 2,241 parameters per fit. I trained a single-pass control, a two-state recurrent pointer and a recurrent pointer with binder dependency messages. All used 16 epochs, the same minibatch ordering per seed and seeds 17, 29 and 43. A prediction averages the three workers’ probabilities within an architecture.

The pointer aligns up to eight explicit lemma parameters with up to twelve named arguments in the target. Features include name and type overlap, order, relative position and competition for the same argument. The graph update also transmits assignments through syntactic dependencies in the binder types. The repeated models run three shared updates. These are small task-specific workers. No conclusion about a reference TRM, LDT, a 27B controller or general reasoning follows from this trial.

### Argument matches

Before scoring, I saved decisions for 6,225 statement and premise pairs from 924 evaluation statements in 122 modules. The extractor found 78 comparable argument lists in source proofs. It recognizes identifiers supplied directly to earlier in-file lemmas and takes the first eligible occurrence per lemma and target. It skips many genuine applications, including named arguments, nested proof terms and cases involving implicit or section parameters. It measures syntactic agreement. A name could be shadowed and another argument could also work.

| Predictor | All 78 lists | At least two target choices, 66 lists | Same subset with a retrieved signature, 49 lists |
|---|---:|---:|---:|
| Take arguments in declaration order | 48 | 36 | 25 |
| Greedy name and type match | 73 | 61 | 45 |
| Single pass | 71 | 59 | 44 |
| Two-state recurrence | 71 | 59 | 44 |
| Recurrence with dependency messages | 71 | 59 | 44 |

The middle column covers 60 statements from 37 modules and excludes exact repeats of normalized training headers. It gives each method the referenced lemma. In the last column the prior TRM-style shortlist and graph reranker actually supplied that signature, with identifiers already present in the goal excluded. Thus the graph pointer and retrieval together recovered 44 of the 66 lists. Even the greedy method reached only 45 of 66 through that path.

On the middle column, scores across individual seeds were 59, 59, 60 for single pass, 59, 60, 59 for two-state and 59, 59, 59 for graph. Greedy was right on two calls the graph ensemble missed. The reverse never occurred. The repository FSI-01 bridge judged the comparison inconclusive. Greedy versus declaration order was suggestive with 25 gains and zero losses. All eight paired comparisons use source modules as clusters. Selection, shared imports and prior inspection of some development modules preclude a confirmatory interpretation.

### Complete proofs

Among 217 direct-term queries, 74 from 26 modules passed the prefix length, overlap and candidate screens. I took the highest scoring statement per module, then the top 12 by signature overlap and explicit type agreement. Prefixes were capped at 90,000 characters. These are existing Lean statements chosen to favor relevant context. They are separate from the previous 27-statement panel, although six modules also appeared in that trial.

The policies share compiled results for identical source bytes and stop at the first accepted script, within three attempts. I froze all scripts before comparing argument labels or compiling. An earlier declaration failed to elaborate for `coe_weightTorus_inv`, leaving six unexecuted scripts. Of 101 planned distinct scripts, 95 ran. All 12 statements remain in the denominator.

| Policy | First attempt | Within three | Attempts actually needed in replay |
|---|---:|---:|---:|
| Reflexivity, assumption, simplification | 1 | 1 | 31 |
| Apply the retrieved lemma and try assumptions | 0 | 1 | 33 |
| Elimination search with local hints | 1 | 1 | 31 |
| Strict binder matching with fallbacks | 0 | 1 | 33 |
| Greedy or any neural argument portfolio, each | 0 | 0 | 33 |
| First argument proposal, elimination, basic fallback, each | 0 | 1 | 32 |

Only `shear_apply` passed. Both `rfl` and elimination search closed it. The greedy and neural portfolios spent the available attempts before trying reflexivity on this case. Checking the development contexts consumed 255.5 seconds in the shared batch. The basic policy's attempts consumed another 5.28 seconds in replay. These sums exclude import startup, MCP overhead and fresh-process checks. They do not establish an end-to-end speedup.

## What changed after inspection

I reviewed the twelve unsealed reference proofs after the freeze. Only one contained a local call that passed the argument extractor. I then chose four cases with an applicable imported lemma and one lower-bound case. I tuned the lexical ranking and proof forms on these examples. The import ranker compares goal and conclusion operators, discounts file order and favors subset transport on membership goals. The existing trained hybrid supplies local support. Both the greedy and graph policies can suggest arguments. The host verifies responses received through a separate stdio MCP process.

| Selected statement | Evidence bytes | First success | Why the script worked |
|---|---:|---:|---|
| `hasBoundedCoeffs_sub_truncBox` | 599 | 1 | Apply the subtraction rule and solve remaining obligations with local hints |
| `mem_cubeBoundary_of_subset` | 495 | 2 | Apply `cubeBoundary_mono` to `h hw`, proposed by both matchers |
| `eRk_union_eq_add_eRk_closureField` | 587 | 1 | Use the imported rank rule with a local closure identity |
| `eRk_union_intermediateField` | 723 | 1 | Reuse that rule with a different closure identity |
| `bddBelow_hasBoundedTensorDecomposition_set` | 712 | 1 | Supply zero as a witness and project the lower bound from a conjunction |

The last proof needs no retrieval. The evidence limit measures only the compact JSON array of names and signatures. The compiler still receives the full reconstructed prefix. These examples cannot be added to the frozen score or used to estimate generalization.

## How much support does each script need?

I recompiled the three successful `apply` scripts with both local hints, only the first, only the second and neither. All three passed with both or just the first. All three failed with the second alone or with neither. The contexts, outer rule and closing tactics stayed fixed. This isolates which hints help these specific scripts. A different proof could avoid those hints entirely.

I then requested two names through the live MCP tool. The returned first scripts and contexts matched the successful first-hint trials byte for byte.

| Imported rule and local support | Three names | Two names |
|---|---:|---:|
| Subtraction and truncation | 599 B | 373 B |
| Rank and closure field | 587 B | 441 B |
| Rank and intermediate field | 723 B | 480 B |
| Total | 1,909 B | 1,294 B |

**The two-name setting cut evidence bytes by 32.2% across these three selected examples.** Its advantage in general use remains open. It is opt-in. The default still permits three names. The 12 ablation attempts have batch receipts. The compact comparison reuses the matching checked attempt, with no new timing or independent proof count.

## Verification and decision

Each original accepted script has a separate complete source and a standalone Lean 4.33.1 axiom report bound to its SHA-256 digest. Across the two frozen witnesses and five diagnostics the observed axiom set was `propext`, `Classical.choice` and `Quot.sound`. These are reconstructions of existing results. No new mathematics is claimed.

Keep a cheap reflexivity fallback. For the next independent comparison, hold the attempt and byte budgets fixed and vary access to imported rules, then remove individual hints and recompile. The useful endpoint is additional complete proofs per unit of end-to-end time on modules that did not shape the rules. There is no observed gain from adding neural argument matching to the default path.
