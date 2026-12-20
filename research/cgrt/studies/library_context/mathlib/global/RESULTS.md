# What changed when the module hint was removed?

21 December 2026 · Mathlib 4.35.0 · CPU development benchmark · [Reproduce](README.md) · [Per-site outcomes](ranks.tsv)

**The LDT found four more first-try proofs than signature ordering.** It saved 88 kernel checks, but one caller accounted for 82 of them. The scaffolded CGRT tied the planned symbolic baseline. A simple symbolic tie rule discovered after the run matched the LDT on every tested search prefix. Test that rule on new proof sites before paying the cost of fitting or deploying a ranker.

## Retrieval across the whole catalog

The previous experiment supplied the defining module. Removing that hint increased the search space on the same 147 evaluation sites from 2,327 to 1,967,277 candidate applications. A query now ranges over 497–2,433 modules and 2,357–18,657 distinct candidate names after matching the number of universe levels and arguments and excluding self retrieval.

All 8,624 direct Mathlib submodules were scanned. The scanner counted 283,938 theorem records passing the visibility filter. Of 185,963 records with one to eight binders, 394 repeated an existing name and signature. The index retained 185,569 distinct cards. All 4,502 candidate signatures shared with the earlier scoped experiment matched Lean's directly instantiated signatures.

Both policies trained on all 1,429,370 candidate applications in 117 List, Set and Order proof sites. The evaluation callers are from Finset, Multiset and Fintype. No destination module or family filter participates in retrieval. The original application arguments, universe count and expected type are provided. Every query has at least one known solution. This benchmark measures replacement of one theorem head in a real proof context. It cannot establish unrestricted theorem proving, performance on absent answers or that an entire edited source file will recompile.

## Verification

| Order before exact checking | First valid | Within three | Verified | Total checks | Worst rank | MRR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Symbolic mismatch count | 125/147 | 145 | 147 | 258 | 83 | 0.9150 |
| Trained LDT | 129/147 | 146 | 147 | 170 | 6 | 0.9354 |
| Trained scaffolded CGRT | 125/147 | 145 | 147 | 258 | 83 | 0.9150 |

All 441 final choices passed the Lean kernel. No circular candidate passed the type check and required rejection. The largest accepted signature packet was 1,050 bytes. All three methods found the same valid alternative for `Finset.image₂_right_identity`. Lean accepted `Finset.image_id` before the original `Finset.image_id'`. Requiring the exact historical name would reduce each first-choice count by one.

| Evaluation family | Sites | Symbolic and CGRT first | LDT first | Symbolic and CGRT checks | LDT checks |
| --- | ---: | ---: | ---: | ---: | ---: |
| Finset | 69 | 56 | 59 | 166 | 80 |
| Multiset | 61 | 53 | 54 | 74 | 72 |
| Fintype | 17 | 16 | 16 | 18 | 18 |

## Why the headline improvement needs care

The LDT reduced checks by 34.1% overall. For `Finset.max_singleton` it ranked `Finset.instLawfulSingleton` first, while the other methods tried 82 alternatives first. Removing that site gives 169 versus 175 checks, a 3.4% reduction. This falls below the 10% threshold in the [design](PLAN.md). On all queries the first-try advantage was 2.72 percentage points, below the five-point threshold.

**Exploratory symbolic control.** For equal mismatch counts, prefer agreement with the result type, then break remaining ties alphabetically. This rule preserved every position through the historical witness in all 147 LDT orders. Those identical prefixes necessarily inherit the same verified winners and check counts. This control used the observed scores to motivate the rule and had no independent confirmation run. It does not imply that all positions in the complete rankings are identical.

**Order and tie checks.** Reversing the catalog enumeration left all final orders unchanged under fixed tie resolution. Randomly drawing within the top tied group changed the first proposed name on 25 symbolic, 22 LDT and 27 CGRT sites. These are changes in identity. They were not separately verified as correct or incorrect.

**Costs.** The median time to sort an already materialized signature vector was 14.49 ms for symbolic ordering, 15.57 ms for the LDT and 16.35 ms for the CGRT. The learned score tables took 0.16 and 2.26 seconds to compile once. Total measured kernel application times were 106, 72 and 136 ms respectively. These timings exclude library loading, source extraction, indexing and training. Shared machine load and cache state affect them. Fewer kernel checks alone do not establish end-to-end acceleration.

**Evidence limits.** Both paired FSI-01 verdicts were inconclusive. The LDT had four first-choice wins and zero losses, with a 1.33-point mean effect when equally weighting the 30 caller modules. Strict power preflight withheld confirmation. The sites were reused, imports overlap and only one training seed was studied. A repeat fit reproduced both checkpoints, loss curves and score tables exactly. This checks determinism without adding independent evidence.

The catalog content digest is `e06b19d5c39900a6f10a4ef2575b8b973bd211be8b3a5fe617e4998a3ee25a79`. The per-site TSV digest with LF endings is `85edd2e44ca7db196f83da8a182430aac058ac00342584b696da0fe3c39de0a9`.
