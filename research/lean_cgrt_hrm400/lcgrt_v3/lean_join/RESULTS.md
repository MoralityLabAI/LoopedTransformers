# Joint witness search with small Lean workers

**Keep the small workers in charge of the first attempt.** On 60 constructed development statements a 3,041-parameter mesh and a 27-parameter linear ranker each solved 51. A 27B controller reordered a combined list and also finished at 51. It reduced first-attempt success from 48 to 31 and used 15,765 model tokens. Fixing the spelling of local Lean arguments improved the mesh to 54 on this panel and from 104 to 108 on 122 additional modules.

The [twelve examples](NamedWitnesses.lean) illustrate a separate follow-up. They include existence of a least submodule, ideal and subgroup containing a set. All twelve compile in Lean. We inspected these examples while improving the solver. They illustrate capabilities and have no independent accuracy interpretation.

## What changed

The earlier fixed-point solver used one hand-specified witness form and four named obligations. The new solver can fill an existential hole shared between two declarations. For example, given a set s of vectors, find a submodule p containing s and contained in every submodule that contains s. The operator expert proposes

```lean
exact ⟨_, Submodule.subset_span, fun _ hx => Submodule.span_le.mpr hx⟩
```

The underscore lets Lean infer the witness. The first fact determines a candidate span. The second proves the required minimality using one direction of an equivalence. Both have to elaborate for the same submodule.

The small model receives up to 16 candidate declarations per obligation. A sparse index finds candidates by type text and positions in a shallow Lean expression tree. The product has up to 256 slots. Each slot has 26 features measuring local relevance and compatibility between the two applications. For example, they record whether a common operation occurs at the witness position and whether the two declarations have similar binders.

The mesh performs two rounds of two shared latent updates and an answer update. Softmax-weighted messages aggregate alternatives sharing a row or column. An exact search-history update retires only an attempted script on its current goal. A failed combination never rules out either declaration elsewhere. Only Lean can accept a proof. This is a two-state recurrent controller with a lattice of available actions. It is an experimental hybrid. No reference TRM or LDT was benchmarked directly.

## Development panel

The generator paired allowed Mathlib declaration types from the same module with identical printed binders and a shared parenthesized expression. It replaced that expression by an unknown in both conclusions. From 8,231 possibilities in 794 modules it tried up to three per module, stopping at the first accepted goal. Lean accepted 302 distinct modules after 1,510 formation probes. Many expressions lose the type information needed to elaborate after replacement.

Formation checks that two propositions share a metavariable. It does not prove solvability or guarantee that the original expression still has the inferred type. For example, one polynomial witness defaulted to a polynomial over the natural numbers although its source identities used an arbitrary ring. All such cases stayed in the denominator. One readout query yielded no candidate pair.

The first 120 formed modules supplied training examples. Both parent names were available on the shortlists for 114. The target assigned mass to orders of the parent pair present in that grid. The mesh, a pooled two-state loop and a linear control trained for 24 epochs with seed 73. The workers retrieved from 88,178 permitted theorem types. The client sent the two proposition goals without the hidden expression, parent names or source module. The library includes the source facts. Matching their printed binder names is a shortcut that will not always transfer to human-written mathematics.

The next 60 modules formed the readout. Policy definitions and comparisons were frozen before collecting its rank packets. The final 122 formed modules were reserved for the later binder check. The saved plan has digest `9c7f0fbfd76dfc57d6131081729b6cdcdf96813ded43d50b3c55d8df20351402` under the experiment's sorted JSON encoding.

## Checked completions

Each method could submit four scripts per statement. Columns 1, 2 and 4 give cumulative successes within those attempt budgets. An identical program was compiled once and its measured time charged to every policy consuming it. Search stopped on the first valid proof for each policy. The time column sums compiler work in seconds and excludes startup, retrieval and model inference.

| Policy | 1 | 2 | 4 | Scripts | Compiler s |
|---|---:|---:|---:|---:|---:|
| Mesh with shared witness | 48 | 50 | 51 | 87 | 33.39 |
| Global two-state loop, 2,241 parameters | 45 | 48 | 48 | 95 | 21.38 |
| Linear | 48 | 51 | 51 | 86 | 30.85 |
| Structural score with joint features | 46 | 49 | 49 | 92 | 20.33 |
| Independent field scores | 38 | 39 | 48 | 115 | 14.78 |
| Mesh with permuted communication | 49 | 51 | 51 | 85 | 26.95 |
| Generic Lean search on the mesh pairs | 47 | 49 | 51 | 90 | 14.51 |
| Mesh with anonymous argument slots | 46 | 48 | 49 | 93 | 35.82 |
| Interleaved worker shortlist | 48 | 49 | 51 | 85 | 18.95 |
| Same shortlist with one 27B vote | 31 | 49 | 51 | 102 | 58.45 |

The primary comparison was shared-witness construction against `solve_by_elim` with the same proposed pairs and the two constructors. Each method won three statements the other missed. The grouped descriptive interval for the difference was −11.7 to +11.7 percentage points. The mesh gained three against the global loop, with an interval of 0 to +15 points. Permuting row and column communication at inference changed no final completion labels. A message-passing advantage is unestablished.

Across the 930 charged attempts, 368 scripts were distinct. The union closed 54 statements. [All 147 distinct successful scripts](JoinProofs.lean) recompiled together. A case can have multiple proofs. The shared compilation session took 168.78 seconds including 41.72 seconds of startup. One failed type-equality check exhausted Lean's default heartbeat limit after 35.97 seconds. Costs vary substantially. This comparison matches the attempt cap, with no equal wall-time guarantee.

### What the controller cost

The MCP server returned six experts' ranked pairs together for each statement. Each expert was capped at 1,100 bytes of serialized recommendations. All 60 response objects totaled 126,027 bytes before protocol framing. Calls took 3.20 seconds excluding server setup. The interleaved shortlist drew from the mesh, joint score, global loop and independent score in two passes. The local Ternary Bonsai 2.5 27B PTQ1_0 controller saw the statement and up to eight pairs. Its only permitted intervention was to promote one pair before keeping up to four. Invalid selections left the order intact.

Two votes promoted a choice from outside the first four. One vote did not refer to an available option. The 60 model calls took 97.40 seconds excluding startup. The original interleaving used 17 fewer proof attempts and the same final solved set. These observations favor keeping the 27B vote optional on this task. They do not test a controller that writes lemmas, chooses a representation or intervenes only after failure.

## Follow-ups after inspecting failures

**Binder handling.** The first renderer used Python identifier rules and lost Lean arguments such as `g'` and `hI'`. The correction accepts primes and numeric subscripts in explicit binders. It reuses the same choices, preserving the original renderer and evidence. On the initial 60, first-attempt success rose from 48 to 51 and final success from 51 to 54. On the additional 122 modules, first-attempt success rose from 90 to 94 and final success from 104 to 108. There were four gains and no losses on those 122. The descriptive paired interval was 0 to +7.4 points. All 163 distinct successes from these paired checks compiled independently of search.

**Hand-written statements.** The first solver, with live feedback after a partial proof, closed just 2 of 12. After examining the failed retrievals we added a structural expert that looks for a matching operation at the unknown position on both sides. It also indexes each direction of equivalences. This retrieved ten solutions, gaining nine and missing the homeomorphism case the first system solved. The combined dispatcher used this expert for ten proofs, a compiler-guided second retrieval for the inverse function and a manually designed infimum template for the least subgroup. The template intersects all candidate subobjects and uses `sInf_le` for minimality. Its applicability depends on how membership in the infimum reduces in Lean.

The resulting 12 proofs used 44 compiler submissions including probes, 14 MCP calls and 83.94 seconds including startup. The separately tested, smaller policies had different action budgets. The final 12/12 is an engineering demonstration after adaptation. The named collection uses descriptive theorem names and a simplified direct inverse proof. The archive preserves the generated originals. Raw compiler logs contain deprecated-name and unused-variable or tactic warnings. The independently compiled accepted declarations use only a subset of `propext`, `Classical.choice` and `Quot.sound`.

## Evidence limits and next decision

FSI-01 grouped the primary panel by 60 source modules, one case each. The scientific floor was ten percentage points, resolution 1/60 and familywise alpha 0.05 across nine planned and scored comparisons. All nine were inconclusive. Three additional exploratory reports cover the two binding comparisons and operator retrieval on 12 cases grouped into seven topics. Both binding comparisons were inconclusive. The reused operator comparison was suggestive. Its descriptive grouped interval spans −17.9 to +100 points.

The selection was unsealed and development-only. A binding intervention and a fixed message permutation provide controls. There was no independent matched-sham calibration, no verified independence or exchangeability between mathematical families and no calibrated power estimate. The models have a single fit seed. No causal claim, general proof-efficiency claim, superiority over a reference architecture or open-problem solution follows. The useful next measurement is a fresh set of independently written multi-step goals with different binder spellings, a matched total time cap and a controller invoked only on unresolved branches. See the [replay guide](README.md) for code, model and evidence locations.
