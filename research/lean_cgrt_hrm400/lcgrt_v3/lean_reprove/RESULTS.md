# Reproving Mathlib statements with a compact controller

**A 2,353-parameter looped attention worker proved 20 of 192 existing Mathlib statements.** It recovered every statement solved by any of the six policies. A 6,562-parameter ensemble with a controller proved 18. The structural matcher proved 15. For a small deployment on similar problems I would start with the single worker. That recommendation is based on this development sample.

Lean rebuilt 35 successful derivations for those 20 statements. The proof environment contained none of the selected target modules. Five additional handwritten exercises also produced complete proofs through the live MCP service. Those exercises are separate from the comparison.

## What the programs did

One Lean process exported theorem types from a larger set of modules. It kept closed statements whose constants already existed in a smaller base library. It reconstructed the exported data and checked definitional equality against each original statement, retaining universe parameters and binder annotations. Binder names were anonymized. The resulting pool contained 1,833 targets from 85 modules.

The search process imported only the base library. It explicitly rejected any request if the original declaration or its source module was present. Explicit retrieval used public Mathlib lemmas in the intersection of the base and the source module's transitive imports. The shared base also supplied typeclass and congruence machinery. A structural index compared the heads and arguments of expressions. The workers could apply a theorem or simplify with one named lemma in either direction. The host handled introductions, assumptions and reflexivity. It rejected branches with unresolved expression variables or nonpropositional subgoals after an action.

The MCP request carries the current goal structure, local proposition trees, an import scope, the policy name and previously tried actions on that state. Target declaration names and proof bodies are omitted. Each response nominates at most four actions. The host checks all four in Lean before continuing from the most compact new goal state. Backtracking is possible within three rounds. Replaying a path reconstructs it from the original type. The kernel checks a fresh theorem declaration, and the permitted axioms are propext, Classical.choice and Quot.sound.

## Training and control

The base exporter read 25,996 public theorem records. The ranking index retained 25,858 unique names after excluding generated congruence helpers. Supervision came from earlier Lean proof terms. A mention is a useful training signal even though the referenced lemma may be inapplicable at the root. The individual workers learned from 1,536 queries. The controller trained on another 512 queries with the individual models frozen. These 2,048 retained queries came from 275 earlier modules, after scanning 4,093 eligible query records. The training filter required at least one mentioned candidate and two options. No such filter was used for the evaluation.

The single-state worker repeats one self-attention and gated feedforward block six times. The two-state worker shares the same parameter count and alternates two latent updates with an answer update, twice. This is a TRM-style hybrid. The 1,825-parameter controller combines messages from these workers and a 31-parameter linear scorer, using two gated recurrent updates. The mesh combines their shortlists with structural priorities. It unions nominations and intersects them with in-scope, untried options, following the project's lattice interpretation of LDT. The controller is also evaluated as a ranking policy in its own right. No 27B model ran in this study.

## Frozen comparison

The three early technical probes were confined to two modules. The trial excluded both. The plan selected six statements per source module for 32 modules by a deterministic hash rule. The outcome is a complete Lean proof. All 192 statements are counted. A failed tactic and an unsolved branch are both misses unless another branch succeeds within the budget.

| Policy | By 4 actions | By 8 | By 12 | Multiple steps | Total actions | Reply bytes |
|---|---:|---:|---:|---:|---:|---:|
| Structural matcher | 6 | 11 | 15 | 8 | 2,096 | 77,642 |
| Linear | 8 | 13 | 15 | 6 | 2,080 | 77,595 |
| Single state | 10 | 17 | 20 | 9 | 2,056 | 76,676 |
| Two states | 9 | 16 | 17 | 7 | 2,064 | 77,329 |
| Learned controller | 11 | 17 | 19 | 8 | 2,052 | 77,467 |
| Mesh | 9 | 15 | 18 | 9 | 2,068 | 76,846 |

A general assumption or reflexivity check closed one generated congruence lemma before retrieval in every policy. The single-state model had 19 successes requiring at least one action. The raw records contain 4,417 distinct checked states and branches shared across the policies. Of these, 1,042 were open, 3,340 failed and 35 closed. Action counts charge each policy for its requested batch, including every proposal in the last batch. They exclude replaying ancestors, model computation and compiler setup. Reply bytes count the serialized nonempty result objects only. They exclude prompts, requests and MCP framing. There was no controlled measurement of wall time or token savings.

**Primary comparison.** Mesh and structure solved the same 14 declarations. Mesh alone solved four, all from Mathlib.Algebra.Group.Support. Structure alone solved RelIso.range_eq. Both missed 173. The gain of three fell short of the planned ten. Without the support module the mesh trailed by one. The additional single-state win beyond the structural and support results was Filter.atBot.isCountablyGenerated. Of the 32 modules, only 11 contained any successful proofs.

The FSI-01 verdict was **inconclusive**. The trial used one unsealed library, overlapping dependencies and one fit per architecture. The units are correlated, and exchangeability is unestablished. The single-state result is exploratory. The evidence does not establish superiority to a reference TRM or LDT, a general mathematical discovery, or effectiveness on arbitrary research proofs. The 172 statements missed by every policy remain unresolved by this system.

## One recovered proof

Negating a function pointwise preserves its support. The worker first unfolded the pointwise operation through a simplification, then used the general rule for support of a composition and discharged the remaining condition on zero. The readable form was checked in isolation.

```lean
universe u v
theorem support_neg {X : Type u} {M : Type v} [SubtractionMonoid M] (f : X → M) :
    Function.support (-f) = Function.support f := by
  simp only [Pi.neg_def]
  apply Function.support_comp_eq
  apply neg_eq_zero
```

The standalone highlights file also reconstructs two neighborhood arguments and three other support arguments. It uses the current alias Set.self_notMem_Iio for a deprecated name in one recorded path. The full certificates preserve the original selections.

## Deployment and verification

A CPU export implements the same tied blocks and controller in NumPy. It runs without PyTorch. The single-worker arrays contain 2,353 float32 numbers in an 11,962-byte file. The signature and scope files together use about 16.6 MB before compression. Lean and its imported library are separate dependencies.

The first portable comparison exposed two near-ties where identical feature rows received slightly different scores from CPU arithmetic. The export now reuses the first score for identical rows. This was a post-readout implementation adjustment. The recorded PyTorch comparison is unchanged. Replaying the 192 cases then matched every policy's recorded nonempty shortlists and outcomes, including all 2,056 single-state and 2,068 mesh actions. This checks the recorded paths, without promising bitwise agreement for new inputs. The primary mesh was also queried through stdio MCP, and its responses matched direct inference. The portable end-to-end run regenerated all five example proofs.

A fresh build reproduced the type, import and training exports. All 265 Python tests in the combined worker suites passed. In a separate custom check the single worker proved that a function maps a union to the union of the images. Lean accepted the generated proof.

The full bundle includes the source, reference weights, portable arrays, signatures, type exports, proof-dependency labels, frozen plan, case logs, FSI-01 result, and independent Lean replay scripts. See README.md to verify or use the service.
