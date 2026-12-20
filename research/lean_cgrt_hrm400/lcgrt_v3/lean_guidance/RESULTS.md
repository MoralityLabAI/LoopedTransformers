# Lean guidance on 24 new development modules

**Neither policy produced a certified proof in the matched 27B run.** Both solved 0 of 24 statements. A separate rule-based experiment adapted earlier proofs in the same files and produced three distinct Lean-checked proofs across two exploratory runs. They reproduce existing theorems. The learned workers receive no credit for those proofs.

## What helped

Two transformations worked. On `trdeg_eq_of_isIntegral`, the expert aligned the arguments of a nearby equality from `trdeg_fractionRing`. It replaced `(FractionRing A)` with `A` and `A` with `B` simultaneously, preserving labels for named arguments. Lean accepted this proof.

```lean
have h1 : Algebra.trdeg B A = 0 := trdeg_eq_zero
have := trdeg_add_eq k B (A := A)
rw [h1, add_zero] at this
exact this.symm
```

For two quotient maps the expert adapted an earlier theorem ending in `_root` to the corresponding `_of` statement, including the change from `AdjoinRoot.lift_root` to `AdjoinRoot.lift_of`. The rewrite left an equality. A single `rfl` closed it in each case.

| Exploratory run | Statements | Statements with a proposal | Compiler calls | Accepted |
|---|---:|---:|---:|---:|
| Initial transfer on the 24, `transfer24` | 24 | 2 | 2 | 1 |
| Same 24 with a reflexivity retry, `repaired24` | 24 | 2 | 3 | 2 |
| Later statements, `later-verified` | 61 | 1 | 2 | 1 |

The second row includes the first proof. The 24-statement experiment used MCP to return source locations, substitutions and bounded scripts. The host recomputed the proposals from earlier declarations and checked the resulting source with Lean. The subsequent scan called the same transformation code directly. Neither path needed a language model. The expert abstained on 22 of the 24 original statements and 60 of the 61 later ones.

I developed the rules after examining two promising statements and their preceding context, and added the retry after inspecting the failed rewrite. The later scan covered 20 of the same modules, with earlier results available in the source prefix. An initial parser failure on a non-equality was fixed before compiling any later proposal. The transformation rules stayed fixed during that scan. These are related development examples with very low proposal coverage. They cannot establish a general success rate or the advantage of a learned model.

All three delivered sources passed independent `lake env lean` checks under Lean 4.33.1 with Mathlib revision `0df444a360eaa60ab8c11dca51a86af692955474`. Each target reported exactly `propext`, `Classical.choice` and `Quot.sound`. The bundle contains the exact sources under `repaired24/1579a5c2563a8e3f.lean`, `repaired24/bd89ea2fad33d948.lean` and `later-verified/c1c17fc3c6f767b7.lean`.

## What the matched trial tested

The development pool came from local Resolutions files importing Mathlib alone. After excluding the 12 pilot modules and applying the source and parser filters, 108 modules remained. Of those, 77 contained a theorem with two to six top-level tactic blocks and earlier declarations. Stable hashes selected one theorem per module for 24 modules. The other 84 supplied 346 training theorems with 1,896 tactic blocks. Reference length influenced selection. Search received each source through the statement's `:= by`, excluding its proof. Prior declarations and their proofs could appear in that prefix.

Both policies used the same frozen Ternary Bonsai 2.5 27B PTQ1_0 controller and prompt format, temperature zero, seed 17, at most one call and 112 generated tokens per task. Each search had up to 20 attempted actions, depth six, 1,500 bytes of compact JSON evidence per request and a 75-second deadline checked between actions. This byte cap omits scores, prompts and MCP framing. An outstanding call could run past the deadline. The policies alternated which went first.

The hybrid combined the earlier local premise mesh with a learned Mathlib reranker and a recursive tactic scorer. The control used lexical ranking and empirical tactic frequencies from training. Several components changed together. This comparison cannot isolate the effect of recurrence.

| Recorded outcome | Hybrid | Lexical |
|---|---:|---:|
| Accepted proofs | 0/24 | 0/24 |
| Initial goals loaded | 21 | 21 |
| Stopped at action budget | 18 | 18 |
| Timed out | 3 | 3 |
| Attempted actions | 407 | 404 |
| Successful nonterminal state changes | 46 | 45 |
| Model calls | 21 | 21 |
| Nonempty parsed scripts | 15 | 17 |
| Prompt plus generated tokens | 10,139 | 10,299 |
| MCP calls | 54 | 53 |
| Evidence bytes | 75,860 | 75,382 |

The same three source prefixes failed to load in both arms and on retry. Two reported earlier elaboration or rewrite errors. One triggered an internal backtracking error. All three remain in the denominator. Five of six timeout records involved `exact?`. The custom fallback now skips that tactic. The recorded comparison retains it. Cache and workload differences make the elapsed times unsuitable for a speed claim.

EvalMath FSI-01 returned **inconclusive** for 24 tied pairs and a five-percentage-point effect floor. This was an unsealed development comparison without preregistration or attestations of independent clusters and exchangeable labels. It establishes neither superiority nor equivalence. See `live24/plan.json`, `totals.json`, `paired.jsonl` and `fsi.json` in that directory.

## Where the models struggled

**Premise retrieval missed nearly every measured reference.** The Mathlib export contains 98,837 theorem records from selected module families. It uses theorem names, defining modules and constants in types, excluding proof terms. Filtering retained 88,178 names. Only 40 of 749 distinct per-theorem qualified training references reached the lexical top 32, leaving 36 examples for the 3,937-parameter reranker. A reranker cannot recover a missing candidate.

After the trial, I compared evidence packets with explicit, fully qualified, indexed names in the reference proofs. Thirteen statements contained 34 such references. Both policies returned exactly one, `Ideal.span_singleton_prime`. Further requests added no hits. This diagnostic misses aliases, unqualified names and alternative valid proofs. It measures one proxy for useful evidence. The later optional MCP type lookup retrieved Lean's printed type for `Ideal.span_le` on the example goal `Ideal.span s ≤ I`. The trial itself used names and local snippets. See `live24/coverage.json` and `type-example.json`.

**A changed goal can still be hard to solve.** I tried ten primitive tactics from each of 198 Lean states, giving 1,980 probes. Collection replayed up to three reference blocks for one theorem per training module. Two traces timed out and contributed only completed states. The 14,715-parameter model shares an update over two rounds, each with two latent updates and one answer update. Training used 155 states from 64 modules for 32 epochs with seed 43. Its objectives were state change, goal-count reduction and teacher tactic family.

| On 43 validation states from 20 other training-pool modules | First choice changed state | Any of first three changed state |
|---|---:|---:|
| Training frequency | 22 | 28 |
| Linear | 25 | 29 |
| Recursive | 26 | 30 |

At least one primitive changed the state in 35 of 43 cases. None of the validation probes closed a proof. The one-state edge over the linear scorer is descriptive. The two new learned components and the existing 76,960-parameter mesh total 95,612 parameters, excluding the 27B controller and offline baselines. These experiments do not demonstrate an advantage over a full TRM or LDT implementation.

## Next experiment

Improve candidate coverage before increasing controller size. Compare type-based retrieval, earlier-proof transfer and their combination on disjoint modules with the same search budget. Freeze the policies before observing outcomes. Count compiled proofs first, then report model tokens, Lean calls, elapsed time and abstentions separately. The bundle's guide includes instructions for receipt checks, refitting, running MCP and testing a trusted custom statement.
