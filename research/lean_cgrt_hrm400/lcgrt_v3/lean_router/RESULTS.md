# Routing real Lean statements with small recurrent workers

**The three-router ensemble proved 4 of 52 development statements in three attempts each. A linear model and a fixed order learned from the training counts reached the same four.** No candidate in the entire menu solved any additional statement. Improving the menu is the larger opportunity on this panel.

The first recurrent checkpoint solved one statement. The matched single-pass checkpoint solved three. An independent 27B selector found three. Neither recurrence nor use of the larger controller demonstrated a reliable advantage here.

## A proof that needed retrieval in this experiment

For an ideal `I` of a commutative ring, suppose `b ∈ I`. The goal is to show that the degree-one monomial of `b` belongs to the Rees algebra of `I`. The highest-ranked premise from MCP gave the equivalence between membership of a degree-`i` monomial and membership of its coefficient in `I ^ i`. Setting `i = 1` reduces the goal to the hypothesis.

Only the two strategies using external hints succeeded on this statement. The live ensemble chose the following script on its first attempt, with no language model call.

```lean
simp_all [reesAlgebra.monomial_mem, IsLocalization.injective]
```

The live run and the isolated compiler returned identical source hashes. The full one-off live run took 84.4 seconds, including startup, local retrieval and 23.4 seconds for the final compiler check. The local service and index startup cost matters for interactive use.

I then tested every subset of the three external hints with `simp_all`. All four subsets that included `reesAlgebra.monomial_mem` worked. The other four failed. A separate check removed all preceding project declarations and the unused Noetherian assumption. This shorter statement compiled in Lean 4.33.1.

```lean
import Mathlib

open Polynomial

theorem degree_one_mem_rees {A : Type*} [CommRing A] (I : Ideal A) {b : A} (hb : b ∈ I) :
    monomial 1 b ∈ reesAlgebra I := by
  simp_all [reesAlgebra.monomial_mem]
```

The deletion experiment and the generalization occurred after evaluation. This elementary consequence of an existing Mathlib theorem counts as one solved statement. It supplies no evidence of novelty. Other proofs outside the menu may use different facts.

## Paired results

Each policy could select three distinct scripts from up to 15 available templates. The columns headed 1, 2 and 3 give cumulative verified successes out of 52. Attempts stop on the first proof. Recorded time sums the corresponding compiler calls in the saved table, rounded to seconds.

| Policy | 1 | 2 | 3 | Attempts | Recorded time | 27B calls in replay |
|---|---:|---:|---:|---:|---:|---:|
| Fixed generic order | 1 | 1 | 2 | 151 | 224 s | 0 |
| Training coverage order | 3 | 4 | 4 | 146 | 353 s | 0 |
| Linear | 2 | 3 | 4 | 148 | 230 s | 0 |
| Single pass | 2 | 3 | 3 | 148 | 130 s | 0 |
| Recurrent | 1 | 1 | 1 | 151 | 235 s | 0 |
| Recurrent without coverage adjustment | 1 | 1 | 2 | 151 | 238 s | 0 |
| Recurrent with cost adjustment | 1 | 1 | 2 | 151 | 214 s | 0 |
| Three single-pass models | 3 | 3 | 3 | 147 | 233 s | 0 |
| Three recurrent models | 3 | 3 | 4 | 147 | 233 s | 0 |
| Local 27B selector | 2 | 2 | 3 | 149 | 99 s | 51 |
| Recurrent first, 27B on attempt three | 1 | 1 | 2 | 151 | 226 s | 50 |

The training coverage order used `blend`, `aesop`, then `typed_elim` throughout the loaded panel. The first two sufficed for all four of its successes. `blend` uses `simp_all` with relevant local definitions, up to one local theorem and two retrieved premises. It is a strong baseline. A separate check of the whole menu found two solvable statements with generic tactics alone and three with local hints added. Adding external hints raised this ceiling to four.

The 27B run actually requested all 52 rankings before scoring, using 45,136 prompt and completion tokens. The frozen Ternary Bonsai 2.5 27B PTQ1_0 selector returned three distinct usable keys 44 times. The host filled missing slots in menu order on the other eight. The call column describes replay under early stopping. Replaying the selector after context loading would charge 44,170 tokens. Reserving it for a third attempt would charge 43,332. The large model chose worker IDs only. Its text could never become a tactic.

Treat timings as descriptive. The compiler ran each distinct menu entry once from a shared context, in menu order under varying CPU load. Offline policy replay excludes 762 seconds of context preparation, startup, model inference, retrieval and final independent checks. It cannot establish a wall-clock speedup. The standalone live example above illustrates those omitted costs.

### Four distinct successes

| Development theorem | Three-router winning action | Generic solution available |
|---|---|---|
| `ultrapowerClass_add` | `aesop` on attempt three | Yes |
| `ringKrullDim_mvPolynomial_fin` | Blended simplification | Yes |
| `monomial_one_mem_reesAlgebra` | Blended simplification | No |
| `universalEval_algebraMap` | Simplification with local definitions | No |

The compiler checked 727 candidates across the 51 contexts that loaded. All 13 successful scripts in the results directory solve one of those four theorems. The context for `span_coverRelation_eq_map` lacked an inferred algebra instance, even after a reduced-prefix retry. It counted as a failure for every policy. Each successful evaluation target retained its full reconstructed context. A fresh Lean process recompiled one witness for each and both shortened training proofs. The only reported dependencies were `propext`, `Classical.choice` and `Quot.sound`.

## Design and controls

- The development panel contains 52 existing Desingularization statements from 24 modules outside the previous fitting and query module sets and their ancestors. The source split uses one to four reference tactic blocks for selection. Inference sees the target prefix ending at `:= by`. Earlier declarations remain visible. The importer reconstructed parent modules in local sections. Shared ancestors and related mathematics can correlate the examples.
- Initial training used 1,396 tactic-use records from 203 separate modules. The proxy teaches which tactics occur in earlier proofs. A second stage used compiler feedback from 219 statements across 72 further modules. One training declaration exceeded ten minutes and supplied no label. The remaining 218 had 2,959 checked candidates, 66 successful scripts and 21 statements with at least one success. The low number of positives makes overfitting a concern.
- The original compiler split eight single-command Lean modifiers from their declarations. Correcting the split preserved the concatenated input bytes, including the exact theorem and proof. The harness reran the seven affected training cases and one evaluation case. Both the initial and corrected logs are preserved.
- MCP returned up to six entries within a 1,600-byte evidence budget per statement. The existing learned retriever ranked them. The lattice budgeter chose which types to show. The router took 217 features from the statement, local definitions, available tactics and evidence. It used only the first three external names for the largest external hint list.
- A 32-wide gated update is used once in the single-pass model. The recurrent model shares the update across two latent steps per answer step, with two answer steps. Each deployed checkpoint has 10,639 parameters. Both train for seven proxy epochs followed by 12 compiler-feedback epochs. The linear control has 3,270 parameters and only the second training stage. The state lattice checks which actions are available and removes only an already scheduled action along a hypothetical failure branch. Estimated redundancy can lower priority. A low predicted score cannot certify a theorem or authorize an action outside the menu.
- With seeds 917, 1729 and 4307, recurrent success counts were 1, 4 and 3. Single-pass counts were 3, 4 and 3. Ensembles average probabilities before the coverage adjustment. All small-model schedules were saved before reading evaluation outcomes. The panel was unsealed and the study was exploratory.
- The primary paired comparison was the first recurrent checkpoint against its single-pass control. It had zero unique wins, two unique losses and 50 ties. All six FSI-01 comparisons were inconclusive. The gate used module clusters and a five-percentage-point effect floor. Independence and exchangeability were unverified. These are TRM-inspired controls, with no full reference TRM benchmark. The evidence cannot establish general superiority over a TRM or a language model.

## Files in the bundle

`route/scores/totals.json` contains the full policy table. `route/predictions.json` and `route/controller/choices.jsonl` contain the frozen schedules and actual selector replies. `route/dev.ledger.json` and `route/train.ledger.json` give the candidate results. `route/scores/proofs` includes the 13 successful scripts. `route/standalone.jsonl` records independent recompilation. `route/reduction` covers two training examples. `route/posthoc` contains the separate Rees algebra experiment. `route/live` records the independent MCP run. The [reproduction guide](README.md) describes the commands and external dependencies.
