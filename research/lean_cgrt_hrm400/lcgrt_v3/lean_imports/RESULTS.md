# Can a small recurrent mesh use imported Lean lemmas?

**One extra statement closed with learned import selection.** In a 12-statement development trial, local-only search closed two goals. The recurrent ranker, graph ranker and their hybrid each closed three. The distinguishing proof needed only the imported lemma. The 27B fallback added no successes. These data support trying cross-file retrieval, while leaving the value of a hybrid or a large controller unresolved.

**The clearest efficiency result concerns context size.** With the same registered Lean source already present on the host, the hybrid sent 2,788 bytes of premise evidence instead of 5,000 across the 12 statements. Removing unused signatures preserved every deterministic tactic and schedule. That saves 44.24% of the evidence bytes. It says nothing by itself about latency, total MCP traffic, prompt tokens or compiler memory.

## Complete proofs

The trial allowed up to three scripts per statement. Columns show cumulative successes out of all 12, including failures to load the original context. Attempts count the scripts reached before stopping on a proof. The compiler executed each distinct script once per statement so that several policies could share a result.

| Policy | By 1 | By 2 | By 3 | Attempts |
|---|---:|---:|---:|---:|
| No evidence | 2 | 2 | 2 | 23 |
| Local hints only | 2 | 2 | 2 | 23 |
| Handwritten import heuristic + local | 2 | 2 | 2 | 23 |
| TRM-style import + local | 2 | 3 | 3 | 22 |
| Graph import + local | 2 | 3 | 3 | 22 |
| Hybrid import + local | 2 | 3 | 3 | 22 |
| Hybrid import alone | 2 | 3 | 3 | 22 |
| Hybrid then 27B fallback | 2 | 3 | 3 | 22 |
| 27B proposals first, padded with generic tactics | 1 | 1 | 1 | 25 |

The two easy statements were `dividedDifferenceDataOfPeriodic_divDiff` and `IsBoundedUltrametricSeminorm.toRingSeminorm_apply`. The first script tried reflexivity or an assumption. The third success, `isRkFinite_blockCoordinateRange`, followed from `isRkFinite_range`. The statement defines a block coordinate range as an image of a finite index type. Lean could match it to the imported finite-rank result. The local support lemma could be omitted. The second script applies the first suggestion and tries elementary closing tactics. The final deterministic script can try an argument assignment, elimination and simplification.

Only 9 contexts loaded. Earlier declarations blocked `map_quotient_pow_isNilpotent`, `not_powerMultipleInPrime_one` and `eval_sortedPluckerPolynomial` before tactic execution. Of 143 distinct scheduled scripts, 106 ran. Fourteen accepted scripts correspond to three distinct statements. Their complete source files were checked again in fresh Lean processes with an allowlist of `propext`, `Classical.choice` and `Quot.sound`. The bundled evidence is in `imports/proofs.json`, `imports/trace.jsonl`, `imports/proofs/` and `imports/standalone.jsonl`.

The shared context checks took 922.76 seconds in total. The sum of the replayed attempt times was 5.98 seconds for local-only and 3.33 for the hybrid, excluding setup, model calls, retrieval and independent certification. This was one shared run with differing scripts and no controlled timing repetitions. It cannot establish a wall-clock speedup.

## What the models learned

The small workers rank candidate names using features of the current declaration, premise signatures and lexical overlap. They were trained on name mentions in earlier Lean proofs. They do not predict full proof terms. The local worker uses the earlier training run. The new import workers use 512 positive queries from 174 modules, out of 1,983 eligible training declarations. Across three seeds (1709, 2851 and 4013), each architecture trained for 12 epochs. The linear baseline has 37 parameters. Each nonlinear worker has 3,289. Per-architecture scores average the three seeded models.

The TRM-style worker repeats two latent updates before each of two answer updates, with pooled messages. Its graph counterpart uses a weighted neighborhood of signature features. The hybrid reorders the recurrent worker's top three using the graph worker, so its top-three membership cannot improve over the recurrent shortlist. The single-update control uses the same parameter count. This experiment tests small rankers and a bounded evidence selector. It does not benchmark full TRM or LDT systems.

| Imported reference retrieval | Top 1 | Top 2 | Top 3 |
|---|---:|---:|---:|
| Most recent | 40 | 52 | 60 |
| Lexical | 115 | 151 | 177 |
| Linear | 116 | 157 | 182 |
| One update | 116 | 157 | 186 |
| TRM-style | 118 | 160 | 189 |
| Graph | 120 | 164 | 190 |
| Hybrid | 122 | 164 | 189 |

Of 798 evaluation queries from 111 modules, 371 in 102 modules had at least one recognized imported name in the reference body. Only those 371 appear in the table. Labels are exact tokens or unambiguous short suffixes. They can miss aliases and include incidental mentions. A name match does not imply a proof needs that declaration. The learned models consider up to 32 candidates, initially taking 16 by recency and 16 by lexical score, then filling overlaps by score. On 61 queries no positive survived this cut. The lexical and recency orderings can use the full list. Removing mentions already visible in the statement left 367 positive queries with 120 hybrid top-one hits. See `imports/references.json`.

The hybrid gained 23 top-one hits and lost 16 against lexical ranking. Against TRM-style ranking it gained 14 and lost 10. The paired FSI-01 checks grouped by module found **all retrieval comparisons inconclusive**. The proof comparison to local-only had one gain and zero losses, marked suggestive. Against the TRM-style or import-only policies there were zero discordant proof outcomes. The 13 comparisons were exploratory with alpha 0.05 and a 0.05 minimum effect. They were neither preregistered nor sealed, and independence across modules was not assumed. See `imports/evidence/`.

## Split and controller

The development partition uses a dependency-aware split. There were 410 candidate fit modules and 122 evaluation modules after removing earlier proof panels and their ancestors. Training and evaluation exclude colliding local premise names. Evaluation excludes identical normalized training headers. Earlier retrieval work could have seen some evaluation statements. No sealed readout was used.

The proof panel required a local option, at least four imported candidates, a prefix up to 100,000 characters and a reference body up to 320 characters. Selection preferred bodies up to 160 characters, then a hash order. Ninety eligible declarations spanned 21 modules. A maximum of one per module and a ban on one panel target occurring in another target's dependency context left 12. Reference length influences selection. This small, short-proof sample cannot represent open research questions. Inputs, rankings and paired proof schedules have separate hashes in `imports/`. All failed contexts remain in the proof denominator.

The optional local controller was `Ternary-Bonsai-2.5-27B-PTQ1_0.gguf` at temperature zero with a 112-token limit. It received the declaration and up to two full premise records. A restricted parser admitted at least one tactic on 8 of 12 calls. An initial attempt requesting 20 GPU layers timed out before recording a ballot. A fresh run requesting 99 produced the complete comparison, with 4,264 prompt tokens and 370 completion tokens. Calls took 45.40 seconds in a 72.16-second preparation run. Ballots were precomputed for all 12 for comparison. The live fallback would have reached six calls on these loaded contexts after the first two hybrid attempts. The comparison tests a tactic proposer, leaving broader controller planning untested.

## Separate diagnostics

**Name resolution.** Two of the six remaining failures after context load used a short lemma name from a sibling namespace. Retrying those two with fully qualified names closed `orthoPBasisPreservedBySeparableAdjoin_of_prime`, independently recompiled as `imports/qualified/proofs/fd72984926e77172-44b5974cc836.lean`. The other lemma resolved but its conclusion did not match. The live solver now qualifies simple unambiguous imported declarations. This targeted repair does not change the original score or establish a comparative gain.

**Lean context reduction.** Removing earlier declarations cut the inlined compiler contexts from 911,091 to 432,440 bytes, but only four loaded and none solved. In seven contexts a modifier such as `variable (Y) in` could be left attached to the wrong declaration. Removing those orphaned modifiers and retaining the other five original slices yielded 432,243 bytes, ten loaded contexts and the same three solved statements. Three representative reduced sources compiled independently. One previously loading statement failed after reduction. These slices change the Lean environment, so they remain diagnostic only. See `imports/slice/` and `imports/scope/`.

**Goal-conditioned MCP.** A separate, constructed example asks Lean to bound distance to a fixed point of a two-stage map. With Lipschitz bounds `a` and `b`, `0 ≤ b`, `b * a < 1` and `(B ∘ A) z = z`, the proved inequality is

```text
dist x z ≤ dist x ((B ∘ A) x) / (1 - b * a)
```

The static solver failed on all three attempts. In the interactive run the second step applied `residual_error_bound` and retained the remaining distance inequality. The third step used a new MCP hint, `two_stage_dist_le`, to close that goal. The 95-byte initial packet and 47-byte follow-up totaled 142 evidence bytes. Lean 4.33.1 certified the complete two-line proof. The run took 99.02 seconds, including 43.13 seconds of setup and 22.95 seconds of certification, versus 71.60 seconds for the failed static run. Only one unused local lemma remained. This demonstrates a working state transition and fresh retrieval. It supplies no evidence of a ranking advantage or that a neural model satisfies those mathematical hypotheses.

## Decision

Keep the low-cost import selector and the option to retrieve again on a changed goal. Leave the 27B worker optional. The next discriminating comparison should give static, fresh-goal and shuffled-goal retrieval the same hint and kernel budgets on previously unused multi-step statements with multiple plausible unused lemmas. Record failures to load separately while retaining them in the denominator. Count independently compiled proofs and measure end-to-end time including context setup. These results do not establish superiority over a TRM, a major mathematical discovery or general proof efficiency.
