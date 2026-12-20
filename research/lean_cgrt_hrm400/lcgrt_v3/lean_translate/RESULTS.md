# When should a small reader ask the planner?

**For an exact statement, specify the reading direction and ask about every distinct operator phrase.** On 16 new development questions this produced 16 exact statements. A selective single-state reader spent 59% fewer planner tokens and produced 14 exact statements. Its two mistakes went undetected by agreement between readers. Confirmation against the signed request caught both.

These are small, deliberately paired examples from one family of closure and interior questions. The comparison concerns formalization before proof search. It does not establish a general accuracy rate, a new theorem, or a better reasoning architecture.

## What the formal check covers

Each side consists of a direction and a list of chunks. Positive k denotes closure at level k, negative k denotes interior, and zero denotes complement. Level 1 is finest. With a temporal reading, taking the regular open transform at level 2 followed by complement becomes `[0, -2, 2]`. The transform itself is interior of closure. Reversing the individual symbols would change the statement.

Lean proves that compiling either reading of any list of the ten supported operations agrees with its set-theoretic meaning on every chain. The classifier vocabulary comes from that compiler. The training examples pair English aliases with the vocabulary by hand. The proof starts **after** the choice of meaning for each phrase. The existing profile expert checks exact identities or produces counterexamples. The 27B planner does not prove those statements.

The new Lean runs checked the compiler theorem and 363 printed application theorems across four files. Some statements recur across files. The four files have 121, 127, 67 and 48 axiom reports. Every report lists only propext, Classical.choice and Quot.sound. The main pilot alone covers 66 distinct signed requests, including mistranslations, and 55 distinct typed side encodings.

## Frozen 24-question comparison

The 12 pairs each change a direction or a phrase and reverse the correct yes/no answer. There are 152 slots, including 48 headings. The headings here are natural language. Exactness requires reproducing both operator lists without simplification. A pair counts only when both translations match. Yes/no is a diagnostic on the translated questions.

| Route | Exact / 24 | Both / 12 | Yes/no / 24 |
|---|---:|---:|---:|
| 27B direct signed generation | 0 | 0 | 10 |
| Nearest training phrase | 7 | 3 | 16 |
| 27B with nearest two | 8 | 3 | 17 |
| Linear reader | 15 | 6 | 18 |
| Single-state reader | 14 | 6 | 17 |
| Two-state reader | 14 | 6 | 19 |
| Two-state without type projection | 14 | 6 | 19 |
| 27B with two-state top two | 14 | 6 | 19 |

Each of the 72 first replies parsed. The recurrent shortlist could express the exact answer on 20 questions, versus 16 for lexical retrieval. The planner picked the first recurrent option on 150/152 slots. The small reader and the planner agreed on 22 questions, including eight mistakes.

The direct, lexical and recurrent planner conditions consumed 7,083 / 7,073 / 7,073 prompt tokens and 309 / 176 / 176 completion tokens. Sequential generation calls took 25.06 / 21.01 / 16.82 s in aggregate. Stdio shortlist calls added 0.41 and 0.48 s in the latter conditions. Server startup took 18.83 s. Different output formats, prompt caching and one machine run limit latency comparisons.

The FSI-01 bridge counted 14 wins, no losses and ten ties for the recurrent shortlist with planner versus direct signed generation. The verdict is **suggestive**. One family, an unsealed readout and unattested independence and exchangeability preclude a population test. The prompt and output constraints change along with the context. The planner adds zero exact matches over the same reader alone.

## Follow-up on the same 24 examples

Reversing each pair of recurrent choices changed 96/152 selections. Exact translations fell to 0/24. The original instruction told the model to choose the first option when unsure. This measures sensitivity to presentation and that fallback instruction together.

I then used the longest literal training alias as a second reader. On disagreement or no match, the planner got one phrase and all type-compatible choices twice, in opposite orders. Stable choices replaced the reader's guess. Unstable choices retained the guess for scoring and raised a review flag. Across 38 distinct unresolved phrases this took 76 calls and 9,858 total tokens. With fallback the result was 19/24, including 9/12 complete pairs. All 104 operator slots matched the annotated actions. The five misses involved direction. Only two questions had no flags. Both were exact. This procedure was designed after inspecting the primary results.

## Additional 16 questions with explicit order

Eight new pairs use `time` or `math` in the heading. None of the operator phrases after level removal matches the training or earlier test phrases exactly. They share the same technical vocabulary. On their own, nearest, linear, single-state and two-state readers scored 8, 9, 9 and 5 out of 16. The two-state route with isolated planning scored 14/16 on its initial run, including 7/8 pairs. It made 34 calls and used 4,618 prompt plus 68 completion tokens. Its planner calls took 11.05 s excluding startup and retrieval.

To compare costs I collected the missing options for all previously skipped phrases and replayed the same recorded responses under each routing rule. There are 64 operator occurrences and 35 distinct level-stripped phrases. The cache is shared across the 16 questions. Tokens below include full prompts and completions. Costs exclude small-reader computation, protocol overhead and Lean checking.

| Rule for skipping the planner | Calls | Tokens | Exact / 16 |
|---|---:|---:|---:|
| Unique longest literal alias | 24 | 3,230 | 11 |
| Alias and linear reader agree | 26 | 3,542 | 13 |
| Alias and nearest reader agree | 28 | 3,846 | 13 |
| Alias and single-state reader agree | 30 | 4,152 | 14 |
| Alias and two-state reader agree | 34 | 4,686 | 14 |
| Always ask twice | 70 | 10,024 | 16 |

The cost comparison is retrospective. Every isolated response was stable across the two orders here. The two-state reader and the literal alias both took “exclude the entire finest closure” to mean closure alone. This dropped a complement in questions r9 and r10. The resulting Boolean changed only for r9. The same mistake survived single-state screening. Asking about that entire phrase recovered the complement. A signed confirmation withheld both mismatches in the stdio replay.

## What is transferable

A compact planner can use a typed interface, cache repeated questions and delegate the proof obligation to a verified expert. For this grammar, checking each phrase gave the strongest observed coverage. For a tighter budget, the single-state route matched the two-state route with fewer tokens. Their signal comes from hand-labeled paraphrases of Lean operations. Neither learned open-ended proof search. Type projection here checks level compatibility and did not change the two-state top choice. No result establishes an advantage over a reference TRM or LDT, or transfer to another mathematical family.

The earlier eight free-form examples motivated the failure analysis and are excluded. All later questions are segmented and use the same author and mathematical family. A stronger test would use independently authored problems from multiple mathematical domains with formal statements written before model evaluation.
