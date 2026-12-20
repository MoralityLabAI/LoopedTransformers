# Library context results

20 December 2026 · CPU development study · LoopedTransformers · Lean 4.19.0

**Use exact lookup for these queries.** SQLite matched the prerequisites before returning candidate records to Lean. On the first development set this reduced the number of packets crossing that boundary from 384 to 58. All 58 verified proofs survived. On the second set the count fell from 384 to 51, with all 51 proofs preserved. These are packet counts. No database latency, model token cost or production throughput was measured.

## What training changed

Each run used the same 192 generated training libraries. The two development sets contained separate groups of 64 fresh library seeds. Every query had 13 pinned facts, five current candidates and one tempting candidate with a stale dependency. All 256 stale packets in each run failed admission. Some queries had no complete proof among the current candidates.

A correct decision selects a verified proof when available or abstains when none qualifies. Scores describe the first selection **before** any serving-time rejection. The live lookup refuses to emit an unverified selection. The order column counts changes in the exact selection, including changes between two wrong choices, when candidate order was reversed.

| Development roots | Method | Correct decisions / 64 | Proofs | Correct abstentions | Order changes |
| --- | --- | ---: | ---: | ---: | ---: |
| 192–255 | First indexed match | 12 | 12 | 0 | — |
| 192–255 | Direct premise match | 19 | 19 | 0 | — |
| 192–255 | Exact closure | 64 | 58 | 6 | — |
| 192–255 | LDT-style ranker | 64 | 58 | 6 | 0 |
| 192–255 | Raw CGRT | 2 | 2 | 0 | 17 |
| 256–319 | First indexed match | 8 | 8 | 0 | — |
| 256–319 | Direct premise match | 18 | 18 | 0 | — |
| 256–319 | Exact closure | 64 | 51 | 13 | — |
| 256–319 | Raw CGRT | 4 | 2 | 2 | 14 |
| 256–319 | CGRT with expanded prerequisites | 64 | 51 | 13 | 0 |

The raw graph leaves some evidence four edges from a candidate. Compiling each rule pair into a single three-premise rule made that evidence directly accessible to the graph model. The raw and expanded models each had 29,483 parameters. The LDT-style ranker had 2,305. The two successful proposals both get substantial help from deterministic preprocessing. Shorter paths, changed graph size and different optimization behavior are confounded. This comparison cannot establish the cause of the raw model's failure.

## Strength of evidence

* **Formal.** [Guard.lean](Guard.lean) proves that admission implies the declared byte bound and that a positive packet entails the goal for every assignment satisfying the pinned facts. Lean reported no axioms for `byteBound` and only propositional extensionality for `sound`. These statements apply to the typed checker. An unverified file, external tokenizer or database outside that boundary needs its own checks.
* **Finite replay.** The prefilter and unfiltered verifier agreed on every verified packet across all 320 distinct libraries. A repeat of the original experiment reproduced the source, labels, losses and per-query results byte for byte. Seven regression tests covered the budget boundary, scope, revision, invalid structure, absent evidence, ranker inputs and fail-closed lookup.
* **Development evidence.** EvalMath FSI-01 classified each original comparison against exact closure as inconclusive. The exploratory scaffold comparison had 60 candidate-only successes, zero raw-only successes and four ties. FSI-01 classified it as suggestive. All three strict power reports withheld confirmation. Reversing order changed raw choices without changing binary correctness in the observed runs. A zero binary sham effect therefore misses real selection instability.

The study used one fitting seed and related graph templates. No protected or sealed split was opened. The next useful test would split by actual source modules, preserve transitive import boundaries and compare verified proof yield under a fixed budget of expensive checker calls. Require gains over exact search on a task where compiling all possible proof packets is costly before adding a learned serving dependency.

## Reproduction anchors

See [instructions](README.md), [original design](PLAN.md) and [follow-up design](FOLLOWUP.md). The run directory contains raw paired outcomes and rankings in `dev.jsonl`. Their SHA-256 digests are below.

| Run | Digest |
| --- | --- |
| Original | `95fbd6f44aa91cf58f035c97b11d50903008e3d24d770d8514623ab037dc6b00` |
| Follow-up | `0697a8be6ec340f55257ad453ced2f96a21aaf93083870210264295e71747f79` |
