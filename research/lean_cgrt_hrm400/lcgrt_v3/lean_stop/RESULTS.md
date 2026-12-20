# A provable stopping rule for a small Lean ranker

**The 5,049-parameter worker preserved its limiting top choice on 276 of 276 development queries.** It matched a recorded premise on 72 of them. The previous 5,121-parameter loop matched 80 and a linear control matched 73. The strongest use for this worker is an auditable ranking decision. The results give no reason to replace the existing loop for accuracy.

The [Lean file](LeanStop.lean) checks the recurrence for arbitrary real inputs, a rule for discarding candidates and an exact alternative to iteration. It also checks the winner among all 31 quantized candidates of one real MCP request. The [replay guide](README.md) explains how to reproduce the results.

## A worker that can construct a witness

Earlier search could apply a rule to a goal but had no general action for choosing a term in an existential proof. Here the host supplies a specific general statement about a contraction on a nonempty complete metric space. It asks for a point with four properties. The host supplies the four obligations, predicate namespace, binder pattern, tactic templates and mathematical framing. The worker finds a term and the declarations to close the fields.

1. The local MCP service retrieves a shortlist and ranks the 31 names under `ContractingWith` on the root query. Five of the first 12 signatures contain the application `ContractingWith.fixedPoint f hf`. The host tries the repeated application as the witness.
2. The service reranks candidates for each substituted obligation. Lean checks each attempted proof in a fresh command state. The uniqueness goal initially receives a fixed-point fact and rejects it. The second choice succeeds.
3. The host assembles the four successful applications and checks the complete theorem. This took five MCP queries and six Lean checks including the failed attempt. The proof uses the standard fixed-point results from Mathlib. No 27B controller was called.

| Field | Accepted declaration under ContractingWith | Rank |
|---|---|---:|
| The point is fixed | fixedPoint_isFixedPt | 1 |
| Every fixed point equals it | fixedPoint_unique | 2 |
| Iterates converge to it | tendsto_iterate_fixedPoint | 1 |
| Distance to it is bounded by the step residual | dist_fixedPoint_le | 1 |

The generated `limitWitness` is used in the proof of the score guarantee. The proof of contraction, the scalar reduction and the surrounding proof templates were written for this architecture. This is one constructed demonstration with knowledge of the library. The theorem prover has no unrestricted ability to invent intermediate lemmas. A retriever predicting the wrong premise can still receive a perfect ranking certificate for its own scores.

## Why stopping is safe

A shared 26 → 140 → 9 SiLU network maps each candidate's features to eight hidden inputs a and a scalar b. Training uses six cycles from zero. At inference the nine inputs are rounded to multiples of 1/4096. Let d be +1 on the first four coordinates and −1 on the last four. One cycle F fixes y during two hidden ticks, then updates the score.

```text
tick(z, y)ᵢ = max(0, aᵢ + (zᵢ + y)/4)
Z            = tick(tick(z, y), y)
Y            = b + (3/16) Σᵢ dᵢ Zᵢ + y/8
F(z, y)      = (Z, Y)
```

Use the maximum absolute coordinate as the distance on pairs of states. If two inputs are distance D apart, the first hidden tick differs by at most D/2, the second by 3D/8, and the new score by at most 11D/16. Lean proves this bound for every a and b. Hence there is a unique equilibrium, iterates converge from every start and the **new** score differs from its limit by at most (11/5) times the distance from the previous state to the new one.

The runtime uses arbitrary-precision integers with a common denominator multiplied by 256 per cycle. It drops a candidate only when its upper bound is strictly below a surviving lower bound. The lattice of possible top slots can only shrink. An exact verifier checks the proposed removal before the update. A tie survives and multiple remaining slots at the 16-cycle cap produce abstention. This eliminates candidates only from the top-score contest. It never rules out a valid mathematical argument.

### A faster route to the same answer

At equilibrium, zᵢ = max(0, 4aᵢ + y)/3. Substitution leaves one scalar equation.

```text
14y = 16b + Σᵢ dᵢ max(0, 4aᵢ + y)
```

Sort the eight inputs in descending order. With an active prefix S the candidate root is (16b + 4 Σᵢ∈S dᵢ aᵢ) / (14 − Σᵢ∈S dᵢ). Extend the prefix while the next activation is positive. The denominator stays between 10 and 18. The vectorized solver uses their least common multiple as a common scale and checks the equation after solving. It first rejects large inputs to prevent signed 64-bit overflow. The reference solver uses Python integers and fractions.

Lean proves that any solution of this equation yields the true equilibrium score. It checks 31 explicit instances and all 30 strict comparisons for the root MCP query. Slot 0, corresponding to `ContractingWith.exists_fixedPoint` in the recorded packet, has limiting score 65757/13312. The five witness occurrences came from other signatures. The compiler confirmed the seven named declarations with only `propext`, `Classical.choice` and `Quot.sound`. The mapping of names to inputs, neural encoder, quantization and Python routines remain outside these proofs.

## Development evaluation

The inherited pool has 3,349 statements, 1,481 with references. A deterministic SHA-256 hash of module names modulo five assigned 276 statements in 67 modules to readout and 1,205 in 292 modules to fitting. Only the fitting records supplied neighbor votes, with the query's own module excluded. The index also uses 88,178 admitted printed theorem types. The statement title, header and similarity to existing training proofs can all influence the ranking. This measures reference recovery on a reused development pool.

The common shortlist recalled at least one label for 992 fitting statements and 223 readout statements. All three workers trained for 14 epochs on the same 992 rows with seed 53. A fresh training run reproduced all weights byte for byte. All 276 readout rows count, including 53 unavoidable shortlist misses. The lists contained 392 of 648 distinct per-query references. No query's own name appeared in its list. A top hit means that the reference list contains the selected name. A different name can still give a valid proof.

| Selection | Hits / 276 | Rate | Choices differing from the exact limit |
|---|---:|---:|---:|
| First shortlist entry | 60 | 21.7% | 120 |
| Linear, 27 parameters | 73 | 26.4% | 65 |
| Existing two-state loop, 5,121 parameters | 80 | 29.0% | 76 |
| New worker, one quantized cycle | 75 | 27.2% | 18 |
| New worker, six floating-point cycles | 72 | 26.1% | 0 |
| Six or 16 exact cycles, each | 72 | 26.1% | 0 |
| Interval stopping | 72 | 26.1% | 0 |
| Direct scalar solution | 72 | 26.1% | 0 |

The interval method took 3 to 11 rounds, median 5. It used 55,252 candidate cycles across 17,606 candidates, 80.4% fewer than a dense 16-cycle run and 47.7% fewer than a dense six-cycle run. Every remaining set retained every exact maximizer. No query had a tied maximum or abstention. The direct scalar and vectorized solvers agreed on every candidate score. This finite check complements the general Lean proof.

Paired FSI-01 used module groups, five comparisons, familywise alpha 0.05 and an exploratory five-point effect floor. Relative to the previous loop the certified worker gained seven hits and lost 15. The equal-module mean difference was −2.38 points with a descriptive bootstrap interval from −9.58 to +4.98 points. It gained one hit and lost four against one cycle. **All five results were inconclusive.** The experiment was unsealed, with a single training seed, no preregistration, no independent sham calibration and no attestation of cluster independence or paired-label exchangeability. No calibrated p-values or causal mechanism claims follow.

## What took less time

With quantized inputs already available, the median of five rotating-order Python measurements was 13.64 ms/query for 16 cycles, 4.82 for six, 5.29 for verified stopping, 0.83 for one and 0.65 for the direct fraction solver. Bookkeeping made verified stopping slower than six dense cycles despite fewer updates.

A second diagnostic includes encoding, the numerical readout and top selection on cached padded features. Each cell gives the initial median and a repeat in **microseconds per query** across eight rotating-order passes per run. PyTorch used two CPU threads. The direct path includes rounding, array conversion and the scalar equation check.

| Method | Batch 1, initial / repeat | Batch 32, initial / repeat |
|---|---:|---:|
| Linear | 76 / 43 | 4.6 / 4.7 |
| Existing two-state loop | 5,853 / 5,648 | 777 / 758 |
| New worker, six float cycles | 2,701 / 2,019 | 447 / 440 |
| New worker, direct vectorized limit | 1,935 / 1,663 | 299 / 229 |

The first pass overlapped other work. The repeat was run separately. Its direct calculation took about 18% less time than six float cycles for single queries and 48% less at batch 32. The repeated batch-one direct times ranged from 1.24 to 2.30 ms/query, overlapping the six-cycle range of 1.53 to 2.82 ms. Both batch sizes reproduced all top choices and all quantized anchors. Timings exclude index building, feature retrieval, MCP traffic, proof search and compilation. The full MCP demonstration runs both the interval and direct methods for checking. These measurements cannot predict its end-to-end speed.

## Decision

Keep the previous loop as the stronger observed reference retriever. Use the direct computation where an exact limiting score is required. For a low-cost general reference baseline the linear model remains competitive. These are task-specific two-state and lattice components. The experiment establishes no advantage over a reference TRM or LDT and solves no open mathematical problem. The next meaningful comparison is proof completion with and without the witness action on independently chosen statements, under matched compiler time and retrieval budgets.
