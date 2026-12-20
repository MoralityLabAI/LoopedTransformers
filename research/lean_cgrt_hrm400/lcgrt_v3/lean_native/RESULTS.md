# From Lean goals to checked worker proofs

**A verified premise filter cut the context sent to the workers by 37% and lifted the number of completed proofs from 7 to 11 on 13 handwritten development problems.** The filtered analytic rule also solved 11. I would use the inexpensive rule as a baseline for this domain and keep a full-context retry. The evidence for filtering is stronger than the evidence for choosing a particular network.

The new Lean tactics turn local inequalities into numeric search requests, then reconstruct proofs of the original statements from the returned paths. The mathematical domain includes topology, lattice inequalities, closure operators and pairs of Galois connections. This is a narrow development test of a proof tool. It establishes neither a major mathematical discovery nor an advantage over a reference TRM or LDT.

## How it works

For example, suppose A is contained in the closure of B, B is contained in C and the closure of C is contained in D. The tool proves that the interior of the closure of A is contained in the interior of D. It lifts the first two premises under interior and closure and the last under interior alone. Lean checks the operator laws and all three uses of the actual local proofs.

The adapter is supplied by the caller. Lean recognizes applications by definitional equality with an operation of that adapter. It can split equalities, joins on the left and meets on the right. It adds projections, injections and fixed-point equations for open and closed sets. Unrecognized terms can remain opaque. Only atom numbers, signed operator sequences and directed facts cross the local MCP boundary. A returned proof lists fact indices and the operators under which to apply them. Lean reconstructs each link and checks the complete proof in the original context without evaluating a model.

**Why the filter is safe for short proofs.** Ignore operators and draw a directed edge for every fact. If a proof uses an edge from x to y, its length is at least the distance to x from the start, plus one, plus the distance from y to the end. Drop edges whose lower bound exceeds the budget. Both distances can be truncated just above the budget. Lean's `Race.Native.certified_mask` proves preservation for every bounded path even with arbitrary lifting contexts. The proof uses local inequalities on distance labels. Lean checked the labels and masks for all 67 leaves. Mapping each task to its arc list is done in Python. The final Lean proof still uses the full original context.

Preserving possible paths does not force a search policy to find them. Removing distractors can change both the ranking and the number of competing states. The bound applies to path length. Search expansions are a different quantity. The two-frontier implementation checks that no returned path uses more premises than the expansions spent.

## What changed under the same budget

Each of the 13 longer statements must be fully proved. They split into 15 leaf goals, each allowed five alternating expansions. Each recurrent worker has 1,521 parameters and was trained on synthetic Lean-checked paths. All six ranker checkpoints, including the linear controls, stayed frozen. The two-state variant uses separate answer and latent updates in the style of TRM. All bounded variants use the same verified dominance pruning. No 27B model ran in this trial.

| Ranking policy | Full context / 13 | Filtered / 13 | Expansions, full → filtered | Candidates, full → filtered |
|---|---:|---:|---:|---:|
| Input order | 3 | 9 | 65 → 60 | 119 → 96 |
| Analytic area | 4 | 11 | 65 → 60 | 137 → 105 |
| Linear | 5 | 11 | 64 → 61 | 139 → 108 |
| Single state | 7 | 11 | 64 → 61 | 143 → 108 |
| Two states | 5 | 11 | 64 → 61 | 139 → 108 |

The main comparison gained four whole proofs and lost none. Filtering retained 78 of 123 directed fact occurrences across the 15 requests. I counted facts. I did not measure token savings, latency or total compute. Running the previous dispatcher separately with the full context and up to 256 expansions per leaf solved 13 of 13, spending 100 expansions in total. Five leaves used the saturation fallback. These are separate runs with different allowances.

**Protocol correction.** The first compilation rejected two of 31 distinct completed certificates. In `exchange` and `dual`, a closure operator on the order dual made Lean select the reversed order in the goal or in a premise. I fixed the order check and made the intended order explicit. Counting both affected statements as failures gives 6 versus 10 in the initial comparison. The corrected comparison gives 7 versus 11. The entire extracted task log and all numeric paths were unchanged. The replay checks the hashes of the initial statement and proof files by undoing only the explicit conversions. This was a post-readout correction and the original protocol had a certificate failure.

FSI-01 labels both comparisons **suggestive**. The examples were authored for this tool, include deliberate distractors and share one unsealed family. Their dependency structure prevents a reliable population estimate. Repeating this test on independently selected, unseen proof states is necessary to establish generalization.

## Mathlib and negative controls

Every policy completed the same **17 of 22** selected Mathlib statements. Lean matched all 22 restatements against their original types, including hypotheses. A transitive dependency check found three original declarations in the reconstructed proofs through supporting results. They were `closure_minimal`, `interior_maximal` and `sup_le_sup`. Excluding those leaves **14 of 22** with no detected reuse. The check follows declarations and bodies available in the pinned environment. This is a conservative development count, with no claim about training contamination or novelty.

The five open statements were `closure_union`, `interior_inter`, `interior_union_inter_interior_compl_left_subset`, `inf_sup_le` and `le_sup_inf`. They require structure that the current projection does not exploit, such as finite union preservation, complement laws or distributivity. An unsuccessful search in the abstract system cannot disprove a concrete theorem.

No policy proved any of the four false controls. Separate Lean proofs give counterexamples to all four universal claims. The guards also check bad premise indices, stale order, invalid operators, extra certificates, nonnumeric input and the dual-order bug. A positive control verifies that the dependency checker catches direct reuse.

The corrected panel has 39 statements, 67 leaf tasks and 31 distinct complete certificates for 30 statements. Distinct paths are shared across policies within a statement. All 31 compiled using only propext, Classical.choice and Quot.sound. The independently replayable standalone file includes the underlying mathematical results, the filter, the bridge and the checked proofs.
