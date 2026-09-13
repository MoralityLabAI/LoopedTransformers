# The unchanged strict mastery gate is infeasible

2026-09-12. This is an environment-feasibility result, not model progress or completion of the user's objective.

## Verified result

The new audit constructed and directly checked short impossibility certificates for **77 of the 143 registered held-out Futoshiki rows**. The official pinned verifier requires all their constraints simultaneously. Consequently no ordinary valid integer grid can obtain reward 1 on these rows, and no model or solver can meet the current every-row-perfect contract on this dataset/verifier pair.

The resulting Futoshiki reward upper bound is **66/143 = 46.15%** even if every row without a certificate were solved. This is an upper bound, not a achieved model score. The other 66 rows are unclassified by this incomplete method. The older audit's stronger claim of 113 impossible rows was not assumed or independently reproduced here.

## A one-edge certificate

Official zero-based source index **6531**, a 4×4 puzzle (coordinates below are one-based):

- The verifier enforces the given `r2c4 = 4`.
- It also enforces `r2c4 < r3c4`.
- Its row/column check requires every value to be in `{1,2,3,4}`.

Thus `r3c4 > 4` and `r3c4 <= 4` are required simultaneously. No training regime can resolve that contradiction. This witness uses the verifier's actual handling of givens, not a more restrictive idealized puzzle parser. The publicly printed inequalities were checked against the scoring metadata.

## Evidence and verification boundary

- [Machine-checkable certificates](certificates.json): all witness paths, enforced fixed values, grid bounds, scoring constraints, and source indices.
- [Audit and independent witness checker](audit.py): bound propagation finds candidate witnesses; a separate direct edge/arithmetic check validates them without using the existing CSP solver.
- [Six passing tests](test_audit.py): fixed-value contradiction, domain-bound contradiction, cycle, invalid-certificate rejection, actual verifier grid-line parsing, and exhaustive small-domain soundness checks over all 64 directed-edge subsets on three vertices.
- Pinned parquet SHA-256: `91be0da16cec15ef67c6ec7e4de1371811344507df15d8a412077ce95dc39f41`.
- Pinned verifier SHA-256: `bce9bbc67cbdbc085c6d05eb6c7d555d334d618a5ec3ce590d77fdf20a9b2f77`.
- The Futoshiki split was independently reconstructed from the registered question hashes and checked against the prior 143-row evaluation membership. No ARC questions were selected or emitted. Stored answers and reference responses were not used.
- Audit execution: 0.844 seconds, zero model/policy evaluations, zero optimizer steps, zero cloud spending. This did not run the complete official verifier against new candidate answers: impossibility follows from its inspected, hash-pinned necessary conditions and the independently checked finite certificates.

## Correction to the progress interpretation

The recovered v0.7 mastery audit reports 28/29 coverage **under disclosed anomaly-adjusted and post-failure remediation rules**. It is not evidence that 28 tasks meet the original strict pristine-heldout contract. The source receipts for failed raw official gates remain failures; correcting or excluding bad rows changes the evaluation contract.

The latest numbered ARC training receipt inspected in this turn, iteration 149, reports **178 correct training rows**. It is not an ARC held-out score. Neither this feasibility result nor the successful synthetic cell experiments establishes learned full-environment mastery.

## Required decision

The original objective and official scoring gate remain unchanged and unachieved. A repaired-benchmark or separately reported valid-row objective requires explicit user authorization. Such a track should retain the raw official scores, predeclare the repair policy, use independent validation for exposed families, and preserve ARC's sealed held-out boundary. This audit does not authorize a corrected denominator, verifier edit, model-training campaign, or benchmark relabeling.

Continuing to claim progress toward *perfect raw reward on the unchanged infeasible gate* would misrepresent what further training can accomplish. The next decision is whether to adopt an explicitly repaired research target while retaining the original score as a historical diagnostic. No goal-complete or goal-blocked status was set in this first verification turn.
