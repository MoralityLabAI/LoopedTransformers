# Remaining ARC fit evidence after the interaction experiment

Date: 2026-09-08. Read-only inspection, not an experiment registration.
No new program was executed, fitted or trained for this note. It was recorded
while the frozen interaction aggregate/replay was running; that prerequisite
has since completed exactly in aggregate commit 9cbde06.

## Verified scope

The unchanged hybrid v0.8 result accepts 9 of the 90 selected, original,
nonaugmented fit REFUSE tasks; 81 remain unaccepted. This is the same
demonstration-only diagnostic population, not the official evaluation.

Input hashes checked before inspection:

- Fit source: e62922770d183921b3189c906f6067fda0ec49be0a41e46de9cef1dc52ce48ee.
- Frozen training baseline: c43fd6a87d3073eaf04b422c0ae3bffcad3fb83e865ac3aa57a92e931f127ccd.
- Frozen catalog: 65931e30a09c03c5305be69337c16aa8ee2032755692042ff6c757a052651e77.
- Hybrid v0.8 result: fbf7b85734b9f8c41f114f40184ad3b883bf7be6119a9b770f6adb88cd211f20.

The existing select_rows helper filters split=fit, nonaugmented, label=REFUSE,
baseline-failure intersection and unique canonical identity, then returns only
decoded visible demonstration pairs. No official parquet, question/test input,
held answer or calibration/grouped-holdout fitting/tuning was used.

The first 15 unaccepted tasks in source order were inspected for dimensions and
palettes. The first two, sources 2441 and 2457, were then read as demonstration
grids. No target was used to choose a model, threshold or checkpoint.

## Observed examples and uncertainties

Source 2441 has two 10x10 demonstrations. Each input contains two isolated
colored markers in rows 2 and 7 (zero-based), with differing colors and columns.
Each output draws a colored outline in the upper/lower halves and full colored
rows through the markers. The examples do not distinguish a fixed midpoint
partition from a nearest-marker-row partition because marker rows are identical
in both demonstrations. Any later grammar must disclose that ambiguity; an
unobserved query cannot be assumed to follow a chosen interpretation.

Source 2457 has three demonstrations:

| Input/output shape | Header | Separator | Observed filled suffix rows |
| --- | --- | --- | --- |
| 8x3 | 214 | 555 | 222, 111, 444, 222, 111, 444 |
| 10x4 | 3214 | 5555 | 3333, 2222, 1111, 4444, 3333, 2222, 1111, 4444 |
| 6x2 | 83 | 55 | 88, 33, 88, 33 |

All suffix cells are initially zero; the header and separator are preserved.
The observed sequence suggests cyclic broadcast from an input-conditioned code
strip. Every demonstrated suffix happens to contain exactly two cycles.
Filling available suffix space and explicitly writing two cycles are therefore
not distinguished by these examples alone.

The broader dimension inventory also contains large-to-small transformations
(for example, 29x29 -> 3x3 and 24x19 -> 17x9). More notch-placement training
cannot by itself supply those missing transformation families.

## Hypothesis backlog, not a result

After the current comparison has fully closed, a new registration could test a
data-conditioned cyclic-broadcast program. A useful bounded experiment would
separate structural parsing/addressing from the semantic wrap decision, preserve
all demonstration-consistent orientations/interpretations, and refuse ambiguous
predictions. Exact teacher execution and learned-gate execution should be
reported separately.

The existing frozen Runtime.compare accepts equal-length nonempty bit vectors
and compiles equality into five predicted transitions per bit. It is a possible
component for a phase/limit comparison. This note has not tested a phase loop,
a broadcast renderer, orientation fitting, any new grid, or ARC acceptance.
Do not manufacture duplicate observations just to reuse the unrelated periodic
histogram cell's minimum-two-observations rule.

A later registration would need explicit input grammar, bounds, synthetic
counterfactuals, own-state wrong-decision propagation checks, frozen checkpoint
provenance, full/omitted-demonstration evaluation on all 90 original tasks, and a
separate hybrid compatibility audit. No new module should be integrated merely
because it explains these three examples.

The proposed component reuses already-trained finite semantic gates. It would
not be neural discovery of the high-level program, proof that recurrence is
necessary, or implementation of the unavailable 256-bit codec. Broader
environment mastery remains a separate unmet requirement.

## Prerequisite completed; successor still untested

The registered aggregate and verify-aggregate commands completed exactly;
the matched result is committed as 9cbde06 and the interaction report is
finalized. A new registration must precede successor implementation, generation
or execution. Preserve all failed gates and leave official/protected evaluation
sealed.
