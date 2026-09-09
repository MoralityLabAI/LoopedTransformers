# Neural multi-panel fold v0.1 — implementation checkpoint

Status: preregistered compiler implemented and tested. Experimental corpus preparation, exact-teacher evaluation, trained-checkpoint scoring and any hybrid integration remain pending.

## Purpose and scope

This family addresses size-changing panel composition rather than another same-size fill rule. It splits a canonical grid into N equal side-by-side panels, converts input occupancy to bits, folds them with a requested AND/OR/XOR operation, and emits a smaller grid using an induced two-color mapping.

Every mode setting, initial write, later write and accumulation uses a predicted finite-cell transition. Actual predicted state feeds the next transition. Exact supplied machinery handles geometry, occupancy extraction, scheduling, state routing and rendering. This is not neural discovery of the high-level program or a new training result.

Fit-only inspection of the canonical task with aliases2487/2524 suggested two-panel union. Those aliases count as one canonical task. Three-or-more-panel behavior is a constructed diagnostic hypothesis, not established by that task's demonstrations. Source2469 edge-expansion examples were also inspected but no padding family is implemented here.

## Fixed experiment

Registration: configs/arc_neural_panel_fold_v0_1.json, commit e0e26e9.
Inspection note: docs/arc_panel_fit_inspection_2026_09_08.md, commit6f88a76.
Compiler and unit tests: b208e83.

- Panel counts: 2, 3, 4, 5 and 8.
- Operators: AND, OR and XOR; eight orientations; 120 candidate program specifications.
- Fitting uses actual neural classes to induce both output colors. Conflicting or incomplete mappings refuse.
- Every consistent program remains. A retained-program refusal or disagreement refuses the family.
- Exactly 2N predicted transitions per output pixel; maximum1,800 per program and216,000 across all120 candidates.
- All nine frozen 9,796-parameter checkpoints from the multiplicity transfer experiment are registered. No new optimizer steps or seed selection.
- Planned evidence:948 local folds,1,200 conditioned positive grids,40 conditioned structural negatives, ambiguity and causal-error probes, and all90 original fit REFUSE ARC tasks.
- All model outcomes must replay from fresh checkpoint loads. No post-preparation tuning, regeneration or filtering.

## Verified compiler behavior

All15 new compiler tests passed, including all948 fold/trace cases using an explicitly labeled oracle symbol-table fixture. These are implementation checks, not trained-checkpoint scores.

A forced first write in a three-panel OR fold changes the actual accumulator, persists through both subsequent combines, and changes the emitted color. A forced mode change from AND to OR changes actual mode state and the final color without requested-mode correction. Invalid predictions refuse and preserve a partial diagnostic trace without returning partial output.

Tests also cover orientation inverses, shape reduction, all panel counts, induced-color completeness, budget enforcement under caching, missing/invalid inputs, forbidden teacher calls, and omitted-target isolation. Disjoint fitting panels retain both OR and XOR; an overlapping query refuses by disagreement.

The related compiler/runtime/v0.9-hybrid suite passed all65 tests in5.146 seconds. Existing frozen source files, checkpoints, tables and the verified10/90 v0.9 candidate were not changed.

## Required next steps

1. Implement an independent registered corpus/reference generator and evaluator. Do not use the tested fold as its target oracle.
2. Test and commit those sources; freeze the full corpus, references, fixtures, source hashes and all checkpoint identities before model scoring.
3. Evaluate the exact teacher once, then all nine checkpoints in registered order, preserving failures and committing each result/replay.
4. Independently audit state traces, counts and nomination gates. Any integration requires a separate compatibility registration preserving all ten v0.9 accepts.

The full Intellect-3-logic goal remains active and unproved. No official question, protected answer, calibration or grouped-holdout tuning was accessed. The independent frozen v0.3.1 queue and unrelated semantic_repair_v1 work remain outside this change.
