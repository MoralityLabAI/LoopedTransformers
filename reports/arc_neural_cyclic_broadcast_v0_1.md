# Cyclic broadcast with frozen learned phase gates v0.1

Status: complete, independently audited, and nominated for a separate compatibility audit. All nine frozen checkpoints and outcomes replayed exactly. Not integrated; strict environment mastery remains unproved.

## What this tests

The new family reads a nonzero code strip above a distinct separator and broadcasts its colors into an existing masked suffix. Exact supplied machinery handles parsing, orientation, bounds, address routing and rendering. A frozen 9,796-parameter finite-cell model supplies the wrap decision through 25 predicted transitions per row advance. Its actual phase selects the next color and feeds the next comparison.

The experiment reuses all nine checkpoints from the frozen multiplicity-transfer comparison (typed, state-masked and instruction-masked; seeds 307, 331 and 353). It performs no optimization or model selection. It is not an implementation of the unavailable June 2025 256-bit codec, new high-level program discovery, or evidence of full Intellect-3 mastery.

## Frozen protocol

Registration: configs/arc_neural_cyclic_broadcast_v0_1.json, commit b77ced9.
Compiler/generator and 21 unit tests: d150424. Preparation/evaluation runner: ab103d2. Corpus freeze: f9e1f14. Exact reference: 36403fb. Final matched comparison: 202d495.

The corpus has 640 positive cases (80 canonical bases across eight orientations), including 352 that require a wrap and 288 that do not. It also has 112 structural negatives, exhaustive 1,024 five-bit equality cases, 464 phase successors, two ambiguity fixtures and two forced-error interventions. All 640 positive grids are distinct; the 112 negatives contain 92 distinct grids. Duplicates remain in the fixed denominator. Rotated/reflected variants are correlated diagnostic examples, not independent held-out tasks.

Fitting retains all consistent orientation/extent programs. Both unrestricted suffix fill and exactly-two-cycles interpretations remain when demonstrations cannot distinguish them. A retained program refusing or disagreeing on a query makes the entire family refuse. Omitted demonstration outputs are scored only after prediction.

The exact reference and each checkpoint are evaluated on all 90 original nonaugmented fit REFUSE ARC tasks. Unsupported tasks remain in the denominator. No official question, protected answer, calibration or grouped-holdout tuning is authorized.

## Verified implementation behavior

The complete 353-test regression suite passed in 135.162 seconds before preparation. Seven additional artifact audits independently check saved identities, receipts, targets, every learned transition trace, actual output addresses, ARC folds and aggregate gates. Compiler unit tests use an explicitly labeled oracle symbol-table fixture; trained-checkpoint results below are separate measurements.

Tests establish:

- All eight orientation transforms and inverses follow the registered convention.
- Invalid inputs and all constructed negatives refuse before neural execution.
- A forced early wrap changes the actual next operand and written color.
- A missed wrap exposes phase 3 at width 3 and refuses without repair.
- Both extent and orientation ambiguities remain unresolved and cause query refusal.
- Changing an omitted target leaves its fitted rule, prediction and execution traces unchanged.
- Cached comparisons retain logical step counts; no unused final advance is executed.
- Preparation checks identities without predicting checkpoint symbols and preserves failures.


## Measured results

Every row below reports per-checkpoint counts, not pooled counts. All checkpoints have 9,796 parameters and used zero new optimizer steps.

| Checkpoints | Equality / 1,024 | Phase successors / 464 | Positive grids / 640 | Wrap-required grids / 352 | Fit ARC / 90 |
|---|---:|---:|---:|---:|---:|
| Typed, all three seeds | 1,024 | 464 | 640 | 352 | 1 |
| State-masked, seed 307 | 992 | 435 | 288 | 0 | 0 |
| State-masked, seeds 331 and 353 | 32 | 29 | 0 | 0 | 0 |
| Instruction-masked, all three seeds | 992 | 435 | 288 | 0 | 0 |

All nine correctly refused all 112 structural negatives. Every typed checkpoint preserved both ambiguity fixtures and passed both forced-state interventions. The exact reference and all three typed checkpoints accepted exactly source2457 under full demonstrations and every omitted-demo fold. It is absent from the existing nine-task hybrid, but has not yet been added to that hybrid.

The minimum typed wrap-required accuracy exceeded the best masked control by 100 percentage points (registered threshold: 5 points). High equality accuracy in four controls did not translate into wrapping: the 992/1,024 equality result misses precisely the rare equality decisions needed at cycle boundaries. Controls that pass all 288 non-wrap grids still fail all 352 wrap-required grids.

All ten registered gates passed. The defensible conclusion is that frozen learned finite-cell semantics can control this supplied cyclic-address program, including its actual subsequent operands and writes. The exact hand-written reference also succeeds; this comparison does not establish an advantage over symbolic execution or a different recurrence backend.

## Reproducibility receipts

- Registration SHA-256: b6eeb64009d159fe30a07d3baea16965b70c74c2518e39c349d0d1e01179219b.
- Preparation manifest SHA-256: df0844767c70c9db206252d0991a752d069e2894a4ade83a6b6ac03895e44b27.
- Exact reference SHA-256: 1c29d916cc20581001c2eb3ac9dfbe00f78cfcf67a46fdf6a846976eec20ded7.
- Matched result SHA-256: 13e4fd6d57b430454136f8df178cf9bd367758c8e48b61fa7f07ea8dc829299a.
- Every per-checkpoint result has a separate fresh-load replay receipt and atomic commit. The aggregate also replayed exactly.
- No experiment source or registration was edited after preparation. All masked failures are retained.

## Promotion and boundaries

Nomination required every registered typed-cell gate to pass, including exact local and positive execution, ambiguity preservation, forced-error propagation, teacher-equivalent ARC acceptance, new source2457 acceptance, and a five-percentage-point wrap-required advantage over the best masked control. Every checkpoint table and outcome must replay from a fresh load.

Passing nominates this family for a separately preregistered compatibility audit. The next step must preserve all nine existing hybrid accepts and existing learned tables, retain family-level ambiguity and refusal, and check source2457 without target-dependent fallback. No compatibility audit or integration has yet run. The preceding notch interaction experiment remains closed with failed promotion gates. The independent frozen v0.3.1 comparison is unchanged.

## Execution entry point

Use the project Python environment with -B:

    python -B -m research_gym.scripts.evaluate_arc_cyclic_broadcast_v0_1 prepare
    python -B -m research_gym.scripts.evaluate_arc_cyclic_broadcast_v0_1 verify-prepare
    python -B -m research_gym.scripts.evaluate_arc_cyclic_broadcast_v0_1 teacher
    python -B -m research_gym.scripts.evaluate_arc_cyclic_broadcast_v0_1 run --policy typed_cell --seed 307
    python -B -m research_gym.scripts.evaluate_arc_cyclic_broadcast_v0_1 verify-run --policy typed_cell --seed 307

These commands document the completed protocol, not instructions to overwrite its artifacts. All nine runs, fresh-load replays, aggregation and case-level audits are complete. Continue through a new preregistered compatibility audit; never overwrite or regenerate these completed artifacts.
