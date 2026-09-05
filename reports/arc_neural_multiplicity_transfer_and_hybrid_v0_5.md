# Frozen neural relational transfer and hybrid v0.5

## Outcome

A previously trained **9,796-parameter Transformer cell** transferred from its
finite synthetic register task into compiled shape-comparison and repeated-match
programs. All three typed checkpoints passed the registered transfer gates.
Neither masked-control policy retained the ARC relational task in any seed.

The verified cell is now integrated into hybrid v0.5, replacing symbolic
multiplicity execution without a symbolic fallback. The hybrid preserves all
**6/90 selected ARC fit tasks** and every omitted-demonstration fold for those
six. There are no newly covered tasks in this step: the progress is replacing
one symbolic semantic path with verified trained-cell execution.

| Policy | Seeds | Equality cases exact | Whole relation cases exact | Accepted ARC fit tasks |
|---|---|---:|---:|---:|
| Typed cell | 307,331,353 | 100% each | 100% each | 1/90 each: source 2442 |
| State masked | 307,331,353 | 50% each | 40%,35%,35% | 0/90 each |
| Instruction masked | 307,331,353 | 50% each | 40% each | 0/90 each |

Each run evaluated 120 equality cases and 40 relation cases, then the same 90
permitted ARC tasks. Source 2442 passed all three omitted-demo folds in every
typed run. All nine runs and their aggregate were separately replayed and
committed; none was tuned, skipped, retrained or selected by its result.

## What actually executes

The cell had already learned all 576 local combinations of finite state,
instruction and operand in v0.6. This experiment loaded every frozen checkpoint
and predicted those 576 symbols once. Execution uses those literal predictions
as a cached finite table. It does not invoke a Transformer forward pass for
every grid bit and does not replace incorrect entries with a teacher table.

Exact code extracts four-connected monochrome components, normalizes their
shapes, and optionally canonicalizes rotations/reflections. Every canonical
shape becomes a 900-bit occupancy vector on a 30x30 plane, with four additional
input-color bits for color-sensitive policies.

Equality compiles to five predicted state transitions per bit:

1. Save the actual left accumulator and write the second operand to right.
2. Apply route_right with the first operand, predicting XOR into left.
3. Invert left to predict bit equality.
4. Write the saved accumulator to right.
5. Combine under AND, predicting the new equality accumulator.

Every bit executes; there is no early-exit correctness shortcut. For each
object, the compiler compares all other objects and folds their predicted
equality bits using predicted OR transitions. The final predicted accumulator
selects unique or repeated. Exact code then applies the class-to-color mapping
learned from the supplied demonstrations.

There is no exact shape grouping, exact Boolean reduction, or symbolic class
repair in this semantic path. Exact normalization, bit extraction, register
initialization, legal addressing, saved-state routing, iteration order and color
writes remain substantial runtime responsibilities.

The canonical source-2442 trace uses **27,012 logical semantic transitions per
demonstration**: six directed 900-bit comparisons and their repeated-match
accumulations. Color-sensitive policies use 27,132. Operand and feature caches
reuse only predictions computed from immutable inputs under one fixed table;
logical execution budgets still apply.

## Causal checks and uncertainty

On identical all-zero 900-bit operands, flipping the second predicted bit
enters actual state and changes final equality from 1 to 0 after 4,500
transitions. On three zero match bits, flipping the first predicted write changes
the repeated-class result from 0 to 1. Every typed seed passes both probes.

Tests also substitute a deliberately wrong transition table. It produces wrong
grid colors and changes program induction; the runtime does not silently repair
it. Tests make symbolic grouping, symbolic multiplicity execution and oracle
transition calls raise errors while the neural grid path runs successfully.

Four shape policies remain consistent on source 2442: translation or dihedral
equivalence, each with or without input color. The new module preserves those
alternatives and refuses if they disagree on a query. Neural execution does not
resolve uncertainty unsupported by demonstrations.

## Hybrid ownership after replacement

| Component | Current semantic implementation | Accepted fit sources |
|---|---|---|
| Periodic repair | Frozen learned periodic-group cell plus exact search/control | 2452,2526 |
| Shape multiplicity | Frozen learned stateful cell plus exact compilation/control | 2442 |
| Masked reflection | Symbolic teacher | 2443 |
| Fixed-capacity counting | Symbolic teacher | 2444 |
| Marker projection | Symbolic teacher | 2446 |

The relational checkpoint is typed seed 307, the first preregistered typed seed.
All three typed seeds passed; there was no best-performance choice.

Hybrid v0.5 loads v0.4 for artifact validation, removes its symbolic multiplicity
wrapper, and uses the v0.3 predecessor for the other families. Multiplicity
fitting derives its class-color maps from neural-predicted classes. Every retained
family must produce and agree; old-family refusal cannot be overridden.

## Verification and artifacts

All **142 diagnostic regression tests passed**, including 12 neural-transfer
tests and seven neural-integration tests. Tests cover all local destination
writes against an independent reference, exhaustive equality up to four bits,
long-vector endpoint mismatches, literal saved-state traces, OR accumulation,
wrong-prediction propagation, omission isolation, policy ambiguity, structural
refusals, cache-aware execution budgets, artifact guards and the absence of a
symbolic fallback.

The frozen nine-run aggregate SHA-256 is:

`e321ab7678d03cb9689d1aac881fa848ec27b9ab590dc9556436ee57d6705128`

The hybrid v0.5 result SHA-256 is:

`10701cea6fb0ec798be4c98ea5932b1ed0a09430553686a60b206f33b1d11b17`

The relational prediction-table SHA-256 is identical in all three typed runs:

`a2790d7f270ebd547628014e0d1003295b85963c281a6d2a3c6977fa6ed846f1`

Each transfer process used less than 222 MB peak RSS. Measured inside-run elapsed
time was approximately 1.46-1.79 seconds, excluding Python process startup.
These are **transfer/inference measurements, not new training measurements**.
Every run performed zero optimizer steps.

Commits:

- Transfer registration `a67cd10`; implementation/tests `d85f770`.
- Typed results `a8d1ad5`, `e5f2995`, `f601d58`.
- State-masked results `112f109`, `53fe4d2`, `f8e1223`.
- Instruction-masked results `4fc2180`, `b304653`, `4e628ae`.
- Nine-run aggregate `4bdabe9`.
- Hybrid registration `16b1c76`; implementation/tests `1608ae7`;
  replayed result `270f555`.

Artifacts in `C:/projects/LoopedTransformers/tmp/candidate-c-v06-rollout`:

- `configs/arc_neural_multiplicity_transfer_v0_1.json`
- `research_gym/scripts/arc_neural_multiplicity_transfer_v0_1.py`
- `experiments/arc_neural_multiplicity_transfer_v0_1/`
- `configs/arc_hybrid_module_set_v0_5.json`
- `research_gym/scripts/arc_hybrid_module_set_v0_5.py`
- `experiments/arc_hybrid_module_set_v0_5/result.json`

Read-only reproduction from that worktree:

    C:/projects/LoopedTransformers/.venv/Scripts/python.exe -m research_gym.scripts.arc_neural_multiplicity_transfer_v0_1 --policy typed_cell --seed 307 --verify
    C:/projects/LoopedTransformers/.venv/Scripts/python.exe -m research_gym.scripts.arc_neural_multiplicity_transfer_v0_1 --aggregate --verify
    C:/projects/LoopedTransformers/.venv/Scripts/python.exe -m research_gym.scripts.arc_hybrid_module_set_v0_5 --verify

The first command can be repeated for every registered policy/seed. Aggregate
verification checks the nine committed artifacts; the individual verify command
reexecutes the checkpoint and compiled programs, comparing all deterministic
fields. Only elapsed-time and memory measurements are excluded from replay
equality.

Local hybrid interface:

    from pathlib import Path
    from research_gym.scripts.arc_hybrid_module_set_v0_5 import load

    module, _, _ = load(Path("configs/arc_hybrid_module_set_v0_5.json"))
    bundle = module.fit(demonstration_pairs)
    prediction, refusal_reason = module.predict(new_input_grid, bundle)

## Claim limits and remaining goal

This supports the narrow claim that a trained finite semantic cell can be reused
in a compiled relational ARC program, with state and instruction visibility
causally important. It does not establish superiority over exact logic, an MLP
or another backend. The symbolic teacher already performs this task exactly.

All local transitions were exhaustively supervised previously. Longer execution
here composes those known local cases; it is not evidence of newly discovered
programs or a broadly general reasoning algorithm. The six-task hybrid includes
three symbolic families and exact control around both neural cells.

The 90-task set contains adaptively inspected fit demonstrations. No official
question input, held answer, calibration row or grouped-holdout tuning was used.
Eighty-four selected tasks remain unaccepted. Neither official benchmark success
nor mastery of all 29 environment task types has been demonstrated.

The independent frozen v0.3.1 comparison remains on run 5, single_visit seed 263.
At the last read-only check supervisor PID 26192 and trainer PID 25508 were live;
trainer CPU time advanced from 6460.91 to 8474.83 seconds during this turn.
No changes were made in its active isolated checkout.
