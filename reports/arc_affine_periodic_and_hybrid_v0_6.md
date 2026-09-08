# Affine-periodic repair and shared-cell hybrid v0.6

Verified closeout: 2026-09-08.

## Outcome

Hybrid v0.6 now accepts **7/90 selected ARC fit tasks**, up from 6/90, with no
previous accepted task lost. All seven pass every omitted-demonstration fold.

| Source | Module | Exact omitted-demo folds |
|---|---|---:|
| 2442 | Learned relational shape multiplicity | 3/3 |
| 2443 | Symbolic masked reflection | 2/2 |
| 2444 | Symbolic fixed-capacity counting | 3/3 |
| 2446 | Symbolic marker projection | 3/3 |
| 2452 | Learned periodic-group cell | 4/4 |
| 2453 | Learned affine-phase consistency | 3/3 |
| 2526 | Learned periodic-group cell | 3/3 |

The affine module shares the **same frozen 9,796-parameter stateful cell and
runtime object** already used for shape comparisons. It adds no trained model,
optimizer steps, symbolic affine fallback or corrected neural predictions.

Eighty-three of the selected 90 tasks remain unaccepted. These are adaptively
inspected fit demonstrations, not pristine held-out evidence, an official score
or proof of mastery of the full environment.

## Missing representation and new teacher

Source 2453 contains sparse diagonal color bands. The older periodic grammar
groups observations by two-dimensional tile residues and requires two known
observations per residue. The newly registered grammar instead groups by:

    phase = (a * row + b * column) modulo period

It searches four fixed directions: (1,0), (0,1), (1,1), (1,-1), and periods 1..15.
Every phase must have a known observation, with at least two known cells total.
The group colors must agree; masked cells copy their phase's first observed
color. Known cells are preserved.

Allowing one observation per phase is an explicit new assumption in this
restricted grammar, not a relaxation of the earlier frozen experiment.
Candidate periods must agree on the entire completed grid. Multiple surviving
mask/direction programs must also agree at query time.

For source 2453, every fold learns only mask color zero and direction (1,1).
Period three is inferred independently from each input. The program does not
save period, cycle colors, source identity or target grids.

| Demonstration | Observations per phase | Filled cells |
|---|---|---:|
| 1 | 1,2,3 | 43 |
| 2 | 4,3,5 | 37 |
| 3 | 4,5,6 | 34 |

All 114 writes have supporting phase observations in the saved traces.
The current frozen full catalog refuses these same visible demonstrations.
The standalone oracle accepts 1/90; its other refusals are 29 unsupported shape
changes and 60 tasks with no consistent program.

## Neural comparison and causal checks

The exact oracle and all nine frozen neural checkpoints were evaluated without
training or intermediate tuning. Each result was fully replayed and committed.
All three typed checkpoints match the oracle's accepted source and all three
omitted-demo folds; none of the six masked controls accepts an ARC task.

For a phase with multiple observations, the neural path compares four-bit color
operands using the existing prediction-driven equality compiler. It then
accumulates the predicted agreement bits with predicted AND transitions.
A one-observation phase requires no comparison.

Phase arithmetic, support counting, operand extraction, iteration order,
first-observation routing and grid writes remain exact. Cached symbols are literal
model predictions, not teacher-filled truth-table entries. This is compiled
semantic transfer, not learned program discovery or a Transformer forward pass
at every grid write.

All typed checkpoints pass the 1,130 registered primitive cases exactly.
Injected wrong writes enter actual state and change the final agreement result.
Tests also demonstrate that deliberately wrong neural agreement can accept
contradictory observations; the runtime does not silently correct it.

## Why a control's 97.3% primitive accuracy is misleading

A separate post-hoc confusion audit found 40 agreeing and 1,090 disagreeing
sequences in the exhaustive/long-sequence primitive set. The audit changes no
registered gates, models or inference rules.

| Frozen checkpoints | True positive | True negative | False positive | False negative |
|---|---:|---:|---:|---:|
| Each typed seed | 40 | 1090 | 0 | 0 |
| State-masked 307; each instruction-masked seed | 10 | 1090 | 0 | 30 |
| State-masked 331,353 | 40 | 0 | 1090 | 0 |

The 97.35% controls accept the ten structurally valid single-observation cases
but reject every agreeing multi-observation case. Their high aggregate accuracy
therefore does not demonstrate a usable consistency verifier. The opposite
controls accept every sequence and score only 3.54%. All masked controls fail
the ARC task. The registered perfect-primitive and complete-task gates avoided
mistaking this imbalance for success.

The reproducible case definition, frozen-table provenance and per-seed counts
are saved in `experiments/arc_affine_periodic_v0_1/primitive_confusion_audit.json`.

## Integration and verification

Hybrid v0.6 extends unchanged v0.5, preserving its six prior fits and adding 2453.
Both relational and affine modules use the same stateful runtime instance.
Every retained family must produce and agree; any refusal or cross-family
disagreement refuses the overall result.

All **162 diagnostic regression tests passed**. Tests cover sparse and single
phase support, unseen synthetic periods, anti-diagonal direction, literal
copies, ambiguous periods, missing masks, support and search limits, cache-aware
budgets, omitted-target isolation, injected errors, all six module families,
shared-runtime identity and absence of an oracle fallback.

The complete ten-run affine aggregate SHA-256 is:

`ef5b967d508a46f26df5aed16ce341fd2676753d122af0353b278ed9099ca93e`

The fully replayed hybrid v0.6 result SHA-256 is:

`3e80f8a1814c7e1f8053f481594e17103bdd19c9844227736a93997c9e64e672`

Affine registration `11a3503`, implementation `117f1f4`, oracle `51025eb`,
typed results `8d3694c`, `39e4a35`, `73d7026`; all ten runs aggregated in
`5178c01`. Integration registration `c056760`, implementation/tests `9d802c1`,
replayed result `b5adfaf`.

Read-only reproduction from
`C:/projects/LoopedTransformers/tmp/candidate-c-v06-rollout`:

    C:/projects/LoopedTransformers/.venv/Scripts/python.exe -m research_gym.scripts.arc_affine_periodic_v0_1 --policy typed_cell --seed 307 --verify
    C:/projects/LoopedTransformers/.venv/Scripts/python.exe -m research_gym.scripts.arc_affine_periodic_v0_1 --aggregate --verify
    C:/projects/LoopedTransformers/.venv/Scripts/python.exe -m research_gym.scripts.arc_hybrid_module_set_v0_6 --verify

Individual verify commands rerun computation, excluding elapsed-time and memory
measurements from equality comparison. Aggregate verification checks the frozen
result artifacts. No runtime-speed comparison is claimed across the interruption.

Local interface:

    from pathlib import Path
    from research_gym.scripts.arc_hybrid_module_set_v0_6 import load

    module, _, _ = load(Path("configs/arc_hybrid_module_set_v0_6.json"))
    bundle = module.fit(demonstration_pairs)
    prediction, refusal_reason = module.predict(new_input_grid, bundle)

## Interruption recovery and ongoing frozen comparison

The interrupted affine batch left instruction-masked seed 331 saved but
uncommitted. Its full rerun matched before commit `792170f`. Only missing seed
353 was then executed, replayed and committed (`c425d45`), followed by aggregate
verification. No completed result was overwritten.

The independent nine-run v0.3.1 training comparison was also stopped. Elevated
process inspection found no matching live trainer or supervisor. Runs 1..4 were
revalidated. Run 5 had only empty stdout and a 334-byte warning log: no checkpoint,
metrics, deterministic metrics or completion receipt.

Both logs were preserved byte-for-byte in a committed archive on the isolated
phase-five branch (`43808fa`). They were moved, not deleted, and remain
recoverable under:

`experiments/intellect3_reasoning_shaper_v0_3_1/interrupted_attempts/single_visit_seed263_attempt1_20260908/`

The 378-entry source/config/input snapshot still matches
`ca172646109da93720453f12833140eaf8d9db774ca4e80d5224f6ab6f81b695`.
Seven supervisor tests and the unchanged queue preflight passed.
Because run 5 had no resumable checkpoint, that incomplete attempt restarted
from its registered seed; the four completed runs were not repeated.

The unchanged supervisor was relaunched in the isolated worktree. Its log
confirms run 5, single_visit seed 263, followed by the remaining frozen queue.
At the latest check actual supervisor PID **22248** and trainer PID **23076**
were live; trainer CPU time had reached 325.23 seconds.

Current supervisor log directory:

`C:/projects/LoopedTransformers/tmp/phase5-frozen-closeout/tmp/phase5-resume-20260908-9a0235518dd84358a325851c8460593a/`

The cause of interruption is unknown. No source, configuration, dataset, seed,
epoch count, optimizer or validation rule was changed to recover the queue.

## Remaining claim boundary

This adds one fit-pattern capability using an existing trained cell. It does not
show superiority over exact logic or another neural backend; the oracle already
solves the registered pattern. All local state transitions were supervised in the
earlier finite task, while program structure is supplied by the compiler.

No official question input or held answer was accessed, and no calibration or
grouped-holdout fitting or tuning was performed. Full environment mastery remains
unverified; the seven-task hybrid and the historical symbolic benchmark result
must not be substituted for that objective.
