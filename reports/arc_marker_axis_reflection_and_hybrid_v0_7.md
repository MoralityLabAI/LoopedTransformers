# Marker-boundary reflection and hybrid v0.7

## Verified outcome

Hybrid v0.7 accepts **8/90 selected ARC fit tasks**, up from 7/90, preserving all
prior accepted sources. Every accepted task passes every omitted-demonstration
fold. The new source is 2455, with four exact omitted-demo folds.

| Source | Module | Exact omitted-demo folds |
|---|---|---:|
| 2442 | Learned relational multiplicity | 3/3 |
| 2443 | Symbolic masked reflection | 2/2 |
| 2444 | Symbolic fixed-capacity counting | 3/3 |
| 2446 | Symbolic marker projection | 3/3 |
| 2452 | Learned periodic-group cell | 4/4 |
| 2453 | Learned affine-phase consistency | 3/3 |
| 2455 | Symbolic marker-boundary reflection | 4/4 |
| 2526 | Learned periodic-group cell | 3/3 |

Eighty-two of the 90 selected fit tasks remain unaccepted. These are adaptively
inspected training demonstrations, not pristine held-out evidence or an official
score. Full environment mastery remains unproved.

## New operation

Unlike masked reflection repair, this operation uses an explicit colored marker
line as a boundary, mirrors the adjacent foreground, consumes the marker, and
replaces the background with a learned fill color.

The program learns only:

    marker_color = 2
    fill_color = 3

All marker occurrences must form one contiguous straight row or column.
A singleton provisionally permits either orientation. Every other nonzero cell
is foreground, preserving its original color. Foreground must lie strictly on one
side of the marker line.

The half-cell reflection axis is inferred from that side:

    doubled_axis = 2 * marker_coordinate + foreground_side

The side is -1 for foreground above/left, +1 for below/right. Every reflected
cell must be in bounds, and every marker cell must be covered by reflected
foreground. Clipping, uncovered markers, a broken marker line, or foreground on
both sides refuses the candidate.

The output is initialized with the learned fill color, then receives original
and reflected foreground. No source identity, shape, ink color, orientation,
axis or observed coordinate is stored in learned program parameters.

| Demonstration | Inferred orientation | Doubled axis | Foreground side | Reflected writes |
|---|---|---:|---:|---:|
| 1 | Column | 9 | -1 | 5 |
| 2 | Row | 7 | +1 | 5 |
| 3 | Column | 7 | +1 | 3 |
| 4 | Row | 11 | -1 | 4 |

All 17 reflected writes have literal source-to-destination color traces.
The four demonstrations vary foreground color and boundary orientation.
The current frozen catalog refuses these same visible pairs.

The standalone teacher accepts 1/90 tasks. The remaining 89 comprise 29
unsupported shape changes and 60 tasks with no consistent program.

## Integration and verification

The grammar and 90-program search cap were committed before execution.
All consistent marker/fill programs are retained. Every retained program and
module family must produce and agree at inference; any refusal or disagreement
refuses the combined result. There is no answer-dependent fallback.

The existing periodic and stateful neural checkpoints are unchanged. Affine and
relational inference still share the same trained stateful runtime. This new
operator is symbolic: no new optimizer steps or claim of learned spatial program
discovery is made.

All **181 diagnostic regression tests passed**, including 12 operator tests and
seven integration tests. Coverage includes all four sides, singleton markers,
new shape extent and ink color, literal multicolor copies, background learning,
input immutability, geometry refusals, omitted-target isolation, incomplete
search refusal, all seven module families, runtime sharing, and cross-family
refusal/disagreement.

Full independent invocations reproduced the saved results exactly:

- Standalone result SHA-256:
  `b33d8e864411e602687d823075e47435a6386d524ef4e666f499319006359c15`.
- Hybrid v0.7 result SHA-256:
  `85e76ac80733a0140996be6d6f7b3a8795fb96d442f0fe9f3a9ea810a1ab346d`.

Commits:

- Operator registration `744512e`, implementation `f9116e5`, result `7ebb131`.
- Integration registration `7974fa5`, implementation/tests `aada919`,
  replayed result `337f956`.

Artifacts are in
`C:/projects/LoopedTransformers/tmp/candidate-c-v06-rollout`:

- `configs/arc_marker_axis_reflection_v0_1.json`
- `research_gym/scripts/arc_marker_axis_reflection_v0_1.py`
- `experiments/arc_marker_axis_reflection_v0_1/result.json`
- `configs/arc_hybrid_module_set_v0_7.json`
- `research_gym/scripts/arc_hybrid_module_set_v0_7.py`
- `experiments/arc_hybrid_module_set_v0_7/result.json`

Read-only reproduction from that worktree:

    C:/projects/LoopedTransformers/.venv/Scripts/python.exe -m research_gym.scripts.arc_marker_axis_reflection_v0_1 --verify
    C:/projects/LoopedTransformers/.venv/Scripts/python.exe -m research_gym.scripts.arc_hybrid_module_set_v0_7 --verify

Local interface:

    from pathlib import Path
    from research_gym.scripts.arc_hybrid_module_set_v0_7 import load

    module, _, _ = load(Path("configs/arc_hybrid_module_set_v0_7.json"))
    bundle = module.fit(demonstration_pairs)
    prediction, refusal_reason = module.predict(new_input_grid, bundle)

## Next missing capability and ongoing comparison

Source 2454 was also inspected but not implemented in this experiment. It
appears to require moving separated pieces into notches in an edge-anchored host
shape, recoloring the placed pieces and removing their original locations.

A possible next bounded search would translate each piece exactly once, forbid
host/other-piece overlap, cover all holes within the host bounding box, and
allow pieces to extend beyond that box while remaining inside the canvas.
Every consistent placement must be considered; differing completed grids should
refuse rather than selecting one by order. This placement grammar has **not yet
been registered or tested**. It is a different operation from the completed
marker-boundary teacher.

The frozen v0.3.1 comparison remains live on run 5, single_visit seed 263.
Actual supervisor PID 22248 and trainer PID 23076 were present at the final
read-only check; trainer CPU time advanced from 742.05 to 2092.28 seconds during
this turn. No files in its active isolated worktree were changed.

No official question input or held answer was accessed. No calibration or
grouped-holdout fitting or tuning was performed. The full mastery objective
remains active and unverified.
