# Fit-only inspection for multi-panel Boolean composition

Date: 2026-09-08. Read-only evidence inspection; no new candidate program, model score or experiment corpus was executed for this note.

The verified v0.9 hybrid accepts 10 of the fixed 90 original nonaugmented fit REFUSE ARC tasks. Its completed result and replay leave 80 unaccepted tasks. The previous goal turn was progress: it committed an exactly replayed integration with no lost accepts.

The strict mastery report requires public-question-only evaluation, every held-out official reward equal to one, all 29 task families, and no unsafe/unparseable outputs. The historical v0.7 audit identifies ARC as its unresolved development task, but its 28/29 count includes disclosed post-failure remediation and source defects. It does not prove the current strict full-environment objective. The 78-row ARC evaluation remains sealed.

## Permitted inspection

Used the existing select_rows filter on the pinned reasoning-shaper source and training-baseline failures. Inspected dimensions of the first 15 remaining canonical tasks in source order:

2441, 2462, 2466, 2468, 2469, 2470, 2472, 2474, 2476, 2477, 2478, 2479, 2482, 2485, and the canonical task with source identities 2487/2524.

Read only the visible demonstration grids for source2469 (small expansion) and sources2487/2524 (side-by-side panels). No official question/test input, held answer, calibration or grouped-holdout input was inspected.

Source hashes remain those of the frozen visible-composition registration: fit source e62922770d183921b3189c906f6067fda0ec49be0a41e46de9cef1dc52ce48ee; baseline c43fd6a87d3073eaf04b422c0ae3bffcad3fb83e865ac3aa57a92e931f127ccd; catalog 65931e30a09c03c5305be69337c16aa8ee2032755692042ff6c757a052651e77.

## Observations, not program-evaluation results

Source2469 has 2x2, 2x3 and 3x3 inputs, with outputs two rows and two columns larger. The visible pattern preserves the input center, copies its edge values outward, and leaves the four new corners zero. No implementation for that family is selected here.

The canonical task with identities2487/2524 has five 3x6 inputs and 3x3 outputs. The two 3x3 input panels use foreground colors4 and3 against zero. The outputs use6 against zero. Visually, the output foreground occupies the union of the panels' nonzero positions, including overlapping positions. These two source identities represent one canonical diagnostic task, not two independent successes.

This suggests testing AND/OR/XOR folds over input occupancy planes, with output colors induced only from supplied fitting demonstrations. The visible two-panel examples do not establish arbitrary-panel semantics. Any three-or-more-panel experiment must be described as a constructed generalization diagnostic, not evidence directly furnished by this ARC task.

## Proposed experimental direction

A bounded compositor can perform shape change while sharing the existing finite-cell primitives. For each output pixel, set the requested mode through a predicted transition, write the first input bit through a predicted transition, then repeatedly write the next panel bit and combine with the actual accumulated state. This gives 2N learned transitions for N panels and makes earlier predicted errors affect subsequent learned operations.

Exact supplied machinery still parses panels, extracts zero/nonzero occupancy, schedules operations, routes states and renders colors. The model does not discover the high-level program. Competing demonstration-consistent AND/OR/XOR programs and color mappings must remain; an OR/XOR ambiguity on disjoint fitting panels must refuse an overlapping query.

A new registration must fix the compiler grammar, all nine frozen checkpoints, corpus construction, counterfactual state interventions, reference comparisons, denominators and nomination gates before implementation. No integration is authorized merely by this inspection. Preserve the verified ten-task v0.9 hybrid and the separate frozen training queue.
