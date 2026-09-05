# Marker projection and the integrated ARC module set

Completed 2026-09-04 in the isolated `codex/candidate-c-v06-rollout` worktree.

## Outcome

The unified hybrid system now exactly fits **3/90 selected ARC training tasks**,
and each of those three passes every omitted-demonstration fold. The previous
periodic component covered two; the new marker learner adds one.

| Task source | Retained module | Exact omitted-demo folds |
|---|---|---:|
| 2446 | Marker projection program induction | 3/3 |
| 2452 | Learned periodic-group cell | 4/4 |
| 2526 | Learned periodic-group cell | 3/3 |

All 90 tasks remain in the denominator. These are previously inspected fit
demonstrations, not official held questions. There is no official benchmark-score
change or all-29-task mastery claim.

The system is **hybrid**: periodic group decisions come from trained Transformer
weights; marker instructions and their execution are symbolic. No new neural
weights were trained during this integration.

## New learned marker program

The registered grammar maps at most four colors to keep, row, column or both
directions, then assigns an execution order to non-keep colors. Original marker
addresses are captured before execution; generated pixels never become new
markers. Later writes determine crossing colors.

All consistent programs are retained. For source 2446, 225 candidates were
checked and two survive:

- Color 1 projects its rows.
- Color 2 projects its columns.
- Color 3 projects its rows.
- Color 2 executes before colors 1 and 3.
- Orders (2,1,3) and (2,3,1) remain consistent with the demonstrations.

No source ID, target grid, dimensions or marker coordinates are stored in these
program parameters. The input supplies addresses at execution time.

Both surviving orders predict every supplied and omitted demonstration exactly.
Their relative row-color priority is unresolved. If a future input puts colors
1 and 3 on the same projected row and the orders disagree, the system refuses;
it does not arbitrarily select one.

The frozen current catalog was also asked to synthesize from the same permitted
visible pairs. It refused with "ARC visible demonstrations are outside the
current DSL". Thus this is new visible-pattern coverage relative to that catalog,
unlike the previously recovered periodic source 2526 which an existing primitive
already reproduced.

The marker-only experiment accepts 1/90 tasks. Its other failures are preserved:
36 marker-count failures, 29 shape changes, 15 nonisolated-marker cases, five
unexpressible programs, two new-output-color cases and two excessive union-color
cases. The four-color grammar has 2,712 candidates, within its frozen 6,144-attempt
budget. Budget exhaustion refuses rather than treating an incomplete set of
hypotheses as a valid consensus.

## Unified fit/predict contract

The interface fits both modules from the supplied demonstrations:

1. Retain every mask color whose literal learned periodic execution fits all
   demonstrations.
2. Retain the complete consistent marker-program set.
3. On a new input, require every retained mask and module to produce a prediction.
4. Return a grid only when all those predictions agree; otherwise refuse.

This is not a learned neural module selector. Demonstration consistency selects
the eligible module set, and conservative agreement determines whether to answer.
New-input targets are not passed to fitting, execution, cache lookup or selection.

The periodic component reloads the first preregistered Transformer checkpoint,
seed 401, without selecting a seed based on observed performance. Its frozen
config/source/weights hashes are checked, and the weights reproduce the previously
verified 59,049-entry prediction table before evaluation. No teacher labels replace
neural outputs. Input-only periodic caching stores immutable grids keyed solely
by original input cells and mask color.

Local Python usage, from the research worktree:

    from pathlib import Path
    from research_gym.scripts.arc_hybrid_module_set_v0_1 import load

    module, _, _ = load(Path("configs/arc_hybrid_module_set_v0_1.json"))
    bundle = module.fit(demonstration_pairs)
    prediction, refusal_reason = module.predict(new_input_grid, bundle)

Each demonstration pair is a dictionary with nested integer-grid `input` and
`output` fields. This is a local research interface with frozen workspace
dependencies, not yet a portable deployment package.

## Verification and artifacts

All **63 combined regression tests** passed. Ten new marker tests cover learned
directions and priorities, uncertainty on unseen crossings, original-address
semantics, literal write order, omitted-target isolation, budget exhaustion,
unknown colors, input immutability and grammar bounds. Seven integration tests
cover both module families, cross-family disagreement, any-hypothesis refusal,
cache immutability, omitted-pair isolation and empty-fit refusal.

Both full experiments reproduced their complete saved JSON results:

- Marker result SHA-256:
  `477ddeff5577f65bbf34255b32b78006f5f8994a781f5804db89580aff0b2b6c`.
- Integrated result SHA-256:
  `284d8c1a10375d140d4656cee9ca8c1468003e28edee4c265ba8c42abdb67f73`.

Full reruns check determinism of the same implementations. Synthetic tests
separately exercise known answers and deliberately ambiguous cases; neither form
of verification proves unseen-task generalization.

Commits:

- Marker registration: 658606e; implementation: 36e5b04; result: 40a6b4e.
- Integration registration: cab9364; implementation: 77e6f83; result: 8cced18.

Artifacts:

- `configs/arc_marker_projection_v0_1.json`
- `research_gym/scripts/arc_marker_projection_v0_1.py`
- `experiments/arc_marker_projection_v0_1/result.json`
- `configs/arc_hybrid_module_set_v0_1.json`
- `research_gym/scripts/arc_hybrid_module_set_v0_1.py`
- `experiments/arc_hybrid_module_set_v0_1/result.json`

Read-only reruns:

    C:/projects/LoopedTransformers/.venv/Scripts/python.exe -m research_gym.scripts.arc_marker_projection_v0_1 --verify
    C:/projects/LoopedTransformers/.venv/Scripts/python.exe -m research_gym.scripts.arc_hybrid_module_set_v0_1 --verify

No calibration/grouped-holdout fitting, official question input or held answer
access occurred. This remains adaptive research using the permitted fit data.
The marker design was informed by earlier inspection of source 2446; omitted-demo
isolation in the code does not erase that research exposure.

## Remaining work

The integrated interface is a concrete set of learned/symbolic components rather
than disconnected prototypes, but 87 of these 90 refused ARC fit tasks remain
uncovered. Shape-changing and contextual operations remain important gaps.
Instruction inference still relies on a supplied grammar and exact search.

The separate frozen v0.3.1 comparison remained paused at four completed runs and
five pending at this turn's initial check, due to unrelated uncommitted
semantic-repair files in the main tree. Those files were left untouched. Full
Intellect-3 mastery is not established.
