# ARC object-rule learning: v0.1 and v0.2

Completed 2026-09-04 on the isolated `codex/candidate-c-v06-rollout` branch.

## Result

The decision-tree learner recovered **two exact full-demonstration fits among
90 previously refused fit tasks**, but **zero tasks passed every omitted-
demonstration fold**. No official score improvement, validated teacher candidate,
or neural mastery is claimed.

| Registered learner | Full-fit exact tasks | All omitted-demo folds exact |
|---|---:|---:|
| v0.1: constant or one-condition stump | 0/90 | 0/90 |
| v0.2: decision tree, maximum depth three | 2/90 | 0/90 |

These are symbolic supervised learners. Parameters (predicates, thresholds and
output colors) are inferred from demonstrations; no neural optimizer was run.
Execution uses only the learned rule and an input grid, with no target correction.

## Design and training exposure

Both experiments retain the previous composition diagnostic's 90 original,
non-augmented fit REFUSE tasks and frozen dataset/baseline hashes. All 90 tasks
remain in the denominator, including representation failures. No calibration,
grouped-holdout or official evaluation input/answer is used for learning.

Object extraction uses four-connected monochrome components excluding the modal
input color (lowest-color tie break). Rules recolor whole components and preserve
background and dimensions. Input-only features are height, width, area, square,
tall, solid and border contact. Thresholds and predicate order were frozen before
execution. No source identifier, target grid or object coordinate is in a learned
decision rule; execution traces separately record addressed cells.

v0.1 was designed after inspecting the first six selected fit records. Its
negative result then motivated v0.2 after inspecting feature/label examples for
four representable failures. This is explicitly adaptive training-set research:
neither experiment is an unseen-task evaluation, and their within-task folds do
not erase the researcher's earlier training exposure.

v0.2 changes rule depth only: iterative deepening from zero to three, fixed
predicate order, false branch first, subset/depth memoization, and a 10,000-state
cap per fit. It rejects contradictory labels on identical feature vectors.
The first consistent tree is selected; held demonstration outputs cannot select
among alternatives.

For each omitted-demonstration fold, fitting receives only the other pairs.
The selected rule is executed on the omitted input before its output is compared
with the omitted target. A task must pass every fold to meet the registered
candidate-retention gate.

## What the failures reveal

v0.1 refusal classification:

- 45 tasks change background cells.
- 29 change grid dimensions.
- 12 recolor individual input components nonuniformly.
- Four admit the object-recolor representation but no registered decision stump.

v0.2 still refuses those first 86 tasks. Of the remaining four, two have
contradictory target colors for identical available feature vectors, demonstrating
missing contextual information in this representation. The other two fit:

- Source 2442: color 2 when an object touches the border and has area at most
  eight; otherwise color 1. This fits all visible demonstrations but fails all
  three omitted-demo folds. It should not be promoted as the intended rule.
- Source 2557: color 2 for area exactly six; otherwise color 1. This fits all
  visible demonstrations. Two of three omitted-demo folds recover an exact
  prediction. When the omitted demonstration contains the larger counterexamples,
  the remaining examples support the shallower rule `area > 5`; that rule fails
  on the omitted larger objects.

The second case is not merely an execution error: it exposes insufficient
evidence to distinguish competing rules in that fold. Increasing neural capacity
or distilling a single fitted rule does not by itself resolve this ambiguity.
The learned representation also cannot address the other 86 tasks by deeper
trees alone.

## Artifacts, commits and verification

- v0.1 registration: bf4ff9f; implementation: 956cfae; result: 027767b.
- v0.2 registration: 1a08ff2; implementation: cb58e83; result: 9422385.
- Configurations: `configs/arc_object_rules_v0_1.json` and
  `configs/arc_object_rules_v0_2.json`.
- Results and complete object-write traces:
  `experiments/arc_object_rules_v0_1/result.json` and
  `experiments/arc_object_rules_v0_2/result.json`.
- Learners: `research_gym/scripts/arc_object_rules_v0_1.py` and
  `research_gym/scripts/arc_object_rules_v0_2.py`.

Both experiments were rerun deterministically in read-only verification mode and
matched their complete saved JSON results, including every fold and trace.
Result SHA-256 values:

- v0.1: `1212b919634f7be3758a706cef070646511c840d03abc3956a3e1ef604b9471a`
- v0.2: `76b2bc1eeab320950015f96264f0da7926543b8b961cfd2b85ac0d1484f8c37b`

Sixteen object-rule unit tests passed. Coverage includes omitted-pair isolation,
changing an omitted target without changing the selected rule, input immutability,
serialized rule replay, contradictory features, depth and state caps, unsupported
transformations, and single-demo refusal of a cross-validation claim. The v0.1
runner was generalized to accept a separate evaluator; its original result was
fully reproduced after that refactor.

Reproduce from this worktree:

    C:/projects/LoopedTransformers/.venv/Scripts/python.exe -m unittest tests.test_arc_object_rules_v0_1 tests.test_arc_object_rules_v0_2 -v
    C:/projects/LoopedTransformers/.venv/Scripts/python.exe -m research_gym.scripts.arc_object_rules_v0_1 --verify
    C:/projects/LoopedTransformers/.venv/Scripts/python.exe -m research_gym.scripts.arc_object_rules_v0_2 --verify

The verification reruns the same implementation and is not an independent
algorithmic proof. Synthetic tests separately check known interval rules and
literal execution. No benchmark held inputs or answers were opened.

## Next decision toward the full goal

Keep these two exact-fit traces as exploratory artifacts, not accepted teacher
labels under the registered gate. The next representation experiment should
address a substantial missing class (background-writing, shape-changing or
context-dependent object operations), rather than increase tree depth alone.
A learned controller should retain multiple consistent hypotheses and record
where their predictions disagree; selecting one by fixed ordering is not a
confidence estimate.

Before training a neural module on newly synthesized programs, specify the
teacher acceptance rule, ambiguity handling, family-separated evaluation and
equal-runtime symbolic baseline. Do not relabel these inspected examples as
held-out evidence. The all-29-task mastery objective remains unmet.

The separate frozen v0.3.1 comparison has four committed runs and five pending.
At this turn's initial check, its supervisor remained stopped at the clean-tree
guard because unrelated semantic-repair files were uncommitted in the main
repository. They were not moved, modified or committed by this work.
