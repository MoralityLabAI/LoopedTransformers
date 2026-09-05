# ARC visible-composition diagnostic v0.1

Completed 2026-09-04. **Negative result: zero exact demonstration matches
among 90 previously refused, original fit tasks.** No new neural training
traces or benchmark score improvement resulted from this experiment.

## Question and frozen design

Can short compositions of existing symbolic operators recover visible ARC
demonstration mappings that the existing catalog refused? This tests a bridge
from Candidate C's synthetic state-feedback mechanism toward instruction-choice
training on actual permitted task data; it does not test a neural controller.

Registration commit: 0b339cd. Search implementation: f69ff74. Dataset-adapter
correction: f175c38. The first attempt failed before any search because the
dataset wraps grids in metadata dictionaries. Its failure receipt is preserved;
the correction decoded and validated those wrappers without changing the
registered grammar, selection or budgets.

The 90 tasks were selected from original, non-augmented `fit` records labeled
`REFUSE`, intersected with the frozen symbolic training audit's 131 failure
indices, and deduplicated by canonical hash. Calibration and grouped-holdout
rows were not used for search. No official parquet, held question input or held
answer was read. Frozen dataset, baseline and catalog byte hashes were checked
before and after execution.

Search used a fixed list of 20 operators, deterministic breadth-first traversal,
and deduplication of complete tuples of demonstration states. Limits were depth
three, 4,096 operator attempts and 512 retained states per task, with grids no
larger than 30 by 30. An operator attempt applies a candidate to the tuple of
demonstrations; it is not a count of individual grid transformations or distinct
candidate programs after deduplication.

## Observed result

| Measure | Result |
|---|---:|
| Selected original fit tasks | 90 |
| Exact visible matches | 0 |
| Multistep matches | 0 |
| Total operator attempts | 112,680 |
| Tasks reaching attempt cap | 0 |
| Tasks reaching retained-state cap | 0 |
| Official evaluation rows accessed | 0 |

Thus increasing just these two resource caps is not supported as the next
intervention. The registered depth and operator language remain substantive
restrictions. The result does not prove that deeper programs, parameterized
operators or other symbolic languages cannot solve these tasks. Operator
precondition failures are preserved in the result's per-task error counters.

## Verification and artifacts

All 12 regression tests passed: six for grid decoding/search behavior and six
for the separate verifier, including deliberate trace, identity, budget, source
hash and aggregate corruption. The actual result audit passed for all 90 task
identities, provenance hashes, recorded limits and aggregate counts.

There were no positive traces to replay. The receipt correctly records zero
replayed states; its passing status is an integrity check, not successful ARC
reasoning. The audit does not independently reexecute the full search or prove
search completeness.

Result and receipt commit: d17f32c.

- Registration: `configs/arc_visible_composition_v0_1.json`
- Results: `experiments/arc_visible_composition_v0_1/result.json`
- Audit: `experiments/arc_visible_composition_v0_1/replay_receipt.json`
- First attempt: `experiments/arc_visible_composition_v0_1/attempt1_adapter_failure.json`
- Verifier: `research_gym/scripts/verify_arc_visible_composition_v0_1.py`

Read-only verification from this worktree:

    C:/projects/LoopedTransformers/.venv/Scripts/python.exe -m unittest tests.test_arc_visible_composition_v0_1 tests.test_verify_arc_visible_composition_v0_1 -v
    C:/projects/LoopedTransformers/.venv/Scripts/python.exe -m research_gym.scripts.verify_arc_visible_composition_v0_1

The search CLI refuses to overwrite the preserved result. This work is committed
on `codex/candidate-c-v06-rollout`, isolated from the main frozen comparison.

## Research decision

Do not train an instruction selector claiming newly recovered ARC coverage from
this dataset: there are no recovered positive examples. First establish that a
newly registered teacher language can express missing fit-only transformations.
A next experiment can investigate parameterized color/object relations or deeper
composition, but it must specify the change and bounds before execution and
retain this negative result. Any task inspection used to design that language
is training exposure, not held-out evidence.

Candidate C v0.6 remains a positive finite-state feedback demonstration, not an
ARC or Intellect-3 mastery result. The existing 182/313 symbolic training score
is unchanged and is not a neural score. The separate nine-cell v0.3.1 neural
comparison remains incomplete and must finish without tuning or selective
early stopping before its aggregate can support a conclusion.

Operational update at closeout: main run 4/9 (`single_visit`, seed 251) completed,
passed all integrity checks and was committed as 6d0c39a. Its paired target-flip
exactness was 0.3054054054 and dimension-matched exactness was 0.1962264151;
these are partial results, not a completed policy comparison. The supervisor
then stopped at its post-commit clean-tree guard because of unrelated untracked
`experiments/semantic_repair_v1/`, `research_gym/benchmarks/semantic_repair_v1/`
and `tests/test_semantic_repair_v1.py`. Those files were not moved, modified or
committed here. Five registered runs remain. Resume the unchanged supervisor
only after the owner has safely resolved those pending changes; do not rerun
the four already committed cells or bypass the clean-tree guard.
