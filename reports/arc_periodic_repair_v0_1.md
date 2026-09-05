# ARC periodic-repair learner v0.1

Completed 2026-09-04 in the isolated `codex/candidate-c-v06-rollout` worktree.

## Outcome

**Two of 90 selected fit tasks passed both exact demonstration replay and every
omitted-demonstration fold. One is new relative to the existing periodic repair
operator on these same demonstrations.** This is symbolic training-data evidence,
not an official benchmark score, neural training result or all-task mastery.

| Source index | Demonstrations | Exact omitted-demo folds | Existing periodic baseline | Recorded writes |
|---|---:|---:|---|---:|
| 2452 | 4 | 4/4 | Refuses | 161 |
| 2526 | 3 | 3/3 | Exact | 179 |

The other 88 selected tasks found no consistent registered mask rule. They remain
in the denominator. Source 2526 must not be counted as new capability merely
because it belongs to the historical REFUSE/failure selection: the current frozen
periodic primitive already reproduces its visible demonstrations. This diagnostic
does not adjudicate the full original solver or its question-level failure.

## Mechanism

The learner selects mask colors using supplied training demonstrations. It saves
an algorithm identifier and the surviving colors, not target grids or source IDs.
Both accepted tasks selected mask color zero.

On each input independently, inference enumerates two-dimensional row/column
periods up to 15, requiring at least two repetitions along each axis. Every
residue class must contain at least two unmasked observations, all of one color.
A candidate copies that observed color into corresponding masked cells while
preserving every unmasked cell.

All qualifying periods are considered. Different periods may survive if they
predict the same full grid; disagreement causes refusal. Surviving learned mask
choices must also produce a common prediction, otherwise execution refuses.
No target answer selects a period at inference time or corrects any written cell.

For source 2452, the four 18-by-18 inputs independently yield periods (5,5),
(6,6), (7,7) and (8,8). Its four traces contain 32, 51, 50 and 28 writes.
The existing catalog's vertical-repair operator rejects inputs smaller than
20-by-20, explaining that baseline's refusal here.

Source 2526 uses 21-by-21 inputs. Its first two periods are (6,6) and (7,7).
For its third input, (4,4), (4,8), (8,4) and (8,8) all give the same completion.
The learner accepts their agreement rather than pretending the latent period
is uniquely identified. Its traces contain 46, 60 and 73 writes.

## Evaluation boundaries

The registration was committed before execution. It selects the same 90
original, non-augmented fit REFUSE tasks as the preceding diagnostics, intersected
with the frozen baseline failure indices and deduplicated by canonical hash.
Dataset, baseline and catalog hashes are checked before and after running.

This is adaptive fit-only research. Before registration, development inspected
the earlier failures, the existing vertical-repair implementation, and visible
fit demonstrations 2443, 2444, 2446 and 2452. The omitted-demo results therefore
test the implemented fitting procedure; they are not an independent estimate of
research-level generalization to unseen tasks.

Each omitted fold learns mask choices solely from the other demonstrations,
then reconstructs the omitted input before comparing with its output. All seven
folds for the two accepted tasks passed. No calibration or grouped-holdout row
was used for fitting. No official parquet, held question input or held answer
was opened. The official symbolic score is unchanged.

## Verification

Ten new tests passed, covering input-only reconstruction, contradictory period
predictions, insufficient evidence, mask absence, all-masked input, omitted-target
isolation, input immutability, corrupt support evidence, repeated writes and
disagreement between mask hypotheses.

Every accepted trace was checked independently of period search: each masked
cell appears exactly once, has at least two distinct original unmasked supporting
cells at the recorded periodic residue, and receives their observed color.
Reexecuting those writes reproduces the recorded grid and leaves known cells
unchanged. This checks positive write evidence; it is not a standalone proof that
all possible periods were enumerated.

The entire experiment was also rerun in read-only verification mode. The complete
JSON, including all failures, baseline comparisons, folds and write certificates,
reproduced exactly.

Result SHA-256:
`0f9df22ea5ed9f367cbb81c314fb4621b9a9947ca6208dfbec6f3adf8ee9a1aa`.

## Reproducibility and handoff

- Registration commit: 75c0b3d.
- Implementation/tests commit: e4ab182.
- Result commit: 2525da3.
- Registration: `configs/arc_periodic_repair_v0_1.json`.
- Implementation: `research_gym/scripts/arc_periodic_repair_v0_1.py`.
- Results: `experiments/arc_periodic_repair_v0_1/result.json`.

From this worktree:

    C:/projects/LoopedTransformers/.venv/Scripts/python.exe -m unittest tests.test_arc_periodic_repair_v0_1 -v
    C:/projects/LoopedTransformers/.venv/Scripts/python.exe -m research_gym.scripts.arc_periodic_repair_v0_1 --verify

The ordinary runner refuses to overwrite results. The saved rules and their
340 write certificates provide concrete exploratory teacher material for a
periodic-repair module. No neural weights were trained in this experiment.

## Next step toward the full objective

Build a registered synthetic training/evaluation corpus that varies latent
periods, tile families, colors, grid sizes and mask geometry; preserve ambiguous
and unsupported cases as refusal examples. Do not treat the seven inspected ARC
demonstrations as pristine neural holdout data. Compare any learned period
selector or repair module with the exact periodic search at matched runtime
budgets, and require complete-grid accuracy plus calibrated refusal, not merely
individual-cell accuracy. Neural predictions must determine executed state; the
exact teacher must not silently repair them.

A successful primitive is only one part of the remaining ARC coverage. Other
background-writing, shape-changing and context-dependent operations still need
coverage, and all-29-task mastery remains unverified.

The main frozen v0.3.1 comparison is separate: four runs were committed, five
remain, and at this turn's check its clean-tree guard still blocked resumption
because unrelated semantic-repair files were uncommitted. They were untouched.
