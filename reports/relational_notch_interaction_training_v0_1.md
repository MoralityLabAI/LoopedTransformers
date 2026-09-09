# Relational notch interaction training v0.1 — interim evidence

Date: 2026-09-08.
Worktree: C:/projects/LoopedTransformers/tmp/candidate-c-v06-rollout.
Status: **3 of 9 runs trained, fully replayed and committed**. All tied runs are
complete; the first single-visit control is running. This is not the final matched result.

## Outcome so far

Adding collision-dependent fitting examples makes all three tied models
exact on all 92 collision diagnostics. It does not establish better general
reasoning: all fail ARC transfer, and seed 463 regresses on original synthetic
extrapolation and the 600 factor probes. The registered promotion gates already
fail; all remaining controls must nevertheless finish unchanged.

The verified hybrid stays at 9/90 original fit REFUSE ARC tasks. No new model is
integrated. No official question input, held answer, calibration or grouped-holdout
fitting was used by this experiment.

## Frozen intervention

Registration commit: 3496657.
Implementation and 16 new tests: 77b169d.
Replayed preparation: 95b5cc5.

The three frozen architectures (tied_graph, single_visit_graph,
relation_masked_graph) retain 31,295 parameters and seeds 457, 463, 479. Training
is from scratch: 60 epochs, batch size 16, 720 AdamW updates, learning rate 0.002,
zero weight decay, one CPU thread and the unchanged zero-logit refusal gate.
The positive loss weight stays at 1200/43.

Only fitting-row contents change. All 96 original successful-path states retain
their original row positions and labels, along with the earliest original
off-path row. The other 93 slots receive 31 new grids, with three states each:
root, correct-action successor, conflicting-action successor. Every conflicting
successor still has legal placements, but none can complete the puzzle.

Input-only geometry rules leave exactly 50 eligible geometries; the first 31 by
registered hash order are used. Pose is also hash-selected. No geometry is
selected or discarded using model results. Original Oracle, an independent
fixed-order reference and exhaustive assignment enumeration agree on every new
action label; every constructed output has a complete certificate.

Preparation verifies 190 fitting rows, 97 retained rows, 93 new rows, 96 legacy
and 62 new successful-path states, and 93 root-rotation graph isomorphisms.
There is no exact-grid or canonical-piece-shape overlap with the frozen
92-case collision diagnostic, and no exact-input overlap with the 600 factor
probes or original test/extrapolation inputs.

The mixed corpus has 159 positive and 1,034 negative labels, versus 97 and 1,151
in the previous fitting corpus. Thus label exposure and class balance change;
equal rows and optimizer updates do not imply equal label counts or compute.
The original 190 training-state diagnostic remains intact and is reported
separately from actual mixed-fit confusion.

## Replay-verified tied runs

| Seed | New fitting exact | Collision exact, old -> new | Original test exact, old -> new | Original extrapolation valid, old -> new | Original extrapolation exact, old -> new | ARC full-and-all-fold tasks, old -> new |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 457 | 31/31 | 52/92 -> 92/92 | 23/24 -> 23/24 | 16/16 -> 16/16 | 16/16 -> 15/16 | 1/90 -> 0/90 |
| 463 | 31/31 | 92/92 -> 92/92 | 24/24 -> 23/24 | 16/16 -> 13/16 | 15/16 -> 13/16 | 0/90 -> 0/90 |
| 479 | 31/31 | 0/92 -> 92/92 | 20/24 -> 23/24 | 16/16 -> 16/16 | 15/16 -> 15/16 | 0/90 -> 0/90 |

All three have correct ranking and correct zero-threshold endpoint labels on all
92 diagnostic action pairs. Seed 457 has two false-positive mixed-fit action
labels; seeds 463 and 479 fit all 1,193 mixed-fit labels correctly. Perfect fitting
labels therefore do not imply transfer.

On the 600 unchanged factor probes, seed 457 gains 3 and loses 4 valid
solutions (5 exact gains, 7 exact losses). Seed 463 gains none and loses 53 valid
solutions (48 exact losses). Seed 479 gains 76 and loses 8 valid solutions,
with the same exact gains/losses. These are paired outcomes against hash-pinned
parent checkpoint results, not comparisons against a newly tuned baseline.

Seed 457 passes the 0.0001 trained-score equivariance tolerance with maximum
error 0.00008553266525268555. Seed 463 fails it with error
0.00015926361083984375; seed 479 also fails, at 0.00012928247451782227.
Each check includes 216 rotations and 72 permutations.
Observed peak process memory is about 402 MiB. This is a small CPU/RAM
experiment, not evidence of training a broadly capable reasoning model.

Run commits: 225cda7 (457), 8466123 (463), 12116ce (479). All saved checkpoints were loaded
fresh and every evaluation output replayed exactly before their commits.
The full regression suite passed 314 tests.

## Interpretation and full-goal boundary

The result so far shows acquisition/retention of this constructed collision
family alongside regressions elsewhere. It does not establish why the
regressions occur, a benefit from recurrent visits, or a general edge benefit.
Those comparisons require the complete frozen nine-run matrix. Do not adjust
the refusal threshold, fitting data, architecture or loss after these outcomes.

The imported markdown is the GCPT design memo, not the unavailable June 2025
256-bit codec. This experiment applies typed relational reasoning inspired by
that proposal; it does not implement the exact codec.

The original 58.15% figure is symbolic teacher coverage (182/313), not this
neural controller's score. The 92 diagnostic grids belong to one adaptively
designed puzzle family, not 92 independent reasoning domains.

The broader saved audit v0.7 counts 28/29 families only with disclosed
anomaly-adjusted and post-failure remediation evidence. Its all-task official
reward gate remains false. The older v0.3 recorded 24/29 before those adjustments.
Neither historical count establishes a current integrated, question-only,
all-29-task reward-1.0 result. Do not substitute adjusted counts, synthetic
scores or the 9/90 hybrid diagnostic for the user's full environment goal.

## Required closeout

Finish all nine registered cells and commit each replay-verified result.
Then generate and independently replay the matched aggregate, report all seeds
and controls, and update this interim report. Keep the independent frozen
v0.3.1 closeout worktree untouched. Do not nominate or integrate this candidate
under failed gates. The full environment goal remains active.

## Artifacts

- [Registration](C:/projects/LoopedTransformers/tmp/candidate-c-v06-rollout/configs/relational_notch_interaction_training_v0_1.json)
- [Preparation receipt](C:/projects/LoopedTransformers/tmp/candidate-c-v06-rollout/experiments/relational_notch_interaction_training_v0_1/preparation.json)
- [Fitting corpus](C:/projects/LoopedTransformers/tmp/candidate-c-v06-rollout/experiments/relational_notch_interaction_training_v0_1/training_corpus.json)
- [Runner](C:/projects/LoopedTransformers/tmp/candidate-c-v06-rollout/research_gym/scripts/relational_notch_interaction_training_v0_1.py)
- [Tests](C:/projects/LoopedTransformers/tmp/candidate-c-v06-rollout/tests/test_relational_notch_interaction_training_v0_1.py)
- [Latest historical full-scope audit](C:/projects/LoopedTransformers/tmp/candidate-c-v06-rollout/data/benchmarks/intellect3_logic_mastery_audit_2026_08_30_v0_7.json)
