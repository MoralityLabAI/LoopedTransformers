# Relational notch interaction training v0.1 — verified comparison

Date: 2026-09-08.
Worktree: C:/projects/LoopedTransformers/tmp/candidate-c-v06-rollout.
Status: **9 of 9 runs trained, fully replayed and committed**.
All 325 regression/artifact/aggregate tests pass. The matched aggregate is
constructed, independently accounting-audited, and fully replayed exactly.
Verified aggregate commit: 9cbde06. This experiment is closed without promotion.

## Outcome

Adding collision-dependent fitting examples makes all three tied models
exact on all 92 collision diagnostics. It does not establish better general
reasoning: all fail ARC transfer, and seed 463 regresses on original synthetic
extrapolation and the 600 factor probes. The registered promotion gates already
fail. All controls finished unchanged; neither registered mechanism margin passes.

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
The full pre-artifact regression suite passed 314 tests.

## Replay-verified single-visit controls

| Seed | New fitting exact | Original train exact | Original test exact | Original extrapolation valid / exact | Collision exact | ARC full-and-all-fold tasks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 457 | 31/31 | 32/32 | 23/24 | 16/16 / 15/16 | 92/92 | 1/90 |
| 463 | 31/31 | 32/32 | 23/24 | 16/16 / 15/16 | 0/92 | 0/90 |
| 479 | 6/31 | 29/32 | 24/24 | 10/16 / 10/16 | 92/92 | 1/90 |

The two ARC successes are both source 2454, already covered by the verified
hybrid. They do not expand its coverage. All three single-visit models pass
trained-score equivariance, with maximum errors 0.000030517578125,
0.000025510787963867188 and 0.00007975101470947266 respectively.

All three correctly rank all 92 collision root pairs. Seed 463 commits the
correct first action in every grid, then refuses the second step in all 92.
This is a continuation failure, unlike the original graph v0.1 seed-479 root
refusal. Successful ranking alone is insufficient. Seed 479 completes all
collision grids despite correctly classifying both root endpoints in only
28/92 pairs; literal argmax can succeed while both candidate logits are positive.

Mixed-fit false positives are 11, 1 and 172, with no false negatives for these
seeds. Seed 479 therefore fails to fit most of the 31 new complete fitting
problems within the fixed budget, despite learning all positive action labels.
This result is retained, not retrained or replaced.

For the unchanged primary combined test/extrapolation validity measure, tied
runs total 114/120 (95.0%); single-visit runs total 112/120 (93.3333%).
The difference is 1.6667 percentage points, below the registered five-point
loop-effect requirement. The separate collision measure favors tied runs
(276/276 versus 184/276), but does not replace the registered primary measure.
These repeated, adaptive cases are not independent fresh heldout samples.

Single-visit run commits: 1b578cf (457), 0bb3f52 (463), 307391e (479).
Artifact-audit commit 93d4aed independently checks saved provenance, training
budgets, all new/legacy/factor/collision output certificates, confusion
denominators, identity probes, numerical tolerance and ARC acceptance accounting.
Its seven available-result tests pass on all six saved cells. Its separate
complete-matrix test correctly rejects incomplete availability and must pass
on all nine cells at final closeout. It has now passed on all nine cells, along
with the full 325-test suite including the aggregate checks below.
No training or inference source changed.

## Replay-verified edge-masked controls

| Seed | New fitting exact | Original train exact | Original test exact | Original extrapolation valid / exact | Collision exact | ARC full-and-all-fold tasks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 457 | 0/31 | 32/32 | 24/24 | 16/16 / 15/16 | 0/92 | 0/90 |
| 463 | 0/31 | 32/32 | 24/24 | 16/16 / 15/16 | 0/92 | 0/90 |
| 479 | 0/31 | 32/32 | 24/24 | 16/16 / 15/16 | 0/92 | 0/90 |

Every collision root pair is tied for every masked seed. The unchanged forward
tie order chooses no feasible first action on these probes. The separate
reverse-order diagnostic yields 92, 60 and 80 feasible first choices; it is not
a changed rollout policy or a count of complete solutions. No tie-order or
refusal-threshold repair is applied.

These controls are intentionally information-limited on the constructed family:
the certified opposing candidates have identical scalar input features, and the
edge-mask removes their relational distinction. Their failure is not evidence
that more training could separate those identical inputs. Conversely, their
perfect old test/extrapolation validity shows that the older corpus does not
require that distinction in the same way.

All three pass numerical equivariance (maximum errors 0.000026702880859375,
0.00005078315734863281 and 0.00003123283386230469). Mixed-fit false positives
are 57, 61 and 57, with no false negatives.

Edge-masked run commits: 37d8aa2 (457), 21f21cc (463), b209e09 (479).

## Fixed-denominator mechanism comparison

| Policy | Original combined test/extrapolation validity | Separate collision exactness |
| --- | ---: | ---: |
| Tied | 114/120 = 95.0% | 276/276 = 100% |
| Single visit | 112/120 = 93.3333% | 184/276 = 66.6667% |
| Edge masked | 120/120 = 100% | 0/276 = 0% |

The registered primary loop difference is +1.6667 percentage points, and the
registered primary relation difference is -5 points. Both fail their required
+5-point margins. The separate collision results are informative but are not
substituted for those primary metrics.

Promotion also fails independently: one tied seed falls below the 90%
extrapolation-validity gate, every tied seed fails ARC source 2454 transfer,
and two tied seeds exceed the numerical tolerance. Collision exactness and
individual checkpoint replay pass. No seed is nominated or integrated.

Across all nine runs, measured training-plus-evaluation wall time sums to
1,413.0 seconds (about 23.6 minutes), excluding setup, later full replays and
Git operations. Maximum observed process RSS is 402.715 MiB. These measurements
were made while other project work was running, not as a hardware benchmark.

## Aggregate verification and independent accounting

The matched aggregate has been written after another complete nine-checkpoint
replay. Its SHA-256 is:

    a9f786d16ebe962b7570c829af450434e56e0d3dd6f6ae5c4efab876c74a0755

Three independent accounting tests recompute the complete matrix identities,
hash provenance, field mappings, policy means, fixed denominators, both
five-point margins, all promotion gates, and paired legacy/factor/collision
gains and losses from saved run records and pinned predecessors.
They pass; the full suite passes 325 tests. Audit commit: 15e1eab.

These tests do not replace neural checkpoint replay or establish new
generalization. The separate verify-aggregate command reconstructed all nine
checkpoints and reproduced the entire saved JSON exactly at the same hash.
The verified aggregate was then committed as 9cbde06.

## Interpretation and full-goal boundary

The result shows acquisition/retention of this constructed collision
family alongside regressions elsewhere. It does not establish why the
regressions occur or a general edge benefit. Both registered mechanism margins
fail. Do not adjust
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

## Disposition and next scope

All nine registered cells, individual replays, aggregate construction, separate
aggregate replay and independent accounting checks are complete. Preserve this
failed instance without threshold, data or architecture retuning.

The independent frozen v0.3.1 closeout worktree remains untouched and continues
separately. No candidate from this experiment is nominated or integrated.
The full environment goal remains active. The separately recorded fit-only
inspection identifies an untested cyclic-broadcast family for a new registration;
it is not a solved task or a promotion result.

## Artifacts

- [Registration](C:/projects/LoopedTransformers/tmp/candidate-c-v06-rollout/configs/relational_notch_interaction_training_v0_1.json)
- [Preparation receipt](C:/projects/LoopedTransformers/tmp/candidate-c-v06-rollout/experiments/relational_notch_interaction_training_v0_1/preparation.json)
- [Fitting corpus](C:/projects/LoopedTransformers/tmp/candidate-c-v06-rollout/experiments/relational_notch_interaction_training_v0_1/training_corpus.json)
- [Runner](C:/projects/LoopedTransformers/tmp/candidate-c-v06-rollout/research_gym/scripts/relational_notch_interaction_training_v0_1.py)
- [Tests](C:/projects/LoopedTransformers/tmp/candidate-c-v06-rollout/tests/test_relational_notch_interaction_training_v0_1.py)
- [Independent artifact tests](C:/projects/LoopedTransformers/tmp/candidate-c-v06-rollout/tests/test_relational_notch_interaction_artifacts_v0_1.py)
- [Matched aggregate](C:/projects/LoopedTransformers/tmp/candidate-c-v06-rollout/experiments/relational_notch_interaction_training_v0_1/matched_result.json)
- [Independent aggregate tests](C:/projects/LoopedTransformers/tmp/candidate-c-v06-rollout/tests/test_relational_notch_interaction_aggregate_v0_1.py)
- [Latest historical full-scope audit](C:/projects/LoopedTransformers/tmp/candidate-c-v06-rollout/data/benchmarks/intellect3_logic_mastery_audit_2026_08_30_v0_7.json)
