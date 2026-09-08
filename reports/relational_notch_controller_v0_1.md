# Relational notch controller v0.1

Date: 2026-09-08. Diagnostic worktree:
C:/projects/LoopedTransformers/tmp/candidate-c-v06-rollout.

Draft closeout: all nine cells have independently replayed and been committed.
The aggregate's additional checkpoint/control replay is still running.

## Outcome

The coordinate-free graph-input design substantially improved synthetic
placement transfer over the frozen raw-grid-feature controllers. It did not
establish a benefit from tied looping or typed edges. Promotion fails, and
nothing is integrated into the verified hybrid.

All nine new controllers have 31,295 parameters and completed the same 720
optimizer updates on 190 unchanged training states. CPU process peak memory
was 408.6-410.3 million bytes (approximately 390-391 MiB). This demonstrates
RAM training of a small conditioned placement module, not training an
environment-mastering model.

## Results

Whole-case scores below are averaged over seeds 457, 463 and 479. These are
adaptively reused synthetic cases, not new held-out benchmark evidence.

| Policy | Train valid | Test valid | Extrapolation valid | Extrapolation exact |
| --- | ---: | ---: | ---: | ---: |
| Frozen raw tied v0.2 | 98.96% | 61.11% | 0% | 0% |
| Frozen raw single-visit v0.2 | 100% | 44.44% | 0% | 0% |
| Graph tied, two visits | 100% | 93.06% | 100% | 95.83% |
| Graph single visit | 100% | 97.22% | 100% | 93.75% |
| Graph edge-masked, two visits | 100% | 100% | 100% | 93.75% |

The test split contains 24 cases and extrapolation contains 16. Valid means
the literal output passed the independent placement certificate checker;
exact additionally requires equality to the stored target. A valid alternative
footprint can differ from that target.

| Policy | Seed | Test exact /24 | Extrapolation valid, exact /16 | ARC full + all folds /90 |
| --- | ---: | ---: | ---: | ---: |
| Tied graph | 457 | 23 | 16, 16 | 1 |
| Tied graph | 463 | 24 | 16, 15 | 0 |
| Tied graph | 479 | 20 | 16, 15 | 0 |
| Single visit | 457 | 23 | 16, 15 | 0 |
| Single visit | 463 | 23 | 16, 15 | 1 |
| Single visit | 479 | 24 | 16, 15 | 0 |
| Edge masked | 457 | 24 | 16, 15 | 0 |
| Edge masked | 463 | 24 | 16, 15 | 1 |
| Edge masked | 479 | 24 | 16, 15 | 1 |

Every ARC success is source2454, which the unchanged hybrid v0.8 already
handles symbolically. There is no added task coverage. The verified hybrid
remains 9/90 selected original fit REFUSE tasks; no full-environment score is
claimed. The earlier approximately58% figure describes the symbolic teacher,
not these neural controllers.

On the registered combined test/extrapolation measure, tied graph scores
95.83%, single visit98.33%, and edge masked100%. Thus the tied policy is
2.50 percentage points below single visit and4.17 points below edge masked.
Both registered positive-margin claims required at least+5 points and fail.
This does not prove looping or relations are useless on other problems.

## What was trained

The model sees candidate-placement, remaining-piece and uncovered-hole nodes.
Each node has eight scalar features: type, area, legal-candidate or support
count, newly covered holes, remaining-piece count and uncovered-hole count.
The six edge types encode none, self, membership, coverage, same-piece
alternatives and cross-piece collisions.

No coordinates, colors, ordinal IDs, positional encodings, selected-piece
flag or feasibility labels enter neural inference. Coordinates and original
indices remain in executor metadata for literal placement.

The graph model uses width60, four attention heads, feed-forward width130,
one shared post-normalized block, and a scalar score head. Tied and edge-masked
policies visit the block twice; the single-visit policy visits it once.
The edge-masked policy zeros every edge ID but retains all scalar features,
global attention and parameter tensors. It is a test of incremental typed-edge
information, not removal of all relationally derived information.

The exact front end still segments pieces, enumerates legal translations and
selects the minimum-remaining-values piece. The neural model chooses its
highest-scoring candidate, refuses below zero, and commits once. Its next
decision uses its own resulting state. Terminal certificate checking can
accept or refuse but cannot repair. There is no Oracle search, backtracking
or teacher correction at neural-query time.

This is a learned action chooser over an engineered constraint representation,
not an end-to-end grid model, a full reasoning language, or an implementation
of the unavailable June2025 256-bit codec.

## What the controls do and do not establish

The raw-to-graph comparison fixes the problems, sampled states, labels,
training updates, class weight, seeds and approximate parameter count. It
also reallocates capacity: raw input has1812 features and hidden width16,
whereas graph input has8 features and hidden width60. Attention head counts
and internal architecture differ. FLOPs are not matched. Therefore the gain
is evidence for this complete graph-input design, not a clean causal
measurement of coordinate removal alone.

Within the graph matrix, parameter tensors, initialization procedure, node
features, data and updates are matched. The single-visit and edge-masked
controls outperform the tied relational policy on the registered aggregate
measure. The synthetic success is therefore not evidence that repeated
relational reasoning was required.

Even the edge-masked seed457, with perfect whole-case validity, misclassified
12 infeasible training actions,29 test actions and30 extrapolation actions as
feasible in the sampled-state audit. Zero false negatives in that audit did
not make it a perfect feasibility oracle. Its actual rollouts avoided the
consequences of those false positives.

## Frozen factor probes

Each checkpoint was evaluated on the same600 registered variations, including
144 identity controls that exactly reproduced that checkpoint's parent-case
rollouts. Across all seeds:

| Policy | Valid probe outcomes /1800 | Exact probe outcomes /1800 |
| --- | ---: | ---: |
| Tied graph | 1707 (94.83%) | 1691 (93.94%) |
| Single visit | 1739 (96.61%) | 1716 (95.33%) |
| Edge masked | 1781 (98.94%) | 1760 (97.78%) |

For tied graph, valid placement rates are100% on the extrapolation pool at
each of the four orientations, and93.06% on the test pool at each orientation.
The old raw controllers' complete failure at180/270 degrees is removed on
these graph-input probe families.

All96 fixed-slot shape/count probes were exact for every tied seed. The
earlier reference audit established that these count probes were solvable on
the first search path; they are not evidence of learning difficult
backtracking.

Host-depth changes remain harder. At depth3, tied mean validity drops to
63.89% on the test pool and66.67% on extrapolation. Edge-masked means are
86.11% and100%, respectively. Repeated poses, depths, pool variations and
seeds are correlated observations, not1800 independent puzzles.

## Gates and verification

Preparation passed with the exact parent cases/states and unchanged
97 positive/1151 negative training labels. State counts remain
190 train,142 test and96 extrapolation. All216 root-rotation node bijections
preserved features and edge IDs exactly. The largest sampled graph had183
nodes, versus116 in training, within the registered392-node cap.

Trained scores were checked under216 rotations and72 node permutations per
checkpoint. Tied seed479 reached a maximum FP32 score difference of
0.00013786554336547852, above the registered0.0001 tolerance. The other eight
checkpoints passed. Exact graph isomorphism is distinct from numerical
score equivariance and from whole-trajectory equivariance: MRV/tie order
remains an executor choice. The tolerance was not widened.

Promotion fails because tied seed479 is below95% test validity, tied seeds463
and479 fail source2454 full/all-fold transfer, and the numerical gate fails
for seed479. Passing extrapolation validity does not override these failures.
The edge-masked results do not authorize selecting that control as a replacement.

All nine checkpoints reproduced their full saved outputs independently before
their individual commits. The final271-test regression passed. Independent
artifact tests checked accounting for648 synthetic outcomes and5400 probe
outcomes, verified every stored valid placement certificate, checked all1296
identity comparisons, preserved numerical gate failures and retained the
full90-task diagnostic denominator for every run.

No official question inputs, held answers or protected evaluation were used.
No calibration/grouped-holdout fitting, threshold tuning, seed selection,
early stopping or post-preparation model/runtime edits occurred. Parent
experiments, the verified hybrid, and the separate frozen v0.3.1 comparison
were not modified by this experiment.

## Artifacts and reproduction

- Registration: configs/relational_notch_controller_v0_1.json, commit65d17d9.
- Graph and executor: research_gym/scripts/relational_notch_graph_v0_1.py,
  commit6c92d74.
- Runner: research_gym/scripts/relational_notch_controller_v0_1.py,
  commit8cc257f.
- Frozen manifest and receipt: experiments/relational_notch_controller_v0_1/,
  commitc07ac6d.
- Nine separately committed checkpoint/result pairs in that directory.
- Independent saved-artifact audit: tests/test_relational_notch_artifacts_v0_1.py,
  commit40f36fe.

SHA-256:

- Registration: 2daf6fba1a4b77aa326df6e8e2a36f43ad121804fc35004f15151c9c81290a9a
- Graph implementation: 4e144a6f115ba25b6a285a3b559833da6864b41db5a9d9d51ddaf7f02fba7b32
- Runner: 5b96f4ca9093d3c30e00bfd75565bae2bd02a762fdf7f1985e509a389d9d727e
- Manifest: 567d152fef8ed19505ffe1a5b961c039fcf375651bb191caad1820ed9faa0e3b

Run from the diagnostic worktree using
C:/projects/LoopedTransformers/.venv/Scripts/python.exe:

    python -m research_gym.scripts.relational_notch_controller_v0_1 verify-preparation
    python -m research_gym.scripts.relational_notch_controller_v0_1 verify --policy tied_graph --seed 457
    python -m research_gym.scripts.relational_notch_controller_v0_1 verify-aggregate
    python -m unittest tests.test_relational_notch_graph_v0_1 tests.test_relational_notch_controller_v0_1 tests.test_relational_notch_artifacts_v0_1

Preparation, training and aggregate-writing commands refuse to overwrite
existing artifacts. Verification does not train. Do not delete outputs to
rerun an experiment; preregister a separate version/output directory.

## Recommended next bounded experiment

Before training another graph model, preregister input-only synthetic
counterexamples that require nonlocal candidate-conflict reasoning. Seek
paired states with matching scalar-node features but different constraint
edges and different feasible-action labels; independently certify any such
pairs, or report that construction failed. Keep those new probes separate
from fitting.

That would test whether the current corpus actually distinguishes the
intended reasoning mechanism. It should precede any new claim of a loop or
edge benefit, and it does not replace the failed ARC/promotion requirements.
The current environment-mastery goal remains unfinished.

