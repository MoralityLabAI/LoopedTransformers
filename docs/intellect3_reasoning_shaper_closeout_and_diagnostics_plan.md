# Reasoning shaper: closeout and next experiment plan

Status: 2026-09-04. The current v0.3.1 matched experiment remains in progress.
This document is a diagnostic proposal, not a new frozen experiment registration.

## Deliverable and scope

Finish the nine registered runs, preserve each run in its own commit, aggregate
only when every run is available, and report the mechanism evidence. The current
experiment tests candidate ranking in the ARC task family. It does not establish
a new program generator or full 29-task mastery. The 58.1% (182/313) result belongs
to the symbolic solver training audit, not the neural model.

All three tied-looped runs now passed integrity validation. Their paired scores
are 0.3622, 0.1730 and 0.3946; their dimension-matched scores are 0.2377, 0.1245
and 0.1849. These fail the per-seed performance requirement; integrity success is
not promotion success. Finish all six controls as registered to quantify the
mechanism comparison. Do not tune this instance.

## Closeout execution

1. Use the project virtual environment at C:/projects/LoopedTransformers/.venv.
2. Run the preflight:
   .venv/Scripts/python.exe -m research_gym.scripts.finish_intellect3_counterfactual_phase5_v0_3_1
3. Run the same command with --execute to complete missing runs in registered
   order: single_visit seeds 251, 263, 277, then demo_output_ablated seeds 251,
   263, 277. Each gets 40 epochs and 39,160 optimizer steps.
4. The supervisor uses the existing trainer, validator and aggregator. It checks
   frozen input hashes, source/config stability, process exclusivity, receipts,
   and exact commit file sets. Each validated run is committed before the next.
5. A process failure preserves its logs/artifacts and stops the queue. Inspect
   the error and record a failure receipt before any authorized recovery; never
   restart based on an observation timeout. An integrity-gate failure is committed
   and stops the queue. A performance failure does not stop individual runs.
6. The final result is phase5_matched_result.json in the v0.3.1 experiment folder,
   with its own commit. Review failed gates and controls before designing v0.4.
7. Publish a short result report with per-seed metrics, control differences,
   dimension-matched results, resource costs, limitations and the next hypothesis.
   Keep the official evaluation sealed and do not integrate a failed candidate.

Monitor the supervisor's exit and completion events. Repeated CPU snapshots do not
measure learning. If the supervisor exits unexpectedly, inspect logs and artifacts
before starting another instance. Its default preflight refuses partial artifacts.

## Next experiment: isolate why learning fails

Freeze a separate registration after the current comparison closes. Preserve
v0.3.1 inputs, thresholds, outputs and negative evidence.

### A. Verify the task and metric

Inspect only fit examples and synthetic cases. On a hand-checkable pair, require
the symbolic oracle to rank each member's target correctly. Test ties explicitly.
For deterministic scoring with identical ablated inputs and strict inequalities,
both opposite preferences cannot hold simultaneously. Verify that the implemented
metric has this property rather than treating 50% as a universal chance baseline.

Check candidate aliases, padding, output encoding, losses and gradients. Record
whether targets conflict or are indistinguishable under the model's representation.
Do not consult grouped holdout to choose fixes.

Deliverable: a small inspected fixture set and regression tests, committed first.

### B. Establish learning capacity on a tiny fit subset

Choose a deterministic 32-pair subset from fit, including dimension-matched cases
and multiple transformations. Freeze IDs and seeds before training. Train and
evaluate on this same subset as an explicit memorization test; do not call it
generalization. Proposed diagnostic target: 100% strict paired correctness on the
subset across three fixed seeds, within a preregistered maximum update budget.

Log fit loss components, paired correctness, target margins and gradient norms.
If it fails, separately test whether the representation distinguishes each pair
and whether a simple scorer can fit the same representation. Change one component
per registered diagnostic instance.

Deliverable: loss/accuracy traces and a conclusion about capacity or optimization,
including the failed cases. Commit the setup and each result separately.

### C. Test generalization and the value of looping

Only after B succeeds, freeze fit/calibration/test groups based on program
combinations and source identity. Keep component coverage explicit; hold out
combinations rather than accidentally withholding every example of a component.

Compare tied recurrence, one visit, and an untied depth control. Report parameters,
updates, examples processed, inference time and measured compute. Equal parameter
and optimizer-step counts alone do not equalize compute across loop counts.
Specify which comparison holds parameter budget fixed and which holds compute
fixed; use calibration only for choices. Keep the output-ablation control.

Preregister one primary metric and a practically useful advantage before running.
Do not retroactively adjust a threshold to the observed results. Report per-seed
variation and grouped uncertainty where the sample structure supports it.

Deliverable: a reproducible comparison explaining whether recurrence adds value
and whether that value survives unseen combinations.

### D. Test usefulness in the solver

If C supports promotion under its new registration, measure question-only
training/development solver correctness and search cost with and without the
learned ranking. Require the same exact verifier and candidate budget for both.
Separate ordering benefits from candidate-catalog coverage limits.

Candidate ranking alone cannot supply a missing program. Any proposal to generate
new programs is a separate experiment with its own data, execution checks and
evaluation. Full-environment mastery remains governed by the independent 29-task
contract; no proxy result fulfills that goal.

## Terra handoff

Work in C:/projects/LoopedTransformers. Finish the existing v0.3.1 queue through its
aggregate receipt and result report. Preserve the registered order, thresholds and
sealed evaluation. Commit each completed step. Then convert stages A-C above into
a concrete v0.4 registration using only permitted development evidence. Do not
start a broad training sweep until the metric fixtures and tiny-fit diagnostic
are in place. Keep user-proposed ideas in a separate hypothesis backlog until the
current comparison is closed.
