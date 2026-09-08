# Learned placement controller v0.2: path coverage helps, transfer still fails

## Outcome

The registered full-path intervention is supported on the synthetic placement
task, and the exploratory loop-margin gate passes. **Do not promote the new
controller:** test reliability, extrapolation and ARC-transfer gates still fail.

All nine new runs completed unchanged and replayed exactly. All nine frozen
v0.1 control checkpoints were replayed again. The complete paired ARC evaluation
and aggregate also replayed exactly. All 232 diagnostic tests passed.

The existing hybrid remains v0.8 at 9/90 selected ARC fit tasks. No new official
score or environment mastery is established; the active full-environment goal
remains unverified.

## What changed and what stayed fixed

Exactly 54 of the 190 training-state slots were replaced. Each replacement adds
a missing pre-action state from a saved exact successful path. Already-present
path states retain their original slots. All 96 states along the 32 canonical
successful training paths are now covered, versus 42 previously.

Fixed across v0.1 and v0.2:

- All 72 synthetic input/target cases and their group assignments.
- All test/extrapolation sampled evaluation states.
- Per-case training-state counts, 190 total states, 60 epochs, batch size 16
  and 720 optimizer updates.
- Initialization seeds 457/463/479, architecture definitions and model sizes.
- Input encoding, exact candidate legality and MRV piece choice.
- Own-state greedy neural execution, zero-logit refusal and final checker.
- AdamW settings and the old positive class weight 1200/43.

Label composition changes from 43 positive/1200 negative choices to 97 positive/
1151 negative choices. Total labels change from 1243 to 1248. Thus state/update
budgets are matched, not candidate-label exposure, class balance or FLOPs.
Fixing the class weight does not fix total positive gradient mass.

This is a controlled data-state replacement intervention, not proof that temporal
path coverage alone caused all improvement independently of the additional
positive examples. A positive-exposure-matched comparison would be needed for
that narrower attribution.

## Matched results

Whole-problem valid-placement percentages, averaged over three seeds:

| Model | v0.1 train | v0.2 train | v0.1 test | v0.2 test | v0.2 extrapolation |
|---|---:|---:|---:|---:|---:|
| Tied two-visit Transformer | 31.25% | 98.96% | 16.67% | 61.11% | 0% |
| Single-visit Transformer | 31.25% | 100% | 16.67% | 44.44% | 0% |
| Pooled MLP | 35.42% | 98.96% | 18.06% | 23.61% | 0% |

The unchanged row-major greedy MRV baseline scores 71.88% training, 37.50% test,
and 0% extrapolation; exact search scores 100% on all three groups.

Tied model results by seed:

| Seed | Complete training problems | Complete test problems | Extrapolation |
|---|---:|---:|---:|
| 457 | 31/32 | 16/24 | 0/16 |
| 463 | 32/32 | 18/24 | 0/16 |
| 479 | 32/32 | 10/24 | 0/16 |

The registered path-coverage hypothesis required every tied seed to improve
training completion and a mean gain of at least 25 percentage points.
Observed gain: 67.71 percentage points, positive for every seed.

Across the combined 24-test/16-extrapolation problem mix, mean completion is
36.67% tied, 26.67% single-visit and 14.17% MLP. This clears the registered
five-percentage-point loop margin over both controls.

This is preliminary evidence in one small, adaptively reused synthetic protocol,
not a general Transformer superiority result. Parameters and updates match;
compute does not. Tied has 31,249 parameters and MLP 31,197. Only three seeds and
24 test problems were used; the same problems repeat across seeds. The tied
seed 479 is worse than its single-visit counterpart on test, despite the mean
advantage. The test/extrapolation results informed the coverage hypothesis after
v0.1, so this is adaptive development evidence, not a fresh held-out confirmation.

## Remaining failures

All nine new controllers accept 0/90 tasks in the standalone ARC fit transfer.
Only source 2454 has a fitting program in this symbolic teacher family; every
controller fails its required complete demonstration/fold transfer. The other
89 tasks remain outside the family's fitted support, rather than representing
89 independent neural placement failures.

The inherited 95% test, 90% extrapolation and source 2454 transfer gates all fail.
No checkpoint, threshold, cap, architecture or epoch was changed after seeing
results. The new controllers were not integrated into the verified hybrid.

Extrapolation changes shape groups, piece count to five and orientation together.
Its 0% result therefore does not distinguish those factors. The ARC target also
differs from the synthetic skyline generator. It would be premature to attribute
all remaining errors to insufficient recurrence, orientation or model size.

## Recommended next experimental decision

Keep v0.2 frozen. Register input-only synthetic probes that vary orientation,
piece count, shape family and host depth separately, with no retraining or
runtime correction, to identify which transfer boundaries fail. Use those
measurements to choose a subsequent representation or training intervention.
Do not change all factors at once or treat these reused development splits as
new holdout evidence.

The coverage experiment demonstrates that training the complete sequence matters
operationally in this setup. It does not yet supply a robust placement module,
let alone autonomous discovery of all reasoning programs or Intellect-3 mastery.
Exact color-role fitting, geometry and MRV scheduling are still supplied.
Runtime predictions are literal; no search fallback or teacher repair is used.

## Reproducibility and resources

Ten new tests cover complete-path insertion, immutable existing path slots,
determinism, label recomputation, insufficient-slot refusal, budget refusal,
frozen model/evaluator aliases, hyperparameter matching and parent hash guards.
A full-corpus replay reconstructs all 54 replacements and verifies unchanged
evaluation cases/states. The entire 232-test diagnostic suite passed.

Measured training-plus-synthetic-evaluation time across the nine new cells:
248.35 seconds. Maximum observed process RSS: 357,781,504 bytes (about 358 MB).
Startup, Git and independent replays are excluded; the separate frozen trainer
was running concurrently. This is a RAM feasibility observation, not a speed
comparison.

Worktree: C:/projects/LoopedTransformers/tmp/candidate-c-v06-rollout.

Atomic milestones:

- Registration a6eec87.
- Implementation and initial tests 4aaafed.
- Prepared corpus and gate receipt c4dcfe9.
- Full-corpus replay test e39dc3c.
- Tied seeds: e07d993,13e5c8b,07b0d8a.
- Single-visit seeds: 3a98018,59de642,ac0ac16.
- MLP seeds: 4cba741,6d758a6,f0c36c1.
- Replayed paired aggregate and ARC transfer 8c40d88.

SHA-256:

- Registration: c32c7cfa4db50ef9f38f5ed2ac22b3f0b438b87c2235cb85685a982b674fdab5
- Implementation: c02ca4168b40a1cd0bc78fca0d378def4fb310a32b847b712265904752c84cff
- Corpus: 296e5575ffe3d6b4e8dd29d40fa1c305958787622d465849c0b9aed9f1edaf93
- Matched result: b240fd7806425861a9558d0130d246cf43c8a16e7f3c99da4ef64127894d2029

Read-only reproduction:

    C:/projects/LoopedTransformers/.venv/Scripts/python.exe -m research_gym.scripts.learned_notch_controller_v0_2 verify-aggregate
    C:/projects/LoopedTransformers/.venv/Scripts/python.exe -m unittest tests.test_learned_notch_controller_v0_2

No official question inputs, held answers, protected evaluation, or
calibration/grouped-holdout fitting/tuning were accessed. Prior protocols and
hybrid checkpoints were unchanged. The separate frozen v0.3.1 trainer 23076 and
supervisor 22248 remained live; its CPU time advanced from 8465.08 to 9435.38 seconds
during this turn. No files in that active isolated worktree were changed.

