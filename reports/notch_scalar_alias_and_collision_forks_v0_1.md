# Scalar-alias audit and certified collision forks v0.1

Date: 2026-09-08.
Worktree: C:/projects/LoopedTransformers/tmp/candidate-c-v06-rollout.

## Outcome

We now have 92 actual-grid, uniquely solvable placement probes that force a
distinction the existing scalar-only node features cannot express. Several
frozen relational checkpoints solve them without retraining; every edge-masked
checkpoint fails. Ranking, refusal calibration and successful execution remain
different capabilities. No model is promoted or integrated, and environment
mastery remains unverified.

The previous experiment's conclusion is unchanged: typed edges did not improve
its original synthetic aggregate. This new, separately registered construction
shows that some of those same trained models can use edge information when
the input actually requires it. It still does not establish a benefit from
two shared-block visits over one.

## First experiment: preserve the negative result

Registration 40027e4 specified extracting opposite-feasibility actions with
identical eight-feature vectors from the existing 428 residual states.
Implementation e6873cb compared every frozen label against the original Oracle
and an independently implemented fixed-order reference.

Both references agreed on all 3,329 action labels:

| Pool | States | Positive labels | Negative labels | Opposing scalar-alias pairs |
| --- | ---: | ---: | ---: | ---: |
| Training | 190 | 97 | 1151 | 0 |
| Test | 142 | 33 | 951 | 0 |
| Extrapolation | 96 | 18 | 1079 | 0 |

There were no reference disagreements or budget failures. Preparation failed
its explicit requirement to find at least one pair. The empty corpus and
failed receipt were preserved in a09dc7e, and no model was evaluated under
that failed protocol. An independent test reran extraction, compared the
entire saved receipt/corpus, and verified that scoring remains blocked.

This means the examined within-state feature classes contain no contradictory
labels. It does not prove that one scalar-only rule solves every state, or
exclude aliases between different states. In particular, the previous masked
model's false positives are not forced by this specific within-state alias
mechanism.

Artifacts:
[registration](C:/projects/LoopedTransformers/tmp/candidate-c-v06-rollout/configs/notch_scalar_alias_probe_v0_1.json),
[failed receipt](C:/projects/LoopedTransformers/tmp/candidate-c-v06-rollout/experiments/notch_scalar_alias_probe_v0_1/preparation.json),
[empty corpus](C:/projects/LoopedTransformers/tmp/candidate-c-v06-rollout/experiments/notch_scalar_alias_probe_v0_1/corpus.json),
[reference implementation](C:/projects/LoopedTransformers/tmp/candidate-c-v06-rollout/research_gym/scripts/notch_scalar_alias_probe_v0_1.py).

## Second experiment: real collision-dependent grids

Registration d32588e fixed the construction before generation or checkpoint
scoring. A three-row host has two identical vertical notches. Both pieces
have three-cell vertical stems; one has a rightward tail, the other a leftward
tail. The valid assignment puts the rightward tail at the right notch and
the leftward tail at the left notch, pointing outward.

Reversing the assignment still fills the same number of holes, but the tails
collide below the host. For tail extensions a,b in 1..3 and notch spacing d
in 2..4, the protocol retains all 23 combinations satisfying a+b>=d and all
four rotations, producing 92 cases. None were discarded or selected from model
outcomes.

All 92 passed preparation and exact construction replay:

- Every target has a checked complete-placement certificate.
- Exhaustive enumeration covered all 16 candidate assignments per grid and
  established a unique valid output footprint.
- Original and independent fixed-order references agreed on root action
  labels; each needed at most six expanded states.
- Each grid has an opposing feasible/infeasible action pair with exactly
  equal scalar features.
- Swapping that pair leaves the full feature tensor identical while changing
  the edge matrix.
- The three canonical piece-shape groups have no overlap with the parent
  corpus's shape groups.

The corpus and receipts were frozen in c4f89df. These are 92 variations of one
adaptively designed family, not 92 independent reasoning domains. The exact
reference problem is small; this is not evidence of learned deep search.

## Frozen-model results

All models retain their original 31,295 parameters, weights, decoder and
zero-logit refusal threshold. No optimizer steps were taken. The supplied
color-role program conditions this placement experiment; it is not a
complete end-to-end ARC task pipeline.

Pair ranking is correct when the feasible candidate's score exceeds the
infeasible candidate's score by more than the registered 0.0001 tolerance.
Whole-grid success requires the unchanged own-state rollout to return the
unique target and pass the independent certificate checker.

| Policy | Seed | Correct pair rankings /92 | Tied pairs /92 | Exact grids /92 |
| --- | ---: | ---: | ---: | ---: |
| Tied graph | 457 | 52 | 0 | 52 |
| Tied graph | 463 | 92 | 0 | 92 |
| Tied graph | 479 | 92 | 0 | 0 |
| Single visit | 457 | 92 | 0 | 92 |
| Single visit | 463 | 92 | 0 | 92 |
| Single visit | 479 | 92 | 0 | 0 |
| Edge masked | 457 | 0 | 92 | 0 |
| Edge masked | 463 | 0 | 92 | 0 |
| Edge masked | 479 | 0 | 92 | 0 |

Tied seed 457 ranked 40 pairs incorrectly; all other untied counts are shown
above. Mean exact-grid success is 52.17% for tied graph, 66.67% for single
visit, and 0% for edge masked. No favorable seed is selected for deployment.

Both seed 479 relational models rank every pair correctly but refuse before
placing anything on every grid. Even their largest feasible-action root
logits are negative: approximately -7.436 for tied and -4.829 for single visit.
Ranking a good action above a bad action does not guarantee calibrated
permission to act. The threshold was not changed.

For masked seeds 463 and 479, reusing identical logits but reversing the root
candidate-list tie order changes feasible local choices from 0/92 to 92/92.
This was only the registered local order diagnostic, not a modified runtime
or a claimed 92/92 end-to-end result. Masked seed 457 instead refuses all root
choices. All three models tie the opposing pairs as predicted by their
feature-only scoring interface.

Thus edge information matters on this constructed family, while the current
learned scorers remain seed-fragile. The single-visit control still provides
no evidence that a second shared-block visit is necessary.

## Verification and boundaries

Every one of the nine result cells was replayed exactly and separately
committed. Aggregate 3b851ca was replayed exactly as well. Independent saved-data
tests re-generated the corpus, rechecked target uniqueness, audited all 828
model outcomes, validated every returned placement certificate and checked
pair-score, refusal and root-choice accounting. The final 298-test diagnostic
regression passed.

The previous failed extraction remains immutable. These collision probes
are diagnostic-only and must not be added to fitting data. No official
question inputs, held answers, protected evaluation, calibration fitting or
grouped-holdout fitting was accessed. No parent checkpoint, objective, threshold,
promotion gate or verified hybrid module was changed.

Verified hybrid coverage remains 9/90 original fit REFUSE tasks; no new ARC
coverage or full Intellect-3 score follows from these probes. The unavailable
June 2025 256-bit codec was not implemented.

The separate frozen v0.3.1 comparison independently committed its sixth cell
(a2c4cfb) and logged the start of cell 7, demo_output_ablated seed 251.
Its supervisor 22248 was confirmed live at closeout; it was not reconfigured
or interrupted. The unrelated semantic-repair work remains untouched.

## Deliverables and reproducibility

- [Collision registration](C:/projects/LoopedTransformers/tmp/candidate-c-v06-rollout/configs/notch_collision_forks_v0_1.json)
- [Generator and evaluator](C:/projects/LoopedTransformers/tmp/candidate-c-v06-rollout/research_gym/scripts/notch_collision_forks_v0_1.py)
- [Certified grid corpus](C:/projects/LoopedTransformers/tmp/candidate-c-v06-rollout/experiments/notch_collision_forks_v0_1/corpus.json)
- [Preparation receipt](C:/projects/LoopedTransformers/tmp/candidate-c-v06-rollout/experiments/notch_collision_forks_v0_1/preparation.json)
- [Replayed aggregate](C:/projects/LoopedTransformers/tmp/candidate-c-v06-rollout/experiments/notch_collision_forks_v0_1/matched_result.json)
- [Construction and saved-result tests](C:/projects/LoopedTransformers/tmp/candidate-c-v06-rollout/tests/test_notch_collision_forks_v0_1.py)

Collision SHA-256 values:

- Registration: 539a6aaabfc811cb22ce2f9eb28797e83f8f3c9d8889342f4356206ae3224931
- Implementation: e4b44ded157d53567dfa2f779336c2311844b5196bb197c1d7e889689ae595bb
- Corpus: 531b42f24d12173ffa24b17139269d77d5213eb0c86bc0a2dac4723b3745eb0f
- Aggregate: 0833fe024da4548cea266994f4b7ffc5b6cb70a865d3062b0e6f545c77b536d5

PowerShell verification:

```powershell
Set-Location -LiteralPath 'C:\projects\LoopedTransformers\tmp\candidate-c-v06-rollout'
$notchPython = 'C:\projects\LoopedTransformers\.venv\Scripts\python.exe'
& $notchPython -m unittest tests.test_notch_scalar_alias_probe_v0_1
& $notchPython -m research_gym.scripts.notch_collision_forks_v0_1 verify-preparation
& $notchPython -m research_gym.scripts.notch_collision_forks_v0_1 verify-aggregate
& $notchPython -m unittest tests.test_notch_collision_forks_v0_1
```

The failed alias preparation intentionally blocks its normal evaluation
entrypoints; its unit test independently replays that negative result.
Do not delete or overwrite either experiment to rerun it.

## Next training step

Preregister a separate fitting corpus containing interaction-dependent
placements and broader scalar-feature ranges, excluding these 92 diagnostic
grids from fitting. First change only the data under the frozen architecture,
loss, decoder and update protocol; do not simultaneously tune the threshold
from these outcomes.

A subsequent training-only calibration experiment, if needed, should remain
separate from action-ranking improvements. Evaluate any resulting models
against the original synthetic/factor suites, the frozen collision probes
and the unchanged 90-task ARC diagnostic. Preserve all-seed promotion gates.
This advances a reliable learned module without calling a local prototype
environment mastery.

