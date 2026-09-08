# Learned placement controller v0.1: complete negative result

## Decision

Do not promote this controller into the hybrid. All nine registered runs
completed, all checkpoints replayed exactly, and the full matched/ARC aggregate
replayed exactly. The tied-loop controller failed its test, extrapolation and
ARC-transfer gates. There is no demonstrated loop advantage in this experiment.

The existing hybrid remains v0.8 with 9/90 selected ARC fit tasks accepted.
The new controllers add no verified ARC task. Full Intellect-3 Logic environment
mastery remains unverified; the active objective is not complete.

## Registered comparison

Three seeds (457, 463, 479) each trained three architectures for 60 epochs and
720 optimizer updates, using the same 190 sampled training states:

- Two-visit shared Transformer: 31,249 parameters.
- One-visit Transformer: 31,249 parameters.
- Pooled-context MLP: 31,197 parameters.

The parameter difference is below 1%; data and optimizer updates match.
FLOPs and physical visits do not match, so this is not an equal-compute claim.

The generator produced 32 training, 24 disjoint-shape test and 16 extrapolation
problems. Canonical shape identities include all eight dihedral transforms;
no such shape group crosses splits. Training uses 48 observed shape groups,
test nine, and extrapolation 24. Extrapolation simultaneously changes shapes,
piece count to five, and canvas orientation. Its failures cannot isolate which
change caused the failure.

There were no preparation failures or exhausted teacher/candidate budgets.
The training labels contained 43 completable choices and 1,200 dead ends.
A fixed training-only positive weight of 1200/43 compensated class imbalance.

## Whole-problem results

Percentages below average the three seeds except deterministic baselines.

| Policy | Training problems | Disjoint-shape test | Extrapolation |
|---|---:|---:|---:|
| Tied Transformer | 31.25% | 16.67% | 0% |
| Single-visit Transformer | 31.25% | 16.67% | 0% |
| Pooled MLP | 35.42% | 18.06% | 0% |
| Row-major greedy MRV | 71.88% | 37.50% | 0% |
| Exact MRV search | 100% | 100% | 100% |

A synthetic success means the literal predicted placement passes the independent
complete-placement certificate checker. Exact constructed-target accuracy was
also recorded separately and equals valid-placement success in these runs.
A valid placement need not establish a unique ARC output in general.

All nine frozen controllers accepted 0/90 tasks under the registered standalone
fit-only ARC transfer. Only source 2454 has a fitting symbolic color-role program
in this operator family; each controller failed to reproduce that source through
all required demonstrations/folds. The other 89 tasks are outside this teacher's
fitted support, not 89 independently diagnosed neural placement failures.

The tied test results were 4/24, 3/24 and 5/24; all three extrapolation results
were 0/16. The registered 95% test and 90% extrapolation requirements failed.
No threshold, data, epoch count, seed or checkpoint was selected after observing
results. The last epoch was used for all nine runs.

## Exact/neural boundary

Exact input processing supplies components, role colors, candidate translations,
collision legality and minimum-remaining-values (MRV) piece selection. A token
contains its candidate footprint, uncovered-hole mask and twelve geometric/state
features. A model sees every currently collision-free candidate, predicts
completion logits, and selects a placement for the current MRV piece.

Its chosen translation is committed literally. Subsequent features come from
that chosen state. Negative maximum logits refuse; there is no backtracking,
teacher correction, label lookup or exact-search fallback at inference.
The final certificate checker may reject a proposed result, but cannot replace
it with a successful one. Tests explicitly disable search at query time.

During ARC transfer only, the unchanged symbolic demonstration fitter supplies
color-role hypotheses. Omitted inputs execute through the frozen controller
without placement search; their targets are scored afterward. This is still
a conditioned placement subproblem, not learned discovery of the full ARC program.

## Post-hoc coverage audit

The audit is descriptive and did not change registered gates or training.

Of 96 states along saved successful training paths, only **42** appeared in the
190 sampled training states. Only **6/32** training problems had a complete saved
successful path represented. There were 42 sampled states with at least one
positive choice; the other 148 sampled states had none.

For example, tied seed457 classified 43/43 positive and 1198/1200 negative
sampled training choices correctly, yet completed only 9/32 training problems.
Local training accuracy therefore did not imply reliable own-state rollout.

This exposes a concrete supervision-coverage gap, but does not prove it is the
sole cause. The audit follows one canonical saved path; it does not establish
that every possible successful alternative was absent. Representation, training
size, calibration and group shifts remain possible contributors.

The next controlled experiment should change successful-path coverage first:
include each training problem's complete expert path plus bounded wrong-prefix
states, holding the architecture and decision rule fixed. Keep the random-path
protocol as the control and match data/update budgets explicitly. Any repeated
use of the current test/extrapolation splits must be labeled adaptive development,
not a fresh held-out claim. A separate later experiment can isolate spatial
invariance or each extrapolation factor. Neither amendment has yet been
registered or trained.

## Verification, resources and provenance

All **222 diagnostic tests passed** together, including 11 controller tests,
four transfer tests and one coverage-audit test. Checks cover group isolation,
deterministic construction, feasibility labels against Cartesian enumeration,
budget failures, padding, parameter matching, state feedback, literal failures,
query-time search prohibition, omitted-target isolation and prior hybrid modules.

All nine checkpoints independently reproduced their complete synthetic outputs
and local confusion counts. The matched comparison then reproduced all nine
ARC transfers and its aggregate. The coverage audit also replayed exactly.

Total measured training-plus-synthetic-evaluation time across nine cells:
241.84 seconds. Maximum observed process RSS: 370,036,736 bytes (about 370 MB).
These measurements exclude process startup, Git and later independent replays,
and were collected alongside the separate frozen v0.3.1 run. They establish
RAM feasibility here, not a hardware speed advantage.

Worktree: C:/projects/LoopedTransformers/tmp/candidate-c-v06-rollout.

- Registration: configs/learned_notch_controller_v0_1.json, commit 2baa4e5.
- Controller/generator implementation and tests: commit 61a2a7a.
- Prepared corpus/receipt: commit 8628360.
- Transfer/matrix evaluator: commit d255bc7.
- Each of the nine trained cells was separately replayed and committed.
- Coverage-audit implementation/result: commits 14d5b09 and 17c2f65.
- Replayed full matrix and ARC transfer: commit 14c29a7.

Frozen SHA-256 values:

- Registration: d84fa5ee0a57f2af6574da4c54378d543ab5ba4728d12daf7a5f4e95a8321027
- Training implementation: 91b30d33ea863f228f7f9836ea1abeb3ef59c2a3388a8b661b14a31b86dfc3e3
- Corpus: 83b0d15309f50bbbb8d23ea1513869ba8d32f34043b8f084a613d092e9b62a8d
- Matched result: 85e5b43c6ad9085694cde84f7083fecb0ae53bcb13f848eb3f4618a2e1830077
- Coverage audit: 6cbf17122772c4e56c6d71f3d533f2dbf44d04b9ddc4c83ab08e7e14a0f6ce17

Read-only reproduction from the worktree:

    C:/projects/LoopedTransformers/.venv/Scripts/python.exe -m research_gym.scripts.evaluate_learned_notch_controller_v0_1 --verify
    C:/projects/LoopedTransformers/.venv/Scripts/python.exe -m research_gym.scripts.audit_learned_notch_controller_v0_1 --verify

No official question inputs, held answers or protected evaluation split were
accessed. No calibration/grouped-holdout fitting or tuning occurred. Existing
hybrid sources and checkpoints and the active isolated v0.3.1 training worktree
were unchanged. The latter's supervisor/trainer were verified live during this
experiment; its nine-run comparison remains a separate unfinished measurement.

