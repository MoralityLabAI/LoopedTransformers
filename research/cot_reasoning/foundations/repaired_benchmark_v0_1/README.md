# Repaired INTELLECT-3 logic track v0.1

User-authorized on 2026-09-12. **Implemented and audited; benchmark maintenance, not improved model performance or mastery.**

The original requirement of perfect reward on every unchanged official row is infeasible. This separate track pursues all 29 task families using explicit repairs while retaining the original raw scores. The original dataset, verifier files, split assignments, curriculum registration and historical score receipts remain unchanged.

## Repair delivered

Rows are quarantined only under three frozen, outcome-blind rules: a checked Futoshiki inequality/bound contradiction; an invalid Dyck instance with a null error position that the verifier cannot accept; or a Word Sorting label naming a thought after the visible numbered sequence ends. The latter is a prompt/label contradiction, not a claim of verifier impossibility. No row index, policy answer, success rate or exception list enters the classification function.

| Partition | Original rows | Quarantined | Retained |
|---|---:|---:|---:|
| Training | 9,318 | 329 | 8,989 |
| Evaluation | 2,329 | 81 | 2,248 |
| Total | 11,647 | 410 | 11,237 |

All 29 task families remain nonempty in both partitions. Training exclusions are 312 Futoshiki, 2 Dyck errors and 15 Word Sorting mistakes. Evaluation exclusions are 77, 1 and 3 respectively. The original train/evaluation hashes match the registered hashes exactly; filtering happens after partition assignment, without moving rows.

Unknown defects remain eligible. In particular this first repair does **not** assert that all retained Futoshiki rows are satisfiable or that cipher contradictions have been fixed. No easy-task substitution or automatic exclusion based on solver failure is permitted.

## Raw and repaired scores stay paired

Historical demonstration only—no new model or verifier run:

| Family | Original official receipt | Repaired historical accounting |
|---|---:|---:|
| Dyck language errors | 74/75 | 74/74 |
| Word Sorting mistake | 81/84 | 81/81 |
| Futoshiki | 30/143 | 30/66 |

These differences result solely from certified exclusions, not better models. For Dyck and Word Sorting the complete historical failure lists support reconstruction of binary outcomes. Futoshiki's receipt lists only 50 of its 113 failures; the first replay correctly stopped rather than invent missing row identities. Its repaired figure is **aggregate-only inference**: the 30 accepted outcomes remain, because the 77 quarantined rows cannot be accepted by the same pinned verifier. The stopped attempt is preserved in [its receipt](results/historical_replay_initial_failure.json).

There is no new full-environment score. The scorer emits null for incomplete populations and empty denominators. It cannot by itself assert mastery, independent validation or model provenance. Thirty-six retained Futoshiki rows still fall outside the historical accepted count; their status needs further investigation rather than silently excluding them.

## Artifacts and use

- [Frozen repair registration](registration.json): authorized scope, three rules, original-score requirement and future validation gate.
- [All-row manifest](results/manifest.json): source identity, task, original question hash, original split, eligibility and proof reference. No question text or reference response is exported.
- [Proof ledger](results/proofs.json), [counts and split hashes](results/summary.json), [source freeze](results/source_freeze.json).
- [Passing artifact audit](results/audit_v0_2.json): all 11,647 row identities, 410 quarantine certificates, task coverage and original split hashes checked. Nine repair/scoring regression tests passed before the build.
- [Historical dual reporting](results/historical_dual_scores.json), explicitly distinguished from [evaluation not run](results/evaluation_not_run.json).
- [Repair and paired-score API](repair.py). `dual_score` consumes a selected manifest population and a mapping of original row IDs to official 0/1 outcomes. Use the same frozen outcomes for both columns. It rejects unknown/duplicate rows, invalid rewards and proofless quarantines.

The manifest and proof ledger belong to dataset maintenance/evaluation, not to policy observations. Future training may select eligible training IDs and use authorized training supervision. Evaluation must still pass only the public question to the policy, freeze outputs before scoring, and retain raw outcomes for **all original rows**, including quarantined ones, when reporting a new paired official score. ARC content was used only internally for unchanged split hashing; no ARC question or target was emitted, inspected for development, or sent to a policy.

Build commands, from the repo root using the existing research Python environment:

```
python -B -m unittest discover -s research/cot_reasoning/foundations/repaired_benchmark_v0_1 -p test_repair.py -v
python -B research/cot_reasoning/foundations/repaired_benchmark_v0_1/build.py
python -B research/cot_reasoning/foundations/repaired_benchmark_v0_1/audit_and_replay.py
```

Outputs are exclusive-write: do not rerun these commands over the committed result directory or delete it to retry. A successor needs a separate version. The original passing audit and its corrected historical-replay successor are both preserved. Frozen classification rules and the manifest did not change during the replay correction.

## What remains before mastery

Further certificate work and any repair-rule revision need a new frozen version. Exposed families require independently checked, freshly generated validation after policy/model freeze; reused repaired historical rows are diagnostic, not pristine evidence. ARC's original held-out boundary remains sealed. All 29 repaired task scores, frozen model provenance, question-only inference, no empty task denominator, raw-score reporting and independent validation are required before claiming repaired-track mastery.

No training, paid inference or cloud resources were used in this step. The next unresolved capability work remains real INTELLECT-3 tasks, not further synthetic accuracy milestones.
