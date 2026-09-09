# Reasoning-shaper / looped-transformer research closeout

Status: closed at the user's request. No further experiments, cloud allocations, or automatic continuation are authorized. This is a closeout, not achievement of the broader research goal.

## What was established

Six small looped Transformers (22,786 parameters each; three task families, two seeds) were trained from scratch on CPU. Combined training used approximately 5.3 CPU minutes and peaked at 291.9 MiB sampled process RAM. This demonstrates a runnable, small-memory supervised-learning prototype, not a novel reasoning breakthrough.

On the frozen 36-question constructed diagnostic:

| System | Correct |
| --- | ---: |
| Tiny specialists, seed 401 | 24/36 |
| Tiny specialists, seed 409 | 24/36 |
| Exact-code backend | 35/36 |
| Terra alone | 36/36 |
| Terra + specialist seed 401 | 36/36 |
| Terra + specialist seed 409 | 35/36 |
| Terra + exact code | 36/36 |

Decision: **NO_GO_FOR_FROZEN_RECIPE**. Learned specialists did not show an accuracy or speed advantage over the exact-code baseline. The orchestrator's ceiling score limited measurement of possible assistance gains, but does not explain away the specialists' lower standalone accuracy. Assistance was forced, not learned tool selection.

## What was not established

- No official INTELLECT-3 or ARC-AGI-2 benchmark result, and no demonstrated 58% neural-model benchmark score.
- No demonstrated benefit from the proposed 256-bit symbolic reasoning codec; that proposal was not validated by this pilot.
- No proof that the broader research direction cannot work. The negative result applies to this recipe, interface, and small constructed sample.
- No Qwen comparison: the subsequent H100 deployment failed operationally before model installation or evaluation.

## Cost failure and shutdown

The H100 choice inadequately considered a cheaper quantized deployment. Its intended two-hour/$6.58 target was not enforced. Provider timestamps imply approximately $16.21 at the listed rate for this task's instance; this is an estimate, not a verified invoice or an account-wide reconciliation of the user's reported $53 expenditure.

Pod `89e08ffe97f446d7b7e7bb1f8ca63483` was confirmed TERMINATED, and its stuck local helper was stopped. No other task's pods were modified. Lifecycle fixes were committed and seven unit tests passed, but this does not establish a reliable hard spending cap. No replacement allocation was started.

## Preserved deliverables

- [Detailed pilot results](specialist_value_pilot_v0_1.md).
- Frozen registration: `configs/specialist_value_pilot_v0_1.json`.
- Six checkpoints, corpora, per-case results, and replay receipts: `experiments/specialist_value_pilot_v0_1/`.
- [Deployment incident and termination evidence](../docs/specialist_qwen38_deployment_incident_v0_1.md).

Bottom line: preserve the reproducible prototype and negative result; stop spending on this thread. No new research work is queued by this closeout.
