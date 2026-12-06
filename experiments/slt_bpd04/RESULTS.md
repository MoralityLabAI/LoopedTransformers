# SLT-BPD04 constructed retention stress results

[CI run 47646652056](https://github.com/MoralityLabAI/LoopedTransformers/actions/runs/47646652056), source fdc9be26065e866fb84bf1483c6e658941370f47, artifact 15986651325. All five contract tests and 14 adapter fits completed. Two seeds, seven objectives, 24 update attempts each, 488 trainable parameters per adapter. The fixed trial ladder measured 1,008 candidates; 249 updates committed, including 57 guarded updates. No model API calls, pretrained weights or native Inkling execution.

| Arm | Development | Retention | Longer depth | Development mean completion tokens |
|---|---:|---:|---:|---:|
| base | 100.00% | 100.00% | 100.00% | 13.58 |
| compact_causal | 36.98% | 20.31% | 27.60% | 7.00 |
| compact_shuffled | 36.98% | 20.31% | 27.60% | 7.00 |
| compact_uniform | 36.98% | 20.31% | 27.60% | 7.00 |
| guard_causal | 96.61% | 85.16% | 89.84% | 13.21 |
| guard_shuffled | 97.66% | 87.24% | 90.36% | 13.28 |
| guard_uniform | 96.61% | 85.94% | 89.84% | 13.21 |
| kl_uniform | 58.33% | 41.93% | 57.55% | 9.27 |

All unguarded compact arms exactly share the accuracy and seven-token
completion length; they emit zero WORK steps. Verified correct forced
state reports do not guarantee correct free generation. In this deliberately
constructed controller, exact base-prefix KL alone preserves some capability
but permits substantial collapse. The finite guard improves the measured
retention relative to compact SFT and KL alone. It takes fewer and smaller
actual updates: causal 17/48, shuffled 20/48, uniform 20/48; mean summed
parameter update norms 1.9375, 2.1875 and 2.03125. The four unguarded arms
take 48/48 with mean norm sum 6.0. Thus the guard result is a combined
acceptance/step-budget effect, not a matched-delivered-norm efficacy claim.

The accepted guarded trials had at least 95.3125% free accuracy on their
eight-root calibration bank. On independent retention roots all three
guarded arms fail the 95% floor. A small measured KL and a successful
calibration guard do not certify off-prefix or held-out behavior. The
initial unscaled credit norm is 20.8385% of the task gradient; the initial
scaled causal/shuffle credit ratios match .30. The guarded causal
minus shuffled primary root effect is -1.04167 pp (0 gains, 4 losses,
20 ties). This is not a positive causal-credit result. Direction-specific
backtracking leads to different delivered update budgets, another
limitation of efficacy attribution. EvalMath remains
REDESIGN_OR_PILOT_ONLY. No protected confirmation set opened.

## Independent audit

Archive SHA256 8e9fdb24e44cf7a72451ae930467147c22d4d28c1bd712642df4f8387197f0b9. Independent NumPy
implementation of the frozen recurrent controller reproduced every
one of 8,640 generated sequences (99,464 generated tokens), the exact
permutation forward/inverse oracle for 960 root-start cases, and
1,008 recorded trial admission/rollback decisions, including the
largest-admitted-scale rule. 68,409 checks, zero mismatches; 17 referenced
member hashes. Maximum absolute recorded update norm error
4.602e-8. The audit replayed final frozen weights, not the training
optimizer or intermediate trial forward outputs. Receipt in RESULTS.json.

## Native decision

The synthetic result is an engineering stress demonstration, not a
mechanistic explanation of the SLT03 native output collapse. Stop
further constructed sweeps. Collect full base rollouts in private
fresh cohorts and use actual local shared-loop gradients. Before any
weight adaptation, qualify the differentiable path, teacher-forced
full-vocabulary KL, native free-generation retention on representative
calibration roots, and finite gradient utility. Include multiple task
families and long reasoning contexts, not only easy same-grammar
retention. Use the full final-answer and retained-behavior objectives.
The old unqualified BPD atlas cannot become a trusted auxiliary target.
No paid fallback or NDIF. Native training remains blocked in this CPU
environment; the local native utility is an adapter interface, not a
completed Inkling loader or end-to-end training result.
