# CED-LOOP-01 — frozen-router recurrent transition pilot

Source: [CED-MoE](https://arxiv.org/abs/2611.34983), Li et al.

## Reproduce

From repository root, Python 3.10+ standard library only:
```sh
python research_gym/ced_loop_01/run.py --out ced_pilot.json
python research_gym/ced_loop_01/run.py --sharpness 0.5 --out ced_flat.json
python research_gym/ced_loop_01/run.py --sharpness 2 --out ced_sharp.json
```
All runs use the same roots and frozen calibration threshold. JSON includes paired state traces, routing selections, per-world CPU time and source/manifest SHA-256. Run with assertions enabled.

## Evidence and design

Development only. Four independent-generator families, 24 roots per family, 12 transitions per root, eight arms, 48 separate unlabeled router-calibration roots. Unit: generated family-specific world. Native versus renormalized CED uses identical selected indices; every sparse arm matches CED's per-world expert-call quota exactly. Fixed/late/margin policies receive the offline trace-derived quota, so online deployment requires separate budget control. Cache traffic counts simulated four-slot LRU misses, not physical bytes or a real expert store. Transition maps are synthetic, step-conditioned, frozen before comparison, and encode a rank-quality prior. The oracle uses the true next state and pays for eight additional probes per transition; it is a diagnostic ceiling, not deployable. The full branch is a noisy synthetic baseline. All states are normalized after combining shared and routed branches; native coefficients still change relative branch gain.

Local numerical checks: 500 randomized vectors x six thresholds; monotonic depth, per-token cap, native and renormalized local L1 bounds, full-budget parity, deterministic replay, equal sparse quota. These are numerical property tests, not exhaustive proof or neural-model results.

## Pilot receipt

Source SHA-256: ad54f528ab78376b06c006c5a3560d119e2b4155ba07cb7f095f05592ed5c1ff
Git blob: 6547bb4feddc9fa5c55037c5b72df76bcf9818fa
Threshold 0.153; 96 development worlds, 768 arm-world records, 9,216 steps, 3,000 bound-check groups passed.

| Arm | Final correct /96 | Calls/world | LRU misses/world | Mean step L1 from full |
|---|---:|---:|---:|---:|
| Full | 63 | 96 | 79.760 | 0 |
| Fixed | 59 | 36.167 | 22.854 | .281481 |
| CED renorm | 61 | 36.167 | 23.448 | .295975 |
| CED native | 61 | 36.167 | 23.448 | .280286 |
| Late | 55 | 36.167 | 27.948 | .597762 |
| Margin | 57 | 36.167 | 24.260 | .366289 |
| Cache | 59 | 36.167 | 18.625 | .281456 |
| Oracle | 91 | 36.167 + 96 probes | 23.198 | .688615 |

Primary paired outcomes: both correct 59, both wrong 33, native-only 2, renorm-only 2. No accuracy advantage established. Reusing threshold under router shift:

| Sharpness | CED calls/world | Native correct | Renorm correct | Full correct |
|---|---:|---:|---:|---:|
| 0.5 | 46.385 | 56 | 61 | 57 |
| 1.0 | 36.167 | 61 | 61 | 63 |
| 2.0 | 27.042 | 58 | 59 | 56 |

Same development roots across shifts; do not pool as independent replications. Fixed calibration budget drifts and native accuracy does not win under either shifted condition.

## CED-LOOP-02 checkpoint qualification

1. Capture native expert IDs, weights, outputs, residual state, physical layer/pass, cache residency and shared path from one frozen checkpoint. Establish full-budget logit/activation parity first; preserve model-specific routed scaling and shared experts. Do not renormalize truncated weights.
2. Separate calibration roots from untouched confirmation roots. Capture shuffled equal-count/equal-mass controls and a native-vs-renorm same-mask pair; avoid selection from confirmation results.
3. Compare per-pass trajectories, next-state correctness, task accuracy, expert calls, bytes read, peak resident memory, CPU time and wall time. For CPU comparisons, use a separate matched-time sweep, controlling threads/warmup/cache conditions.
4. Add pass-dependent and margin controls only after measuring sham variation on independent development worlds. Require root-level minimum useful effect (provisional 5 percentage points on correctness), power preflight, familywise comparison accounting, and FSI-01 before any confirmation claim.
5. Compare CED against cache-aware online allocation with real cache costs, and a threshold controller calibrated against held-out shift. Record selection overhead and charge all oracle probes.

Verdict: PILOT_ONLY. Scientific floor provisional; sham floor/power absent; no sealed readout. Real model, true physical I/O, and trained recurrent architecture remain untested.
