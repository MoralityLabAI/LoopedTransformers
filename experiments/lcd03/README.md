# LCD-03: guarded multi-residual terminal acceleration

Status: fresh-seed synthetic numerical pilot; native causal gate remains pending.
Depends on LCD-01 in the same branch. No GPU, training or real-weight inference.

## Math
For four states x0..x3 in a common coordinate system, form residuals ri=xi+1-xi.
Choose alpha with sum(alpha)=1 to minimize ||sum(alpha_i ri)||, with 1e-6 normalized ridge on the first two coefficients. Return z=sum(alpha_i xi+1). For a stationary affine map F(x)=Ax+b, F(z)-z=A sum(alpha_i ri). This proves a residual relation, not general improvement in target error. For exact scalar or two-mode dynamics, suitable unregularized affine weights can annihilate the observed error polynomial; finite precision, ridge, rank deficiency, nonstationary pass maps and normalization break that idealization.

Guard: residual norms shrink twice by at least 2%; residual proxy <=0.75 of latest residual; alpha L1 <=5; edit norm <=2 times latest residual; singular value ratio >=0.001. Hybrid uses signed LCD-01 when guard rejects. The anchor-3 arm assumes x0 is a valid same-coordinate state. The four-pass arm only uses four observed exits. All arms use terminal readout and do not feed back their edits.

## Run
From repo root, with NumPy:
    OPENBLAS_NUM_THREADS=1 python experiments/lcd03/vector.py --start 24 --seeds 8 > confirmation.json
    OPENBLAS_NUM_THREADS=1 python experiments/lcd03/stress.py > stress.json
Scalar/2D rotation, degenerate, growing residual, rank-one, and shape tests run before each benchmark. Development seeds 16..23; fresh seeds 24..31, 7 families x 8 seed blocks x 128 cases = 7168 cases. Stress seeds 32..39, 4 x 8 x 128 = 4096 cases. Dimension 24; all methods paired on each problem. Error normalized by ordinary 3-pass error; harm is >1% increase versus same depth (base5 versus base4). Sign decisions are proxies, not real tasks.

| Arm | Error vs 3 | Bit accuracy % | Exact state % | Harm % |
|---|---:|---:|---:|---:|
| base3 | 1.00000 | 77.811 | 3.418 | 0 |
| signed3 | .80406 | 81.094 | 19.350 | .335 |
| anchor_aa3 | .61820 | 84.441 | 22.238 | 1.590 |
| anchor_guard3 | .76984 | 81.709 | 19.169 | 1.549 |
| hybrid3 | .73253 | 82.368 | 20.410 | 1.660 |
| base4 | .91078 | 79.821 | 7.589 | 0 |
| signed4 | .75177 | 82.372 | 24.205 | 1.339 |
| aa4 | .54760 | 85.613 | 29.897 | 2.706 |
| guard4 | .73381 | 82.649 | 24.247 | .488 |
| hybrid4 | .69213 | 83.486 | 26.869 | 1.270 |
| base5 | .88348 | 81.030 | 12.821 | 29.408 |

Hybrid4 versus base4: mean normalized error delta -.21866; bit delta +3.665 pp; exact-state delta +19.280 pp. Descriptive seed-block bootstrap (20000 draws) intervals respectively [-.22127,-.21625], [3.567,3.766] pp, [18.638,19.894] pp. Versus signed4 bit gain +1.114 pp [1.065,1.162]. Only eight seed blocks; these are conditional generator diagnostics, not formal FSI-01 confirmation. No preregistered minimum causal effect, matched sham calibration or independent native roots. All arms retained, seed-family aggregates exported, individual paired case receipts not retained.

## Pass-dependent stress
| Arm | Error vs 3 | Bit accuracy % | Exact state % | Harm % |
|---|---:|---:|---:|---:|
| base3 | 1.00000 | 85.493 | 12.891 | 0 |
| signed3 | .90938 | 86.549 | 20.117 | .854 |
| anchor_aa3 | 1.13213 | 84.237 | 16.699 | 47.266 |
| anchor_guard3 | .96364 | 85.777 | 15.601 | .830 |
| hybrid3 | .90309 | 86.571 | 20.605 | 1.514 |
| base4 | .71140 | 88.508 | 35.327 | 0 |
| signed4 | .64539 | 89.154 | 43.115 | 0 |
| aa4 | .66168 | 89.057 | 38.281 | 29.761 |
| guard4 | .66932 | 88.814 | 40.063 | .806 |
| hybrid4 | .64368 | 89.144 | 43.018 | .806 |
| base5 | .54967 | 89.954 | 52.881 | .806 |

Alternating maps caused 85.45% harm with unguarded aa4 and 2.73% with hybrid4. Signed4 had zero observed norm harm across the stress suite. Scalar should be the default research arm; vector extrapolation requires independent pass-stationarity evidence and separate native qualification.

## LCD-02 native integration contract
Existing research_gym/inkling_routing_01/hooks.py registers a hook on decoder.layers[17] and captures output[0,-1] on each of three visits. ReaderTrace.verify checks previous writer against the native block-3 bank. checkpoint.py pins model revision b85c3cfa615fc413cc9af3379f491b963f3b586a, transformers e3a65e2c21abb9c25a03704f2f25852f9ad03a18, width 2304, core [6,18), 3 fixed passes. This is a usable observational trace interface. It does not establish that the final suffix reads only that bank; inspect the pinned forward source and verify downstream consumers before intervention. Do not treat a block-2 anchor as a block-3 exit. Fixed-loop checkpoint cannot be assumed to support a fourth pass.

Stage A: use_cache=False, matched prefixes, no changes to reader bank or recurrence. Retain the three last-token writer exits and metadata. Run LCD-01 diagnostic from trace. Record pass index, token index, shape, dtype, pass-conditioned modules, model/transformers revision and raw/RMS-matched coefficient. Reject misaligned states.
Stage B: identify actual terminal suffix consumer(s); clone only the final-token terminal readout, preserving original recurrent bank and cache. Verify omega=0 exact parity, earlier writer states identical, no-op/sham and restoration controls. Measure target logprob, KL, verified decision changes, early stopping/repetition, elapsed time and memory. Cached decoding is a separate qualification.
Stage C: use only a verified variable-depth checkpoint or patched runtime for four/five exits. Compare base, fixed positive, signed, guarded vector, matched-norm sham, shuffled coefficients and FP-Solve factorial. Do not assume phase stationarity or reuse exposed roots as confirmation.
Scientific planning: independent prompt/source root, cluster within root; development pilot for sham floor and meaningful correctness/work thresholds; prospective sealed roots, multiplicity, FSI-01 gate, raw per-case paired receipts. Consult EvalMath skill and FSI-01 before real-weight experiments. Native runtime/weights and suffix intervention not available or verified in this session.
