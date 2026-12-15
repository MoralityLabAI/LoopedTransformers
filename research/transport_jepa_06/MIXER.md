# Mixer evidence

The 8,641-parameter TJ02 recurrent mixer learned Boolean reachability from incoming edge tokens, learned positions and flattened latent states. Training used both original and relabeled views for 300 updates of 64 paired examples. The exact solver answers by Boolean propagation, scoring 100% on aligned transport panels by construction and checked on every generated panel. It supplies labels and a structural ceiling only.

## Predecessor audit

Two independent, unchanged TJ05 executions under Linux Python 3.13.5 and PyTorch 2.10.0+cpu passed all 13 structural assertions. Each matched the published calibration (40 proposals), 360 calibration/development count pairs, all 30,720 archived final bits, learning curves, threshold events and primary scores. All 36 detached-self checkpoints matched task model hashes per replay. Each full receipt contains 368,640 outcomes. Excluding times, the complete regenerated receipts agree, digest `fcaceb86b7994f6bbf73c591dafaba93bb4e53e9d7cd03c9ed569ad5bb071ea5`. See [audit](evidence/replays.json) and [replays](replays.py). The historical full JSON with prefix `d95bd30b` was unavailable. Its bytes, timings, and externally unaudited intermediate fields remain unverified. No regenerated file is presented as that original.

## Frozen anchor, 60 paired development fits

| Global Muon | Update 150 | Update 300 | Hits ≥50% | Capped updates | Seconds to cap or hit | Seconds to 300 |
|---|---:|---:|---:|---:|---:|---:|
| Task | 45.57% | 99.56% | 60 | 169.2 | 2.757 | 4.847 |
| Frozen | 85.44% | 98.77% | 60 | 128.8 | 2.416 | 5.641 |
| Matched noise | 6.79% | 7.45% | 0 | 300 | 6.830 | 6.830 |

Frozen improved 57/60 pairs at update 150 and 33/60 at equal elapsed training time. The paired mean dropped from **+39.87 pp** to **+5.25 pp** under the common budget (mean 2.404 s, last observed grid indices averaging 116.25 vs 146.25). The latter misses the 10 pp efficiency floor. Average threshold time fell 12.4%, with a 16.4% cost increase over a full fit. At 300 the difference reversed to −0.80 pp.

![Mixer development curves](evidence/primary.png)

The time chart shows the most recent 25-update grid checkpoint over the range observed by every fit in each arm. The registered paired endpoint instead uses the smaller time to 150 separately in each pair. Slowdowns can change available grid points discontinuously. Single-thread CPU jobs shared the host with three other workers, and part of the screen overlapped the predecessor replay. Timings describe this workload. They include sampling, training, anchor setup and optimizer work, exclude persistence, evaluation and probe passes, and subtract diagnostic-only shadow work. No FLOP matching or dedicated-device timing.

### Statistical gate

One preregistered comparison, 60 independent paired initialization/training/panel units, conditional on this synthetic generator. Each scoring panel contributes 64 independent prefix roots and eight related continuations per root. The 30,720 paired outcomes at step 150 are clustered by fit. Evaluation checkpoints, graph roots, depths and training arms add no independent fits. The same first 12 fit blocks also support recipe screening. No confirmation data were generated or opened.

* [FSI-01 bridge](evidence/fsi_result.json) reports suggestive development evidence. The descriptive 95% paired-cluster bootstrap interval is +33.49 to +46.24 pp. The one-sided lower bound is +8.27 pp, below the declared +10 pp. No exchangeability assertion or paired p-value. No sealed readout.
* The instantaneous global L2 norm of the frozen auxiliary parameter gradient sets the norm of a random spherical vector added to task gradients. This direction destroys performance. Its mean effect is −38.78 pp. The registered absolute maximum across 60 independent fits is 86.52 pp, a 95th percentile upper tolerance bound at 95.39% nominal coverage under iid sampling. It measures a disruptive control, a poor proxy for ordinary training variability. The registered calculation is retained.
* [EvalMath](evidence/gate.json) returns **TARGET_BELOW_EFFECT_FLOOR**, BLOCKED. Resolution is 1/512 per fit. Both the +20 pp design target and measured gain lie below the calibrated floor. With 64 prospective fit units the planning resolution is 95.49 pp. No finite sample reaches the target under that floor. Reasons are an unsealed development readout, target and pilot below the variation floor, and insufficient prospective power. Both strict commands exit 2. Before planning confirmation, redesign the dose control to separate damage from matched perturbation variation and calibrate on new fits. Never lower the floor retrospectively.

## Dose factorial, 12 paired screen fits per arm

Suffixes 1, 2 and 3 indicate task, frozen initial teacher and same-view EMA .02. Columns use the 12 common fits only. The last column compares every row with C1 at the smaller paired time to 150. Censored misses retain their event flags in [screen.csv](evidence/screen.csv). Each actual threshold uses a separate calibration panel.

| Arm | @150 | @300 | Hits /12 | Capped updates | Capped s | Fit s | Equal-time pp |
|---|---:|---:|---:|---:|---:|---:|---:|
| A1 AdamW | 6.54 | 61.28 | 8 | 281.2 | 4.451 | 4.741 | −14.24 |
| A2 | 10.25 | 96.68 | 12 | 197.9 | 3.696 | 5.764 | −27.67 |
| A3 | 10.58 | 95.36 | 12 | 212.5 | 4.083 | 5.714 | −27.23 |
| B1 Original Muon | 0.60 | 10.92 | 0 | 300 | 5.657 | 5.657 | −29.04 |
| B2 | 2.26 | 13.72 | 0 | 300 | 6.220 | 6.220 | −30.89 |
| B3 | 1.43 | 13.18 | 0 | 300 | 6.292 | 6.292 | −31.45 |
| C1 Global | 48.93 | 99.41 | 12 | 168.8 | 2.976 | 5.163 | 0 |
| C2 | 85.58 | 98.45 | 12 | 127.1 | 2.575 | 6.162 | +14.94 |
| C3 | 84.77 | 99.95 | 12 | 127.1 | 2.827 | 6.565 | +6.17 |
| D1 Matrix | 60.34 | 99.51 | 12 | 160.4 | 2.823 | 5.227 | +7.23 |
| D2 | 86.62 | 98.73 | 12 | 112.5 | 2.583 | 6.648 | +11.08 |
| D3 | 85.53 | 99.97 | 12 | 122.9 | 2.439 | 5.853 | +20.90 |
| E1 Adaptive | 18.38 | 94.12 | 12 | 212.5 | 3.932 | 5.525 | −12.01 |
| E2 | 63.36 | 98.19 | 12 | 150.0 | 3.466 | 6.907 | −11.60 |
| E3 | 49.89 | 97.51 | 12 | 164.6 | 3.294 | 6.157 | −4.77 |
| P1 Periodic | 19.92 | 93.75 | 12 | 210.4 | 3.542 | 5.058 | −7.01 |
| P2 | 70.08 | 98.63 | 12 | 145.8 | 3.141 | 6.131 | +0.03 |
| P3 | 61.08 | 98.23 | 12 | 152.1 | 3.388 | 6.663 | −19.12 |

C1−B1 is +48.32 pp at 150 and +29.04 pp at paired elapsed time. Relative to AdamW the gains are +42.38 and +14.24 pp. Frozen versus task improved by +36.65 pp on C and +3.71 pp on A at 150, an interaction of +32.94 pp. AdamW was still near the floor at that point and reached 96.68% with anchoring by 300. The interaction depends on where the learning curves are sampled.

### Live proposals

[geometry.py](geometry.py) uses FP32 state and five BF16 Newton–Schulz steps with momentum .95 and Nesterov. Only the 96×80 and 8×96 mixing matrices receive Muon. Every arm applies decay separately at base LR .003 and weight decay .01. TJ05 multiplied the Muon decay LR as well, so C isolates gradient dose with a slight change to that recipe. Frozen factors from [calibration](calibration.json) are 4.3090 globally or 5.9154 and 3.4123 by matrix. Adaptive multiplies the base direction by live bias-corrected AdamW RMS divided by its RMS plus 1e−12. Periodic retains moments every step and only recomputes factors at 1, 21, …, 281.

| Task arm | Median RMS ratios to live shadow, matrices 0 / 1 | Mean direction cosines 0 / 1 |
|---|---|---|
| B | 0.188 / 0.244 | .265 / .297 |
| C | 1.724 / 1.445 | .406 / .369 |
| D | 3.312 / 1.244 | .391 / .368 |
| E | 1.000 / 1.000 | .420 / .361 |
| P | 1.022 / 1.046 | .420 / .364 |

At step 150 the fixed calibrations often **overshot** live AdamW RMS. Exact matching reduced task accuracy by 30.55 pp vs C1. A larger step appears useful here, but direction and dose evolve on different trajectories. P and E both need 67,584 extra bytes for shadow moments. Optimizer tensor storage is 102,948 bytes vs C1's 35,364 and A1's 69,164, excluding temporary tensors, instrumentation and Python objects. Mean shadow moment and proposal time was 0.079 s per E1 fit and 0.038 s per P1 fit, excluding scaling. All sampled E ratios pass 2e−5 relative error. [Diagnostics](evidence/diagnostics.json) and the raw archive retain per-matrix spectra, cosine, stability and gradient records.

## Latent ablations and LA-Muon

In C, penalties use unit weight and mean reductions. Gains are relative to C1 at 150. Retention divides mean gain by the full frozen gain. The target also requires positive paired elapsed gain. The cache occupies 19,660,800 bytes per fit, includes construction and exactly reproduces all C2 checkpoint hashes across the 12 seeds.

| Penalty | Retained | Overhead | Equal-time pp | Pass |
|---|---:|---:|---:|---|
| Frozen | 100% | 19.34% | +14.94 | No |
| Activation L2 | 103.77% | 3.58% | +26.20 | Yes |
| Random projection of inputs | 104.26% | 6.76% | +39.53 | Yes |
| Cached frozen | 100% | 24.58% | −21.21 | No |
| Rank 2 of 8 | 34.24% | 17.29% | −5.91 | No |
| Hidden GELU only | 54.13% | 30.97% | −16.37 | No |
| Second loop only | 55.82% | 13.88% | +1.84 | No |
| First 100 steps | 96.80% | 9.12% | +19.22 | Yes |
| Competence decay | 99.07% | 17.53% | +19.42 | No |
| Covariance | 17.10% | 14.38% | +0.15 | No |
| Spectrum | 48.13% | 9.13% | +1.55 | No |

Noise was reserved as a competing control. Penalty scales differ, so failures at these settings cannot rule out a calibrated variant. Three of 11 eligible configurations passed. The fixed cheapest-pass rule chose L2. Frozen targets were unnecessary for this particular engineering target.

Joint C2 orthogonalizes the sum. Csplit orthogonalizes separate task and auxiliary streams, combines with their gradient-norm ratio and rescales to a third joint stream's RMS on the current trajectory. The remaining parameters still use joint AdamW. Csplit scored 50.8% vs 85.6% at 150 and lost 72.82 pp on their pairwise time comparison. In periodic Muon, full anchoring scored 70.1%, loop-only 24.3%, sketch-only 19.2%, competence decay 68.8% and the combination 12.7%. The elaborate combination did not earn further testing. All 34 arms are in [selection.json](evidence/selection.json).

### Out-of-selection development replication

| Arm | @150 | @300 | Updates to 50% | Seconds to 50% | Seconds to 300 |
|---|---:|---:|---:|---:|---:|
| C1 | 37.28% | 99.52% | 173.44 | 3.133 | 5.494 |
| C2 | 88.40% | 99.01% | 126.56 | 2.429 | 6.089 |
| L2 | 86.94% | 99.24% | 128.13 | 2.485 | 5.901 |

All 48 fits crossed. L2 retained **97.13%** with **7.40%** overhead. It won 15/16 fixed-update and 13/16 common-time comparisons, mean +49.66 and +41.32 pp. The latter is especially sensitive to scheduling and grid alignment. C2 gained +40.92 pp at equal time here vs +5.25 pp in the 60-seed study. This heterogeneity argues against quoting a single speedup.

![Fresh development replication](evidence/replicate.png)

## Recurrent-state evidence

At 150 (state probes just before the update), C2 vs C1 final-depth mean effective rank was 1.13 vs 2.39, spectral entropy 0.124 vs 0.839, mean covariance eigenvalue 0.113 vs 0.218 and successive-state RMS drift 0.448 vs 0.636. Median last local Jacobian top singular value was 2.43 vs 3.02. Median first-to-last state gradient RMS ratio was 1.37 vs 1.16. The rank drop runs against a simple compression-prevention story. Four training sequences supply covariance, one the full 64×64 local Jacobian, and the final-step task loss supplies gradients. Samples, spectra and drift are archived at 1, 75, 150, 225 and 300. These observations mix different levels of native skill.

Only 18/60 pairs met the prespecified calibration matching window. Mean absolute calibration gap was 1.56 pp. Replace the full cut-2 state, preserving native per-example Frobenius norm except for the knockout. Score a separate development panel.

| Arm | Native | Correct | Deranged | Deranged 2 | Independent | Zero |
|---|---:|---:|---:|---:|---:|---:|
| Frozen | 70.35 | 70.59 | 8.78 | 8.68 | 11.91 | 12.19 |
| Task | 69.14 | 68.80 | 9.40 | 9.24 | 11.85 | 8.79 |

The difference in correct-minus-deranged transfer is **+2.41 pp**, below 10 pp and below the largest observed absolute sham interaction (3.32 pp). Mean sham is +0.05 pp. Eighteen matches cannot calibrate a 95/95 bound. Interventions demonstrate useful state content in both arms. They do not identify a distinct causal anchoring mechanism.
