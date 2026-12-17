# LRES-05: trajectory-aware frozen-core repair
2026-11-30. Exploratory CPU graph-state proxy. No native transformer or FP-Solve experiment.

## Reproduce
From repository root:
```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiments/lres_cpu_pilot/trajectory.py --roots 4 --opt-steps 12 --out trajectory_receipts.json
```
PyTorch 2.10.0+cpu. Four fresh root seeds 810000..840000, 1024 train / 384 calibration / 512 test maps per root. Calibration split into 256 fit maps and 128 selection maps before fitting. Each core receives exact adjacency pushforward as a feature, learns 160 steps with intermediate supervision through four recurrent passes and achieves 100% pass-4 accuracy. Faults begin at pass five. Test arms use 16 core calls each, including stopping/discard controls; no matched CPU budget, no native BPD attribution or empirical Jacobian measurements. Rank means dictionary width. No target or clean proposal input to repair at inference, except separately labelled symbolic oracle. Graph edges available to transport.

Fit on independently varying fault mixtures (.15+.55*uniform, normalized three-way weights); hold out same-distribution draws, original nominal phase schedule, one-phase rotation, and more extreme normalized square(uniform)+.025 weights. Same test maps across arms and scenarios, independently generated mixture weights for random regimes. Initial one-step ridge fits exact progress; on-policy ridge performs six refits on own rollout states with ridge .01, refit norm cap 4 and 50% coefficient averaging (initial teacher coefficients are not norm capped). Adaptive policy uses intercept, h-dot-q, max(q), max(h) as features for eight signed dictionary coefficients (32 parameters). Unrolled optimizer: 12 Adam steps, batch 48, lr .025, gradient clip 1, coefficient clip +/-4, equal weight trajectory-average and endpoint Brier losses, .002 squared coefficient penalty. Choose best checkpoint by validation mean of late accuracy and endpoint, tie-break mean Brier. Random rotation uses rank-matched transport columns and same optimizer settings. Shuffled targets independently permuted within family on fit and selection maps, initialized with damaged proposal instead of true-label ridge; initialization is therefore not matched to the trained-label arm. Greedy residual selection is a BPD-inspired surrogate, not BPD; selects eight of 16 transport columns by squared normalized residual correlation and uses full dictionary computation at inference. Same columns [0,1,4,3,2,8,10,7] selected on all four roots. Validation selects adaptive on every root. Fixed scalar selects alpha=1 on every root.

An earlier 8-root/24-step campaign timed out after seven roots printed metrics; full receipts were not written, so excluded from quantitative claims. A 1-root/12-step smoke run led to the smaller receipt-backed campaign; root zero is shared with smoke, so results are exploratory, not locked confirmation. Per-root receipt checkpoints now written. All quantitative results below are from the four completed receipts.

## Results
Each pair is exact accuracy (%) averaged over passes 5–16 / exact accuracy at pass 16, with equal root weights.

| Arm | Nominal | Phase shift | Random mixtures | Range shift |
|---|---:|---:|---:|---:|
| damaged | 11.53 / 31.25 | 14.77 / 31.10 | 10.98 / 31.20 | 14.98 / 31.10 |
| fixed | 11.53 / 31.25 | 14.77 / 31.10 | 10.98 / 31.20 | 14.98 / 31.10 |
| novel_top | 17.18 / 3.96 | 25.65 / 5.47 | 9.92 / 6.93 | 9.92 / 6.93 |
| teacher | 32.95 / 23.54 | 33.04 / 20.17 | 34.44 / 23.78 | 26.34 / 15.14 |
| onpolicy ridge | 48.08 / 21.00 | 41.55 / 24.27 | 37.27 / 24.61 | 27.56 / 21.09 |
| trajectory | 35.66 / 63.28 | 36.49 / 60.45 | 35.24 / 51.22 | 24.37 / 24.85 |
| adaptive | 51.79 / 51.86 | 38.42 / 48.54 | 43.49 / 61.04 | 23.97 / 28.81 |
| greedy selected trajectory | 31.64 / 31.30 | 32.33 / 31.30 | 27.81 / 31.30 | 20.38 / 31.30 |
| random trajectory | 10.18 / 31.30 | 11.09 / 31.30 | 9.87 / 31.30 | 10.53 / 31.25 |
| shuffled trajectory | 11.17 / 14.75 | 15.71 / 16.31 | 9.97 / 14.94 | 13.24 / 15.33 |
| oracle | 100 / 100 | 100 / 100 | 100 / 100 | 100 / 100 |

Random mixtures: adaptive minus damaged endpoint +29.83 pp (root deltas +26.17,+32.42,+31.64,+29.10), late +32.51 pp (all roots positive). Range shift adaptive minus damaged endpoint -2.29 pp (two positive, two negative). Adaptive all-pass survival is 0.83% on random mixtures and 0.10% on range shift. This is an endpoint improvement, not reliable state-by-state traversal. Nominal and phase-shift adaptive endpoint improves on only three of four roots. Training 1.279 CPU s, fitting 5.581 CPU s, recorded test rollout 5.390 CPU s. Random-mixture mean batch rollout CPU: damaged 13.31 ms, teacher 20.90 ms, adaptive 22.87 ms; ratios not reliable latency benchmarks. No confidence claim from four exploratory roots.

## Decision
Partial pass for matched-core-call in-distribution macro and endpoint accuracy; range-shift endpoint and trajectory survival gates fail. Full equal-CPU budget experiment and independent locked confirmation remain outstanding. Native transformer promotion stays blocked.

## Next LRES-06
Use an independent seed range, broaden calibration to a registered mixture family including both interior and near-corner regimes, compare robust worst-group/CVaR trajectory objectives with uniform loss. Treat both final state and full path survival as primary endpoints. Add local displacement alignment and empirical Jacobian amplification along deployed trajectories, coefficient norm/step constraints, and actual timed budget controls (including dictionary construction). Select only using held-out calibration maps, freeze before test; compare adaptive vs static and rank-matched random with identical initialization and optimizer budget. Require positive paired macro and final-pass gain in every regime and measure recovery time after a mistaken state. Keep exact graph oracle separate. Native block-level work requires replacing graph transport with accessible residual features and verifier-based progress supervision.
