# LRES-04 / 04B: low-dimensional directional repair
2026-11-30. Exploratory synthetic graph-state qualification. No native transformer, FP-Solve, BPD attribution or LoopRes replication.

## Reproduction
From repo root:
```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiments/lres_cpu_pilot/directional.py --roots 8 --steps 160 --out directional_receipts.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiments/lres_cpu_pilot/robust.py --roots 8 --steps 160 --out robust_receipts.json
```
PyTorch 2.10.0+cpu, NumPy 2.3.5. Each run uses eight fresh seeds (410000..480000 and 610000..680000, respectively), distinct from LRES-03B/C. Within each root, graph-map splits are disjoint: 1024 train, 384 calibration, 512 test, balanced chain and branch-tree. Every clean core scores 100% at trained depth four. The learned core gets the exact adjacency pushforward as an input feature; the oracle explicitly uses that operator on the current state. This is a privileged structured proxy. Repair sees only the damaged proposal, current state and, for transport, graph edges. Calibration is teacher-forced; evaluation is open-loop. No test labels used by repair during inference.

All arms use 16 core calls per batch; wall/CPU budgets are not matched because dictionary work differs. Rank here is number of dictionary columns, an upper bound on the algebraic rank, not a verified matrix rank. Fit signed coefficients by ridge least squares (lambda 0.001, normalized Gram matrix), clip negative mass and renormalize. Transport columns are q-h followed by alternating normalized backward and forward transports of q, minus h. Ranked columns are q-h and centered one-hot atoms ordered by damaged-proposal score, excluding the current argmax. Random global uses a fixed zero-sum orthonormal basis. Random transport preserves q-h, then rotates the remaining 15 columns and truncates to matching width. At width 16 this is a change of coordinates of the full dictionary and essentially identical to transport, not an independent negative control. Shuffle targets within family, per phase. Fixed scalar chosen on calibration rollout accuracy then Brier; no test selection.

## LRES-04: phase-specific calibration on nominal mixture
Four-period mixed-direction fault from LRES-03C, active from pass five. Fit phases 5–8. Test nominal, one-phase rotation, and independent normalized random three-way mixtures. Final mixture distribution is unseen at calibration.

| Arm | Nominal | Phase shift | Random mixtures |
|---|---:|---:|---:|
| damaged | 15.14 | 15.79 | 11.60 |
| best fixed scalar | 15.62 | 13.98 | 9.34 |
| novel top proposal | 17.22 | 25.72 | 9.96 |
| scalar ridge (transport1) | 10.88 | 10.85 | 7.11 |
| transport2 | 18.11 | 15.11 | 15.37 |
| transport4 | 37.57 | 23.38 | 19.32 |
| transport8 | 65.56 | 39.36 | 27.01 |
| transport16 | 87.20 | 40.54 | 28.91 |
| ranked2 | 100 | 75.00 | 12.24 |
| ranked4 | 100 | 18.30 | 10.53 |
| ranked8 | 100 | 17.88 | 9.87 |
| ranked16 | 100 | 17.74 | 9.80 |
| random_global16 | 10.88 | 10.82 | 7.09 |
| random_transport8 | 16.71 | 15.97 | 11.24 |
| random_transport16 | 87.20 | 40.54 | 28.91 |
| transport16_shuffled | 3.92 | 5.08 | 4.47 |
| exact symbolic oracle | 100 | 100 | 100 |

Metric: mean exact state accuracy (%) across passes 5–16 and eight roots. At pass 16, nominal transport16 = 70.46% vs damaged 30.54%, ranked2 and ranked16 = 100%. Shifted-phase transport16 = 13.77% vs damaged 30.35%; random-mixture transport16 = 22.19% vs damaged 30.42%. Late macro gain does not imply endpoint gain. Nominal transport16 minus best fixed +71.57 pp, 8/8 roots; exploratory paired root-bootstrap interval [66.83,75.54] (10000 draws, seed 41); random mixtures +19.57 pp [17.56,21.59], 8/8. Graph transport rank 16 nominal mean evaluation CPU 27.35 ms per 512-map batch vs damaged 13.39 ms; rank 8 transport 20.98 ms. Training 2.463 CPU s, test evaluation 13.040 CPU s, excluding calibration.

## LRES-04B: exploratory pooled robustness calibration
Fresh eight roots, calibration independently samples variable mixtures at each map and pass 5–16; share coefficients across phases. Random-mixture test draws independent from calibration with same mixture distribution (not distribution shift). Nominal and shifted periodic faults are separate test regimes. Same ridge and fixed comparator selection.

| Arm | Nominal | Phase shift | Random mixtures |
|---|---:|---:|---:|
| damaged | 18.37 | 15.93 | 12.69 |
| best fixed | 17.34 | 13.90 | 12.71 |
| transport2 | 15.52 | 17.01 | 15.21 |
| transport4 | 24.36 | 27.49 | 21.02 |
| transport8 | 35.71 | 36.73 | 35.39 |
| transport16 | 33.82 | 35.53 | 32.65 |
| ranked2 | 7.17 | 11.66 | 7.73 |
| random_transport8 | 17.81 | 21.29 | 13.63 |
| transport8_shuffled | 4.06 | 3.87 | 4.42 |

Random mixture transport8 minus best fixed +22.69 pp [21.35,23.95], 8/8; minus random_transport8 +21.76 pp [19.65,23.98], 8/8. Endpoint d16 transport8 25.22%, damaged 32.10%; endpoint gate fails. Training 2.324 CPU s, test eval 10.501 CPU s. Both campaigns total 16 fits, 4.787 CPU s training and 23.542 CPU s test evaluation, excluding calibration. Because phase pooling and random-mixture exposure changed together on different roots, their individual effects are not identified.

## Interpretation and next gate
Unprojected linear repair minimizes ||Ua-d||^2 (or ridge counterpart); irreducible error under ordinary LS is ||(I-P_col(U))d||^2. Projection, off-manifold deployment and teacher-forced calibration alter downstream behavior; neither one-step loss nor average late accuracy guarantees endpoint accuracy. For graph-free ranking, in the ideal one-hot model two worlds may exchange target and overshoot nodes together with their mixture weights, yielding the same observed (h,q) but different targets. With equal prior probability and no other information a deterministic repair cannot be correct in both worlds. This illustrates why the nominal rank-2 solution depends on the scheduled mixture; it does not establish a measured bound for the learned core.

LRES-05 should use an on-policy calibration rollout or state-distribution augmentation on fresh roots, freeze hyperparameters before testing, compare matched-depth and actual equal-CPU budgets, record local directional alignment and trajectory survival. Require positive paired improvement on both late-macro and pass-16 endpoint over damaged and strongest calibration-selected fixed control, including random-mixture and held-out mixture-range regimes. Compare graph-free, graph-aware, randomized and shuffled controls; keep exact oracle separate. For native transformer work, replace explicit graph transport with accessible residual block features and verifier-derived progress labels, without oracle states at inference. Native weights, empirical Jacobians and full repository CI remain outstanding.
