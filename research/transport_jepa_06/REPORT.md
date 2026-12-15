# TRANSPORT-JEPA-06 | Latent regularization and optimizer geometry

**Development finding.** A simple activation L2 penalty accelerated mid-training learning on both recurrent transformer sizes tested. Against the same globally calibrated Muon, the paired equal-time gain was **+18.16 percentage points at 117K** and **+15.98 at 1M**. These gains did not establish a general optimizer advantage. Original Muon was stronger at the final 1M checkpoint. Reversing the learned operation order nearly eliminated whole-world accuracy.

**Recommendation.** Keep DataGoblin unchanged. Retain post-normalization L2 as an experimental candidate for a properly gated pilot. EvalMath returned **TARGET_BELOW_EFFECT_FLOOR** on the single registered mixer primary. No confirmation data were opened. The [continuation plan](DATAGOBLIN.md) is dormant. No cloud or GPU training.

[Protocols](PROTOCOL.md) · [Reproduction](README.md) · [Full mixer results](MIXER.md) · [Journal](JOURNAL.md) · [Evidence index](SHA256SUMS)

## What survived

| Comparison on paired fits | Units | Fixed-update gain | Equal-time gain | Interpretation |
|---|---:|---:|---:|---|
| Frozen vs global task, mixer @150 | 60 | +39.87 pp | +5.25 pp | Below compute floor |
| Selected L2 vs global task, fresh mixer @150 | 16 | +49.66 | +41.32 | Retained 97.13% of frozen gain at 7.40% overhead |
| Selected L2 vs global task, 117K @300 | 12 | +14.80 | +18.16 | Won 12/12 on both measures |
| Selected L2 vs global task, 1M @300 | 8 | +13.93 | +15.98 | Won 8/8 on both measures |

In the 12-seed mixer screen, changing only matrix dose from original to global Muon gained 48.32 pp at update 150 and 29.04 pp at equal time. Exact live RMS matching underperformed the fixed multiplier. Neither sparse depth selection nor a rank-2 sketch preserved 80% of the frozen benefit. Joint orthogonalization outperformed separate processing. See the [factorial, signal controls and per-matrix audit](MIXER.md).

The primary sampled 60 fresh fit seeds with separate per-fit panels. Its 95/95 absolute noise-control bound was 86.52 pp, above both the observed 39.87 pp and targeted 20 pp. The gradient-norm-matched noise direction was harmful. [EvalMath](evidence/gate.json) blocked for an unsealed readout, insufficient power and both effects below the variation floor. [FSI-01](evidence/fsi_result.json) reports suggestive, with a one-sided lower bound of 8.27 pp below the 10 pp minimum. Both strict exits were 2. More repeats alone cannot resolve this calibration. A less destructive competing control needs independent calibration. All other comparisons are descriptive.

## Scaling results

Each fit used one shared four-head block for three recurrent steps. The learned model reads tokenized tables without an explicit routing operator. All six tasks received equal exposure. Every completed fit had 600 updates, 259,200 token presentations and identical comparison budgets. Independent scalar interpretation reproduced 100% of the generated panel labels. That is a structural ceiling over sampled inputs. See [design](TRANSFER.md) and [normalization amendment](SENSITIVITY.md).

![Paired transformer learning curves](evidence/transfer.png)

Accuracy is the unweighted mean of six whole-world exact accuracies. Each task has 64 worlds per development panel. A fit seed is the unit, with shared examples, initialization and evaluation within each block. Equal time uses each pair's smaller cumulative training time to 300 and the latest completed 50-update checkpoints. The last two columns use separate eight-node and five-step panels after 600 updates. Entries are percentages except the equal-time difference in points.

| Parameters | Objective | @300 | Equal-time vs global | @600 | Size 8 | Depth 5 |
|---|---|---:|---:|---:|---:|---:|
| 116,741 | AdamW | 15.78 | −24.91 | 69.70 | 64.50 | 48.29 |
| | Original Muon | 25.17 | −31.12 | 61.05 | 55.25 | 34.35 |
| | Global Muon | 67.53 | 0 | 90.43 | 86.55 | 59.79 |
| | Global + L2 | 82.34 | +18.16 | 94.05 | 89.87 | 75.11 |
| | Global + frozen | 73.70 | −0.78 | 89.50 | 85.33 | 67.45 |
| | Global + pre-norm L2 | 47.16 | −16.67 | 73.50 | 67.49 | 0.93 |
| 1,013,765 | AdamW | 43.03 | −6.35 | 55.86 | 50.52 | 46.06 |
| | Original Muon | 52.02 | −28.42 | 90.10 | 86.59 | 57.91 |
| | Global Muon | 69.99 | 0 | 83.43 | 77.54 | 58.95 |
| | Global + L2 | 83.92 | +15.98 | 84.38 | 80.83 | 66.47 |
| | Global + frozen | 84.44 | +2.15 | 86.13 | 81.54 | 65.20 |
| | Global + pre-norm L2 | 59.64 | −16.05 | 65.62 | 60.09 | 2.67 |

The L2 fixed-update paired SD was 5.40 pp at 117K and 3.59 pp at 1M. Terminal 1M gains are uneven. Modular arithmetic rose from 78.9% to 94.5%, while deduction fell from 52.1% to 43.9% and reachability from 74.4% to 69.1%. Binding and hop reached 100%. Composition scored 98.6% in distribution and **0%** in reversed order. At 117K the corresponding pair was 99.9% and 0.26%. Perfect copying on one task does not establish algorithmic generalization. Per-task scores and token diagnostics are in [117K](evidence/96.json) and [1M](evidence/288.json).

### Measured CPU cost

| Width | Arm | Hits | Capped updates | Capped seconds | Fit seconds | Tokens/s | Sampled RSS MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| 96 | AdamW | 12/12 | 475 | 9.83 | 12.24 | 21,169 | 342 |
| | Original | 10/12 | 579.2 | 14.50 | 15.07 | 17,202 | 347 |
| | Global | 12/12 | 233.3 | 6.55 | 16.36 | 15,843 | 347 |
| | L2 | 12/12 | 204.2 | 5.12 | 15.27 | 16,975 | 341 |
| | Frozen | 12/12 | 250 | 7.34 | 17.39 | 14,906 | 342 |
| | Pre-norm | 12/12 | 345.8 | 8.66 | 14.57 | 17,791 | 348 |
| 288 | AdamW | 8/8 | 393.8 | 29.89 | 45.37 | 5,713 | 391 |
| | Original | 8/8 | 312.5 | 42.08 | 80.38 | 3,225 | 381 |
| | Global | 8/8 | 150 | 20.54 | 81.31 | 3,188 | 382 |
| | L2 | 8/8 | 150 | 20.81 | 81.94 | 3,163 | 354 |
| | Frozen | 8/8 | 150 | 24.90 | 102.38 | 2,532 | 362 |
| | Pre-norm | 8/8 | 268.8 | 37.88 | 87.40 | 2,966 | 363 |

Competence means ≥50% on the calibration panel. Misses are right-censored at 600. At 1M the L2 mid-budget gain did **not** shorten mean time to first competence. Four CPU workers shared the host. Apparent negative overhead at 117K is consistent with timing variation. The step grid can magnify small differences. RSS is the maximum sampled process working set including diagnostics. No VRAM measurements are available. At 1M optimizer tensors occupied 4,128,872 bytes for the Muon hybrid vs 8,110,200 for AdamW, excluding temporary and instrumentation buffers. No completed runs had nonfinite recorded losses.

## Mechanistic limits

At initialization, post-normalization L2 delivered roughly 0.000035 gradient norm to recurrent matrices versus 2.06–2.33 before normalization at the two tested scales. The layer's trainable affine coefficients still received gradients. Moving the tap before normalization severely hurt depth transfer. This suggests testing affine-only penalties next. It does not establish mediation. See [tap probe](evidence/taps.json).

Competence matching used disjoint calibration panels and full norm-matched cut-2 replacement. The correct-minus-deranged interaction was +2.41 pp on the mixer (18 eligible pairs), +9.18 pp on 117K (12) and +2.08 pp on 1M (8). All miss the 10 pp minimum. At 1M L2, correct, wrong, second wrong, independent and zero scores were 77.28%, 11.85%, 12.96%, 7.55% and 2.21%. Row equivariance structurally favors aligned donors. The 1M maximum absolute sham interaction was 4.17 pp. No matched subset supports a 95/95 tolerance bound. State geometry and gradient propagation remain observational.

**Scope.** The user requested an early wrap-up. The 720 complete TJ06 fits include 552 mixer fits, 48 fresh replications and 72 + 48 transformer fits. Four interrupted 1M records are separate. The 5M campaign, expanded L2 interaction and CUDA work remain unrun. The two complete TJ05 replays agree excluding times and match all published evidence. The original timing-inclusive receipt is unavailable. No unique causal mechanism, population confirmation or DataGoblin continuation is claimed.
