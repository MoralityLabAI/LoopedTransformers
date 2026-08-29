# INTELLECT-3 logic solver tranche v0.10

The frozen question-only Survo policy passed **51/51** held-out rows under the recovered official verifier.

| Metric | Result |
| --- | ---: |
| official verifier reward | 1.0 |
| correct / rows | 51 / 51 |
| router accuracy | 1.0 |
| unsafe or unparseable outputs | 0 |
| evaluation target leakage | false |

The head parses the visible matrix and candidate-number multiset, preserves all givens and terminal sum cells, and performs multiset-aware search over the hidden cells. Row and column residuals are maintained incrementally and pruned against the minimum and maximum sums reachable from the remaining multiset. The resulting matrix is emitted in the Python code-block format consumed by the official verifier.

This adds one exact task family and brings cumulative exact official coverage to **13 of 29**. The full environment mastery claim remains open.

## Receipts

- Registration SHA-256: `de7d9c3d58922b274bfb52904e54071a65bbfff14d9af51032eb8a373ab826fe`
- Frozen implementation SHA-256: `728e46bf05af6a30d22d6d485535eba432e7dcdb77783db694e15863696981c6`
- Result SHA-256: `8c1c1e43b976ee19f4c801e70df3409ae9f8b1ab87d79c9f5257b81c5eae16dc`
- Official parquet SHA-256: `91be0da16cec15ef67c6ec7e4de1371811344507df15d8a412077ce95dc39f41`
- Recovered environment commit: `36de2d0f79baff7150a758e3a44efd542accd040`
- Evaluation split SHA-256: `844808e6a45c51485e719f03c69f7679b03d54b3b13122397e08687a4b37f98d`
