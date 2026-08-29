# INTELLECT-3 logic solver tranche v0.5

The frozen question-only Campsite policy passed **22/22** held-out rows under the recovered official verifier.

| Metric | Result |
| --- | ---: |
| official verifier reward | 1.0 |
| correct / rows | 22 / 22 |
| router accuracy | 1.0 |
| unsafe or unparseable outputs | 0 |
| evaluation target leakage | false |

The head parses the visible tree grid and row/column tent constraints, constructs row-wise tent combinations, prunes by remaining column capacity and king-move nonadjacency, and accepts a completed grid only when its tents admit a perfect orthogonal matching to the trees. It returns an arbitrary satisfying grid in the Python-list format consumed by the official verifier.

This adds one exact task family and brings cumulative exact official coverage to **9 of 29**. The full environment mastery claim remains open.

## Receipts

- Registration SHA-256: `a03d8c8d9c7c87dd04fe44c37ba5b5fc4fd5da279a2f527f6c171616ffde7bea`
- Frozen implementation SHA-256: `0c73d27493a3d4a3248356af36528cc7aa7a7f9c07cd74aa2f1474f1d7992458`
- Result SHA-256: `b3530f7400db1f07253fe9f94cfc482491db7d987f364c687490069ebf575ac7`
- Official parquet SHA-256: `91be0da16cec15ef67c6ec7e4de1371811344507df15d8a412077ce95dc39f41`
- Recovered environment commit: `36de2d0f79baff7150a758e3a44efd542accd040`
- Evaluation split SHA-256: `844808e6a45c51485e719f03c69f7679b03d54b3b13122397e08687a4b37f98d`
