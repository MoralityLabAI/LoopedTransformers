# INTELLECT-3 logic solver tranche v0.4

The frozen question-only Math Path policy passed **11/11** held-out rows under the recovered official verifier.

| Metric | Result |
| --- | ---: |
| official verifier reward | 1.0 |
| correct / rows | 11 / 11 |
| router accuracy | 1.0 |
| unsafe or unparseable outputs | 0 |
| evaluation target leakage | false |

The head identifies the visible equation, replaces unknown digits with symbolic leaves, parses the fixed operator and parenthesis tree, and propagates one digit-assignment witness per reachable integer. Division is restricted to exact nonzero integer division and modulo to nonzero divisors, matching the recovered generator semantics. It emits a satisfying fully parenthesized equation while preserving the visible fixed digits and operator order required by the official verifier.

This adds one exact task family and brings cumulative exact official coverage to **8 of 29**. The full environment mastery claim remains open.

## Receipts

- Registration SHA-256: `a3d0dc8246916882b34c77759e544315c8b1d6373fa82f94647f7d957c34a9e2`
- Frozen implementation SHA-256: `d06b8dd042f7d31109f7c1f9922f747fa317abfe09ef0c7167f96afcb85c0869`
- Result SHA-256: `07a3f7cf59011503caa172122f5466b1b3a6d8dd598cbc53392fb23f9e996ca1`
- Official parquet SHA-256: `91be0da16cec15ef67c6ec7e4de1371811344507df15d8a412077ce95dc39f41`
- Recovered environment commit: `36de2d0f79baff7150a758e3a44efd542accd040`
- Evaluation split SHA-256: `844808e6a45c51485e719f03c69f7679b03d54b3b13122397e08687a4b37f98d`
