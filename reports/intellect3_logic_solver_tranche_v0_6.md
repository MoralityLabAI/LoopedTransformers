# INTELLECT-3 logic solver tranche v0.6

The frozen question-only Sudoku policy passed **57/57** held-out rows under the recovered official verifier.

| Metric | Result |
| --- | ---: |
| official verifier reward | 1.0 |
| correct / rows | 57 / 57 |
| router accuracy | 1.0 |
| unsafe or unparseable outputs | 0 |
| evaluation target leakage | false |

The head parses the nine visible digit/X rows, validates the givens, and performs deterministic minimum-remaining-values search over row, column, and 3x3-box candidate sets. It emits a valid completion consistent with every visible given in the Python tuple format consumed by the official verifier.

This adds one exact task family and brings cumulative exact official coverage to **10 of 29**. The full environment mastery claim remains open.

## Receipts

- Registration SHA-256: `4d819bbc05d72f7f4bf9fb7d22cdc7bf872daa1e8a57848f1a75557e5dd9c9e3`
- Frozen implementation SHA-256: `a2c1f908ba651a6ef6143805e62b59f3b92f3ad48e2ee148be02115ddf04c2ec`
- Result SHA-256: `11074857e601fb83c610b5d10bba9b8fc756a4ed3e932b35232e32309457ba23`
- Official parquet SHA-256: `91be0da16cec15ef67c6ec7e4de1371811344507df15d8a412077ce95dc39f41`
- Recovered environment commit: `36de2d0f79baff7150a758e3a44efd542accd040`
- Evaluation split SHA-256: `844808e6a45c51485e719f03c69f7679b03d54b3b13122397e08687a4b37f98d`
