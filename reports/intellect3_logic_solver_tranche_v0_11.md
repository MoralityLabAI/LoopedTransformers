# INTELLECT-3 logic solver tranche v0.11

The frozen question-only Calcudoku policy passed **59/59** held-out rows under the recovered official verifier.

| Metric | Result |
| --- | ---: |
| official verifier reward | 1.0 |
| correct / rows | 59 / 59 |
| router accuracy | 1.0 |
| unsafe or unparseable outputs | 0 |
| evaluation target leakage | false |

The head normalizes the prompt's escaped newlines, parses the one-indexed arithmetic cages, and performs minimum-remaining-values search over a Latin square. It enforces distinct cage values and incrementally prunes sum, product, absolute-difference, and exact-ratio constraints. The resulting grid is emitted in the double-bracket row format consumed by the official verifier.

This adds one exact task family and brings cumulative exact official coverage to **14 of 29**. The full environment mastery claim remains open.

## Receipts

- Registration SHA-256: `03cd20d950bc4332f7dcdb141b2ab7a6a426c6f1b68ed7f1aaed4b51dcb19cbf`
- Frozen solver SHA-256: `d75831d00dd906a63a5af0dbddd070f1d4b438321574184b356ed341307ae635`
- Result SHA-256: `b0fbc3d898411f672495b8132f6ef0045b84945490b684eaaf56e292d35fd866`
- Focused-fixture correction commit: `bf3c5bb`
- Official parquet SHA-256: `91be0da16cec15ef67c6ec7e4de1371811344507df15d8a412077ce95dc39f41`
- Recovered environment commit: `36de2d0f79baff7150a758e3a44efd542accd040`
- Evaluation split SHA-256: `844808e6a45c51485e719f03c69f7679b03d54b3b13122397e08687a4b37f98d`
