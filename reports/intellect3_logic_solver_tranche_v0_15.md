# INTELLECT-3 logic solver tranche v0.15

The frozen question-only Norinori policy passed **97/97** held-out rows under the recovered official verifier.

| Metric | Result |
| --- | ---: |
| official verifier reward | 1.0 |
| correct / rows | 97 / 97 |
| router accuracy | 1.0 |
| unsafe or unparseable outputs | 0 |
| evaluation target leakage | false |

The head parses the visible region grid, enumerates every horizontal and vertical domino, and selects a nonoverlapping subset. It covers both mandatory shadow cells, covers exactly two cells in every named region, and prevents edge contact between distinct dominoes. This deliberately satisfies the full stated semantics rather than relying on the verifier's omission of entirely uncovered regions.

This adds one exact task family and brings cumulative exact official coverage to **18 of 29**. The full environment mastery claim remains open.

## Receipts

- Registration SHA-256: `d691f80ab1ca35451ecec69bfaea7842243fe07aa6ad1eb3f74b7e28411cf7c9`
- Frozen implementation SHA-256: `e1257eec3f650ba36f589795a76c3f8174393aa24189e49baca4719dca7b9b06`
- Result SHA-256: `548a04a923de6d2b5110299e54ed0607865c7bf93f9d99e0067d7fc8799657a2`
- Official parquet SHA-256: `91be0da16cec15ef67c6ec7e4de1371811344507df15d8a412077ce95dc39f41`
- Recovered environment commit: `36de2d0f79baff7150a758e3a44efd542accd040`
- Evaluation split SHA-256: `844808e6a45c51485e719f03c69f7679b03d54b3b13122397e08687a4b37f98d`
