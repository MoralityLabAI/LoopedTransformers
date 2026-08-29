# INTELLECT-3 logic solver tranche v0.13

The frozen question-only Number Wall policy passed **70/70** held-out rows under the recovered official verifier.

| Metric | Result |
| --- | ---: |
| official verifier reward | 1.0 |
| correct / rows | 70 / 70 |
| router accuracy | 1.0 |
| unsafe or unparseable outputs | 0 |
| evaluation target leakage | false |

The head parses the numbered seeds, enumerates every connected seed-containing shape of the required size without crossing another seed, and selects mutually disjoint, orthogonally separated shapes. The complement is accepted only when it contains no 2x2 wall block and no forbidden diagonal border between distinct islands, reproducing the official verifier geometry.

This adds one exact task family and brings cumulative exact official coverage to **16 of 29**. The full environment mastery claim remains open.

## Receipts

- Registration SHA-256: `d07d0a8ee0201feb61b4210e7f76edc3ce6a647a4698ea9840668d60902b4f0c`
- Frozen implementation SHA-256: `0122bda51e8277948b6f08bdc2574c6fed2e7ca1723ba3607c00d79b3d9cb3d6`
- Result SHA-256: `68319607a7dfb061af1490dfc2f5f84b4a63dcb1005895c9381827064219a347`
- Official parquet SHA-256: `91be0da16cec15ef67c6ec7e4de1371811344507df15d8a412077ce95dc39f41`
- Recovered environment commit: `36de2d0f79baff7150a758e3a44efd542accd040`
- Evaluation split SHA-256: `844808e6a45c51485e719f03c69f7679b03d54b3b13122397e08687a4b37f98d`
