# INTELLECT-3 logic solver tranche v0.18

The frozen question-only Wordscapes policy passed **147/147** held-out rows under the recovered official verifier.

| Metric | Result |
| --- | ---: |
| official verifier reward | 1.0 |
| correct / rows | 147 / 147 |
| router accuracy | 1.0 |
| unsafe or unparseable outputs | 0 |
| evaluation target leakage | false |

The head parses the visible X/0 mask and the supplied across/down lists, enumerates direction-compatible contiguous placements, and solves their crossing-letter constraints. It prohibits same-direction overlap and requires every X cell to be covered by at least one word, including layouts with an empty across or down list.

This adds one exact task family and brings cumulative exact official coverage to **21 of 29**. The full environment mastery claim remains open.

## Receipts

- Registration SHA-256: `c7bd8471fb6712bce4c8ca376c502da282b3de0a2db0a5cde7d18a6a3e385d14`
- Frozen implementation SHA-256: `59b591a89826f63f0b316958264e75e3b5de524c8eb7c4f06337b80433f8c85a`
- Result SHA-256: `5eabfd9e522acd58c53a5c30812a0b32741b6e69371f77786bfd031d2aa4cbdf`
- Official parquet SHA-256: `91be0da16cec15ef67c6ec7e4de1371811344507df15d8a412077ce95dc39f41`
- Recovered environment commit: `36de2d0f79baff7150a758e3a44efd542accd040`
- Evaluation split SHA-256: `844808e6a45c51485e719f03c69f7679b03d54b3b13122397e08687a4b37f98d`
