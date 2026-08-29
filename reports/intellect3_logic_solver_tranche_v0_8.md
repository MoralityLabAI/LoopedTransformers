# INTELLECT-3 logic solver tranche v0.8

The frozen question-only Kukurasu policy passed **48/48** held-out rows under the recovered official verifier.

| Metric | Result |
| --- | ---: |
| official verifier reward | 1.0 |
| correct / rows | 48 / 48 |
| router accuracy | 1.0 |
| unsafe or unparseable outputs | 0 |
| evaluation target leakage | false |

The head parses the visible weighted row and column sums, enumerates each row's reachable binary patterns, and searches those patterns while maintaining and pruning one-indexed row-weighted column residuals. It emits an arbitrary satisfying JSON grid containing only string values `"1"` and `"X"`, as required by the official verifier.

This adds one exact task family and brings cumulative exact official coverage to **11 of 29**. The full environment mastery claim remains open.

## Receipts

- Registration SHA-256: `2cff5f09aec5ad4256a326da472b7ccd44daef19a3208bf88eb357f07cff3f31`
- Frozen implementation SHA-256: `e5c1d47881d8333b832358bc8b6851c623a90638e1476d70723c3a61c71b6ff0`
- Result SHA-256: `8d785adbfe997eb2011e4653cd05ac61751a0cc879ac675d5e80c27731d5184d`
- Official parquet SHA-256: `91be0da16cec15ef67c6ec7e4de1371811344507df15d8a412077ce95dc39f41`
- Recovered environment commit: `36de2d0f79baff7150a758e3a44efd542accd040`
- Evaluation split SHA-256: `844808e6a45c51485e719f03c69f7679b03d54b3b13122397e08687a4b37f98d`
