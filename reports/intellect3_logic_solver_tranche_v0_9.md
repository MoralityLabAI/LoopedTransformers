# INTELLECT-3 logic solver tranche v0.9

The frozen question-only Minesweeper policy passed **61/61** held-out rows under the recovered official verifier.

| Metric | Result |
| --- | ---: |
| official verifier reward | 1.0 |
| correct / rows | 61 / 61 |
| router accuracy | 1.0 |
| unsafe or unparseable outputs | 0 |
| evaluation target leakage | false |

The head parses the visible X/digit grid and reproduces the recovered generator's exact iterative closure: for each positive clue, when its currently unknown adjacent cells plus already marked adjacent mines equal the clue, all remaining unknown neighbors are marked. Iteration stops at the fixed point, and the sorted zero-indexed coordinates are emitted in the official tuple-list format.

This adds one exact task family and brings cumulative exact official coverage to **12 of 29**. The full environment mastery claim remains open.

## Receipts

- Registration SHA-256: `e37a95579448371f635be7b9e9db96cadbe2fa5f745a15abe067aba35e68c482`
- Frozen implementation SHA-256: `6e23376af6133505f9b50a3a0567f175729c480966f12dac73e103daa0247a3f`
- Result SHA-256: `57e48f064c4e0a2973df9b35e6127979bd9fff398457332fbc79c3b528d17bef`
- Official parquet SHA-256: `91be0da16cec15ef67c6ec7e4de1371811344507df15d8a412077ce95dc39f41`
- Recovered environment commit: `36de2d0f79baff7150a758e3a44efd542accd040`
- Evaluation split SHA-256: `844808e6a45c51485e719f03c69f7679b03d54b3b13122397e08687a4b37f98d`
