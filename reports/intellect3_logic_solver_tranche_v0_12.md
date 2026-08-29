# INTELLECT-3 logic solver tranche v0.12

The frozen question-only Numbrix policy passed **63/63** held-out rows under the recovered official verifier.

| Metric | Result |
| --- | ---: |
| official verifier reward | 1.0 |
| correct / rows | 63 / 63 |
| router accuracy | 1.0 |
| unsafe or unparseable outputs | 0 |
| evaluation target leakage | false |

The head parses the visible clue grid and connects each consecutive pair of fixed-number clues with an exact-length simple orthogonal path. It excludes occupied and future-clue cells, prunes branches by endpoint Manhattan distance and parity, and backtracks across clue intervals when an early choice blocks a later interval. This handles both serpentine fallback grids and genuine random Hamiltonian paths.

This adds one exact task family and brings cumulative exact official coverage to **15 of 29**. The full environment mastery claim remains open.

## Receipts

- Registration SHA-256: `1aee540a4a1d59a796e1bab0be953a0738815efd65c618c53a423425d455bbef`
- Frozen implementation SHA-256: `bd2e46d25c93f49b57fb55e3166e59f7bdd9c431e4f5c1e7b58f5687b7b16cb9`
- Result SHA-256: `84e881eaee67147618796b6a0a778d5375ddff3e906960f2914eea58dbde12c7`
- Official parquet SHA-256: `91be0da16cec15ef67c6ec7e4de1371811344507df15d8a412077ce95dc39f41`
- Recovered environment commit: `36de2d0f79baff7150a758e3a44efd542accd040`
- Evaluation split SHA-256: `844808e6a45c51485e719f03c69f7679b03d54b3b13122397e08687a4b37f98d`
