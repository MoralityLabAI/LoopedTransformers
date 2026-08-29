# INTELLECT-3 logic solver tranche v0.17

The frozen question-only Space Reasoning Tree policy passed **44/44** held-out rows under the recovered official verifier.

| Metric | Result |
| --- | ---: |
| official verifier reward | 1.0 |
| correct / rows | 44 / 44 |
| router accuracy | 1.0 |
| unsafe or unparseable outputs | 0 |
| evaluation target leakage | false |

The head reconstructs only the queried node's local family structure from complete visible child and grandchild lists. It uses multiset subtraction when a complete grandchild list is present—preserving duplicate object labels at distinct nodes—and falls back to explicit parent/grandparent traversal when needed, while ignoring unrelated distractor facts.

This adds one exact task family and brings cumulative exact official coverage to **20 of 29**. The full environment mastery claim remains open.

## Receipts

- Registration SHA-256: `5ead1a6526280977a4a57ab4eaee10406fdd0d26c52a71ccd578deeb7fd4cb3b`
- Frozen implementation SHA-256: `65f0d345d17bd82c9c40dbfe927a99ba46daca3e142e004ec376582aeae5ba4f`
- Result SHA-256: `619a78aa67aacabdbb9ffeb9cc2706217dc618cc0a44c630e5ad2135f5630a46`
- Official parquet SHA-256: `91be0da16cec15ef67c6ec7e4de1371811344507df15d8a412077ce95dc39f41`
- Recovered environment commit: `36de2d0f79baff7150a758e3a44efd542accd040`
- Evaluation split SHA-256: `844808e6a45c51485e719f03c69f7679b03d54b3b13122397e08687a4b37f98d`
