# INTELLECT-3 logic solver tranche v0.14

The frozen question-only Arrow Maze policy passed **90/90** held-out rows under the recovered official verifier.

| Metric | Result |
| --- | ---: |
| official verifier reward | 1.0 |
| correct / rows | 90 / 90 |
| router accuracy | 1.0 |
| unsafe or unparseable outputs | 0 |
| evaluation target leakage | false |

The head parses the visible 5x5 maze and enumerates each number's legal eight-direction prefix-ray length patterns. It selects one pattern per number while enforcing compatible arrow assignments, explicit ray termination, all prefilled arrows, and exact coverage of every non-number cell.

This adds one exact task family and brings cumulative exact official coverage to **17 of 29**. The full environment mastery claim remains open.

## Receipts

- Registration SHA-256: `7348a88d8ae221641963e06655b4f1997c374e0cebf08a0c6a985628b84abcb1`
- Frozen implementation SHA-256: `ea22bdb08a9bef9304dae1f12d7fab51ebb06d25769404bd876213437b3dea86`
- Result SHA-256: `db9109f962293d75abb8750053928d9bffe46becc1918227fb723df31ae9ecbc`
- Official parquet SHA-256: `91be0da16cec15ef67c6ec7e4de1371811344507df15d8a412077ce95dc39f41`
- Recovered environment commit: `36de2d0f79baff7150a758e3a44efd542accd040`
- Evaluation split SHA-256: `844808e6a45c51485e719f03c69f7679b03d54b3b13122397e08687a4b37f98d`
