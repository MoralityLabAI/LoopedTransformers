# INTELLECT-3 logic solver tranche v0.7

The preregistered full-family Futoshiki claim **failed** because most official instances are mathematically unsatisfiable. The frozen question-only solver passed every satisfiable row: **86/86 training** and **30/30 heldout**.

| Heldout metric | Result |
| --- | ---: |
| official verifier reward | 0.2097902097902098 |
| correct / all rows | 30 / 143 |
| correct / satisfiable rows | 30 / 30 |
| unsatisfiable rows | 113 / 143 |
| router accuracy | 1.0 |
| evaluation target leakage | false |

The recovered generator constructs a valid Latin grid, then samples inequality signs independently without checking them against that grid or against the visible givens. Complete finite CSP search proves that 485/571 training rows and 113/143 heldout rows have no completion. Because the official verifier requires those random inequalities, no response can earn reward on those rows.

The head itself parses the visible grid and inequalities and uses minimum-remaining-values Latin-square search with incident-inequality propagation. Its 116/116 result over all scoreable rows establishes exact scoreable-subset coverage, but Futoshiki does **not** count as a mastered official task. Cumulative exact full-task coverage remains **10 of 29**.

## Receipts

- Registration SHA-256: `4bc48be5e39e4c45dee0f60c04f83cfb83c05de9e14fd249c4020a1b179e0664`
- Frozen implementation SHA-256: `11f31f1b0671cfc58e27f552a573779cea01464aeb6b6de91a3474f3a49e1a56`
- Result SHA-256: `2b959e1f51efdac8888d2e29ae4bc52d99572fa9f79b8901c1a989b3514f7e75`
- Official parquet SHA-256: `91be0da16cec15ef67c6ec7e4de1371811344507df15d8a412077ce95dc39f41`
- Recovered environment commit: `36de2d0f79baff7150a758e3a44efd542accd040`
- Evaluation split SHA-256: `844808e6a45c51485e719f03c69f7679b03d54b3b13122397e08687a4b37f98d`
