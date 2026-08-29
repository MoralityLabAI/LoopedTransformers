# INTELLECT-3 logic solver tranche v0.19

The frozen question-only Zebra Puzzle policy passed **187/187** held-out rows under the recovered official verifier.

| Metric | Result |
| --- | ---: |
| official verifier reward | 1.0 |
| correct / rows | 187 / 187 |
| router accuracy | 1.0 |
| unsafe or unparseable outputs | 0 |
| evaluation target leakage | false |

The head parses the requested answer fields, category values, and natural-language clues into equality, ordering, distance, and fixed-position constraints. It then solves an all-different position CSP and renders only the requested fields in verifier-compatible form.

This adds one exact task family and brings cumulative exact official coverage to **22 of 29**. The full environment mastery claim remains open.

## Receipts

- Registration SHA-256: `7ab9de236a0b97cac1a8246c27e18b8dbd8f689e541b8bec2d3b255de4c55244`
- Frozen implementation SHA-256: `56bb0a9a874843a3f07e4b4590b803b13cc91883d4fd2ec2b9ba52792d3e9c31`
- Result SHA-256: `73d2d4bb352a8a3875050b310dbcb79e6e7cded7c0d70fc53856a5974cac774c`
- Official parquet SHA-256: `91be0da16cec15ef67c6ec7e4de1371811344507df15d8a412077ce95dc39f41`
- Recovered environment commit: `36de2d0f79baff7150a758e3a44efd542accd040`
- Evaluation split SHA-256: `844808e6a45c51485e719f03c69f7679b03d54b3b13122397e08687a4b37f98d`
