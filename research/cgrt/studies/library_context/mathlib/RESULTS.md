# Mathlib retrieval benchmark

20 December 2026 · CPU development study · [Design](PLAN.md) · [Run instructions](README.md) · [All 147 ranks](scores.tsv)

**Use signature ordering followed by exact Lean checks.** It solved every development application in at most three attempts. Neither learned ranker reduced the number of checks. On this machine the symbolic ordering was also cheaper to compute.

## Actual proof applications

The extractor scanned 7,195 nonprivate, noninternal theorem declarations in 106 modules of [Mathlib v4.35.0](https://github.com/leanprover-community/mathlib4/tree/56a005855ea17e0b0958f73ec801ae140b0a1679). It found 264 distinct eligible caller and witness pairs in 58 calling modules. There were 4,502 candidate applications involving 1,695 distinct declarations. The largest serialized signature packet was 1,002 bytes. None exceeded the 3,584-byte input allowance.

We trained on 117 List, Set and Order cases and evaluated on 147 Finset, Multiset and Fintype cases. No calling or candidate module crossed the family split. The families can share transitive imports. The evaluation had 2,327 candidates and 21 distinct candidate modules. Eight evaluation queries had multiple valid answers. All correct applications were credited.

## How much work did exact search save?

Every method is allowed to continue until the kernel accepts a candidate. The first row scans the entire matching bucket in ascending name order until success. The second first sorts by the number of mismatched signature slots. The other rows use trained scores. The checker, candidates, argument order, scope and stopping rule stay fixed.

| Candidate order | First try | Within three | Final verified | Kernel checks | Mean reciprocal rank |
| --- | ---: | ---: | ---: | ---: | ---: |
| Name order | 16/147 | 50/147 | 147/147 | 1,204 | 0.2821 |
| Signature mismatches | 137/147 | 147/147 | 147/147 | 158 | 0.9649 |
| Trained LDT | 137/147 | 147/147 | 147/147 | 158 | 0.9649 |
| Trained scaffolded CGRT | 137/147 | 147/147 | 147/147 | 158 | 0.9649 |

Signature ordering reduced kernel checks by 86.9% relative to name order. All three informed orderings placed a valid theorem first on 93.2% of cases. Each reached 64/69 on Finset, 56/61 on Multiset and 17/17 on Fintype.

One instructive miss was `Finset.card_filter_powersetCard_subset`. The top three symbolic choices were `Finset.sdiff_eq_self_of_disjoint`, `Finset.union_sdiff_cancel_left` and `Finset.union_sdiff_cancel_right`. Only the third passed the kernel. Both trained policies also took three checks. This is why a signature match is useful for ordering but insufficient for admitting evidence.

## Costs and controls

Median ordering time in the first run was 10.4 µs for name order, 46.3 µs for signature order, 2.88 ms for the LDT and 15.92 ms for scaffolded CGRT. Timings include model feature assembly for learned orders. Median common SQLite input construction took 359 µs. Median kernel time per solved query in the separate Lean replay was 1.10 ms, 108 µs, 112 µs and 103 µs respectively. These are single-machine diagnostics. They exclude initial extraction, library loading and training. Kernel times include the repeated application checks through the first success. They do not measure a production service.

The LDT matched the symbolic first choice on every query. Scaffolded CGRT changed four first choices relative to signature ordering, winning one query and losing one. Reversing candidate enumeration changed four CGRT first choices and zero LDT first choices. Tied totals conceal these differences. EvalMath FSI-01 classified both paired comparisons as inconclusive. Strict preflight withheld confirmation. The small set of related candidate modules does not support a 95/95 sham calibration.

## Interpretation

A second complete extraction, fit and replay reproduced both checkpoint files, the loss curves, orders and score table byte for byte. All accepted packets and check counts agreed after excluding timing fields. Twelve tests passed across the original and Mathlib pipelines.

This is retrieval with a known imported module, unchanged original arguments, known expected type and at least one valid answer. The task favors direct matching. It measures neither unrestricted premise selection nor theorem proving from scratch. A passed check proves local applicability under the original context. It does not establish that a modified full proof would elaborate from source.

The practical next experiment is to remove the known module and compare how many candidates each method must examine across the import graph. Freeze a new family split first. Retain exact verification and include genuinely unsolvable searches before considering a learned serving path.
