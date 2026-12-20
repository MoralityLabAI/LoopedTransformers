# Result-type priority on 600 fresh Mathlib proofs

21 December 2026 · [Frozen plan](PLAN.md) · [Reproduction](README.md) · [Per-proof ranks](ranks.tsv)

**Keep result-type priority as the default symbolic lookup.** It took fewer checks on three queries and more on none compared with counting matches alone. It required one extra search beyond the first result compared with the LDT. All four methods found the same verified answer on every query. The LDT used the fewest checks.

## Main result

| Order before exact verification | First valid | Within three | Total checks | Worst rank | Mean reciprocal rank |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original match count | 516/600 (86.0%) | 586 | 1,231 | 389 | 0.9197 |
| **Result-type tie-break** | **518/600 (86.3%)** | **587** | **795** | **49** | **0.9222** |
| Frozen LDT | 519/600 (86.5%) | 588 | 747 | 28 | 0.9238 |
| Frozen scaffolded CGRT | 516/600 (86.0%) | 586 | 1,231 | 389 | 0.9197 |

The rules agreed on the number of checks for 597 of 600 applications. Three callers explain the entire difference.

| Caller | Original | Result priority | LDT | CGRT |
| --- | ---: | ---: | ---: | ---: |
| `RelSeries.last_tail` | 389 | 1 | 1 | 389 |
| `RelHom.coe_fn_injective` | 96 | 49 | 1 | 96 |
| `WithTop.untop_lt_iff` | 2 | 1 | 1 | 2 |

The tie-break saved 436 checks (35.4%). The first of those callers supplied 388 of the savings. Removing it leaves 794 versus 842 checks, a 5.7% reduction below the 10% practical threshold. The entire LDT advantage over result priority came from the second caller. Counting checks is a work measure. The corresponding cumulative kernel times were about 614 ms for count-only and 604 ms for result priority. A comparable reduction in latency has not been demonstrated.

Lean checked all 2,400 selected applications. On 57 queries all methods found a valid replacement ahead of the historical head. If exact historical identity were required, first-try counts would be 467, 469, 470 and 467 in table order. The largest accepted signature packet measured 1,500 bytes before the 512-byte reserve.

## What was held out

The sampling rule and symbolic priority were committed in fd630c1 before the fresh run. The 100 selected Data, Logic and Order modules excluded all 106 original source modules. The extractor found 5,587 eligible sites across 99 modules. Mathlib.Order.Defs.Unbundled contributed none. After excluding prior names in either role and previous or repeated query shapes, the frozen sample contained 347 Order, 215 Data and 38 Logic calls. Commit d72af2f pinned the [site digest](sites.sha256) before ranking.

The existing public catalog was shared. The applications are new to the study, while their declarations could already appear among earlier candidates. Both original checkpoints reproduced all eight arity tables exactly. No fitting or tuning used the fresh cases.

The four methods ranked the same 7,215,381 candidate applications. Each query searched 615–18,657 names across the global index. The required module was unknown. The 420 candidate modules needed for replay were determined only after ranking. The audit reconstructed each full order and matched every checked prefix and packet. As in the original study, the input includes arguments, universe count and expected type, and a known valid answer exists. This tests local substitution in real proofs.

## Evidence limits

The result-priority first-choice advantage over count-only was 0.33 percentage points. It was 0.17 points behind the LDT. All three EvalMath FSI-01 comparisons were inconclusive after grouping by 99 caller modules. Shared imports make independence uncertain, and the five-point improvement threshold was not met. The default is an engineering choice based on the deterministic rule and the observed cost of difficult cases. These measurements do not establish a general accuracy advantage.

The LF-normalized TSV SHA-256 is `df9caf864684312e16994b018193b56a09fc38d53bdf33ddc46be3a7621c4302`.
