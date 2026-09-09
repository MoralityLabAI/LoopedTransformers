# Specialist-value pilot v0.1 — evidence report

Decision: NO_GO_FOR_FROZEN_RECIPE.

This is a 36-question constructed-diagnostic screen, not an official INTELLECT-3 or ARC-AGI-2 score. It tests the frozen recipe, not the whole research direction.

## End-to-end results

| System | Correct / 36 | Wilson 95% interval |
| --- | ---: | --- |
| alone | 36/36 | 90.4%–100.0% |
| learned401 | 36/36 | 90.4%–100.0% |
| learned409 | 35/36 | 85.8%–99.5% |
| exact | 36/36 | 90.4%–100.0% |

Intervals are descriptive for this small constructed sample; they do not resolve heterogeneous-task or public-LLM exposure uncertainty.

## Learned capability before LLM correction

| Family | Learned 401 / 12 | Learned 409 / 12 | Exact / 12 |
| --- | ---: | ---: | ---: |
| boolean | 8 | 9 | 12 |
| web | 5 | 4 | 12 |
| math | 11 | 11 | 11 |

## Every family and structural stratum

| Family | Stratum | LLM-only / 4 | Assisted 401 / 4 | Assisted 409 / 4 | Exact-assisted / 4 |
| --- | --- | ---: | ---: | ---: | ---: |
| boolean | in_range | 4 | 4 | 3 | 4 |
| boolean | longer | 4 | 4 | 4 | 4 |
| boolean | composition | 4 | 4 | 4 | 4 |
| web | in_range | 4 | 4 | 4 | 4 |
| web | longer | 4 | 4 | 4 | 4 |
| web | composition | 4 | 4 | 4 | 4 |
| math | in_range | 4 | 4 | 4 | 4 |
| math | longer | 4 | 4 | 4 | 4 |
| math | composition | 4 | 4 | 4 | 4 |

## Frozen gates

- all_inference_batches_completed: PASS
- both_raw_specialists_11_of_12_every_family: FAIL
- both_assisted_seeds_at_least_10pp_above_llm: FAIL
- no_family_loses_more_than_one_to_llm: PASS
- both_assisted_seeds_match_or_exceed_exact: FAIL
- backend_latency_comparison_has_equal_or_better_correctness: FAIL
- both_backends_twice_as_fast_as_exact: FAIL

## Resources

- Six models, [22786] parameters each; 1,500 fixed steps per run, no model/seed selection.
- Training: 319.55 CPU seconds (0.089 hours), below the four-hour ceiling.
- Training wall time: 323.23 seconds. Maximum sampled RSS: 291.9 MiB.
- Twelve evaluation hook batches: 184.28 wall seconds.
- Measured evaluation token fields: {"cache_write_input_tokens": 0, "cached_input_tokens": 61696, "input_tokens": 168873, "output_tokens": 5478, "reasoning_output_tokens": 3934}.
- Backend elapsed seconds across all 36 cases: {"exact": 0.002071099996101111, "learned401": 0.34675440000228264, "learned409": 0.3204284999983429}.
- Paid API calls and pod launches: zero. Codex hooks consume the existing ChatGPT/Codex allowance.
- Token totals exclude this research conversation and two transport probes (27,294 input tokens and 16 output tokens reported across those probes). They are not total weekly consumption.
- Corpus-generation/setup time and failed-launch CPU time were not metered. Do not present training-only costs as complete end-to-end cost.

## Interpretation and boundaries

The LLM is the researcher/orchestrator. The six tiny models learned new supervised behavior from scratch: direct Boolean evaluation, parity-graph query classification, and Mathador action viability for search ranking. They were not asked to train other models.

Assisted arms receive one automatically invoked, fallible specialist answer. The LLM may correct it. This is forced specialist assistance, not learned tool selection; end-to-end correctness cannot by itself be attributed to the tiny model.

Boolean tasks exclude arithmetic/factual leaves. Web tasks exclude the defective optional quantified branch. Mathador uses safe binary-expression grammar and exact rational checking; both backends use the same 32-state search budget, differing only in action ranking. All three are restricted constructed diagnostics.

The Windows memory-monitor failure occurred before any optimizer update. Its repair and failed launch are preserved in docs/specialist_value_pilot_windows_amendment_v0_1.md; frozen data/model/optimizer settings were not changed.

Source audit counterexamples remain preserved. No official held-out rows, ARC queries, or previous learned gate tables were used. Training/validation/test question hashes are globally disjoint. Validation sets were frozen but not used for model selection. Structural diagnostic families are defined in the registration.

A NO-GO applies to this frozen small-model recipe and assistance interface. It is not proof that all learned specialists fail, that recurrence is useless, or that an LLM cannot design better training recipes. A positive screen would require a separately authorized larger confirmation study.

The runner uses the supported [Codex non-interactive interface](https://learn.chatgpt.com/docs/non-interactive-mode), following OpenAI Docs. Authenticated hook probes returned successfully; evaluation receipts retain all emitted events. No shell-tool event is permitted by the registered evaluator.

No automatic follow-up training or architecture sweep is authorized.

## Reproduction

Frozen registration: configs/specialist_value_pilot_v0_1.json. Main runner: research_gym/scripts/specialist_value_pilot_v0_1.py. Training uses specialist_value_pilot_windows_v0_1.py for corrected Windows RAM monitoring.

All outputs are exclusive-create; rerunning against existing artifact paths fails instead of overwriting evidence. Per-case backend/hook receipts, model checkpoints, corpus manifest and source hashes are in experiments/specialist_value_pilot_v0_1. Each completed training/evaluation step was committed separately.
