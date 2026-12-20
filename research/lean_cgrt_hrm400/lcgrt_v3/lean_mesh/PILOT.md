# Lean premise mesh · development pilot

**The useful result is a cheaper way to ask the 27B model for help.** The routed cascade used 2,468 model tokens across six development theorems, down from 12,063 for the always-on mesh controller. Both certified the same two proofs. A lexical baseline without a language model also solved those two. On a separate contraction example, the routed cascade needed one model call to finish a proof that the small workers missed.

These observations support trying selective escalation on harder, unseen material. The experiment establishes neither an advantage over TRM nor a mathematical breakthrough.

## How the contraction proof worked

The input was a statement about two maps on a metric space. Suppose the adapter is Lipschitz with constant `a`, the core is Lipschitz with constant `b`, and `b * a < 1`. Their composition is then contracting with constant `b * a`. Lean 4.33.1 accepted the following proof in Mathlib.

```lean
import Mathlib
open scoped NNReal

theorem stabilized_loop_contracts {X : Type*} [MetricSpace X] {a b : ℝ≥0}
    (adapter core : X → X) (ha : LipschitzWith a adapter)
    (hc : LipschitzWith b core) (h : b * a < 1) :
    ContractingWith (b * a) (core ∘ adapter) := by
  constructor
  exact h
  exact LipschitzWith.comp hc ha
```

The small worker proposed `constructor`. The host saw that the first subgoal matched the type of `h` and used `exact h`. After Lean rejected `rw [hc]`, the 27B controller selected the TRM-style worker for fallback and supplied the final composition step itself. The accepted source, including its axiom check, has SHA-256 `841e3ee03a8d9d24ba21daf94793fd254778d8e005ef1fc33032a1e305143430`. Lean reported only `propext`, `Classical.choice` and `Quot.sound`.

A bound on the adapter alone leaves the core's Lipschitz constant unknown. This theorem supplies a sufficient condition. Establishing that condition for the trained loop, with its normalization and residual paths, remains open.

| Contraction example · 40-attempt cap | Certified | Attempts | 27B calls | 27B tokens |
|---|---:|---:|---:|---:|
| Mesh with LDT filter | No | 40 | 0 | 0 |
| Raw 27B | No | 40 | 6 | 1,714 |
| 27B with lexical retrieval | No | 30 | 3 | 2,131 |
| 27B with mesh routing | Yes | 8 | 3 | 1,529 |
| Lexical cascade | No | 40 | 1 | 711 |
| Mesh cascade | No | 40 | 1 | 477 |
| Routed mesh cascade | Yes | 4 | 1 | 522 |

The original cascade used `assumption` and reached the final subgoal, where the model suggested only `exact hc`. The routed revision preserved the hypothesis name and restored the worker-selection prompt after observing this failure. Both the prompt and the history changed. This is a debugging example, so it cannot measure generalization or isolate which change helped.

## Six development statements

The pilot used the first two statements by source line from each of three Resolutions development modules. Each policy had at most 24 attempted Lean transitions per statement, a proposal beam of ten per query, a depth cap of five and a 1,200-byte limit per evidence packet. All loads succeeded. The model used temperature zero and at most 112 generated tokens per completion. Startup and root loading are outside the per-policy timer. The runs had different token totals, cache conditions and certification times. No controlled latency comparison was made.

| Policy | Certified | Attempts | MCP calls | Packet bytes | 27B calls | 27B tokens |
|---|---:|---:|---:|---:|---:|---:|
| Lexical | 2/6 | 80 | 13 | 15,187 | 0 | 0 |
| TRM-style | 2/6 | 94 | 18 | 20,862 | 0 | 0 |
| Dense loop | 2/6 | 84 | 17 | 19,833 | 0 | 0 |
| Mesh | 2/6 | 84 | 17 | 19,768 | 0 | 0 |
| Mesh with LDT filter | 2/6 | 84 | 17 | 11,911 | 0 | 0 |
| Raw 27B | 0/6 | 144 | 0 | 0 | 41 | 12,038 |
| 27B with lexical retrieval | 2/6 | 94 | 16 | 18,596 | 16 | 11,475 |
| 27B with mesh routing | 2/6 | 84 | 40 | 36,809 | 20 | 12,063 |
| Lexical cascade | 2/6 | 97 | 14 | 16,272 | 4 | 2,873 |
| Mesh cascade | 2/6 | 86 | 19 | 13,542 | 4 | 2,304 |
| Routed mesh cascade | 2/6 | 86 | 23 | 18,178 | 4 | 2,468 |

Both wins came from ChartIsomorphism. The proofs of `substitution_parameter` and `substitution_constant` each used `simp [substitution]`. The cascades solved them before querying the 27B model. All four model calls in each cascade were spent on failures. The remaining statements were `spanFinrank_span_finset_le`, `exists_repr_ne_zero`, `orderAtLeast_iff_le_order` and `OrderAtLeast.mul`. No policy solved any of them.

Attempts include rejected tactics and exclude the separate standalone compilations. The trace field `kernel_calls` counts these attempts. MCP calls count retrieval requests. A routed response may use two packets. Model tokens include prompts and completions. The always-on mesh and raw controller took 91.16 and 91.23 seconds respectively, of which 45.59 and 0 seconds went to standalone certification. The routed cascade took 31.72 seconds, including 21.76 seconds of certification. Startup, cache warming and separate runs confound these times.

The EvalMath FSI-01 bridge grouped statements by source module. Over seven retrospective paired contrasts, the always-on mesh controller versus raw 27B was suggestive. All six others were inconclusive, including mesh with the LDT filter versus the TRM-style worker. Three source modules, an unsealed readout, iterative policy changes and no attested independence or label exchangeability preclude a confirmatory claim. No held-out ARG-03-N statements were used.

## Context selection

Two workers learned from 443 teacher-forced tactic steps across seven development training modules. With both workers frozen, the gate trained on 135 steps from two other modules. Together these covered 176 theorems. The dense worker has 42,495 parameters, the TRM-style worker 30,015 and the gate 4,450. Total trainable parameters across the two stages were 76,960. Training ran for 12 epochs per component with seed 17. The local 27B model was used only for inference.

A separate offline replay used all 89 development validation statements with empty histories. Of those, 73 have at least one textual in-file reference in the recorded proof. The replay scored 292 distinct statement–reference pairs. It matched graph slots to declaration lines to disambiguate repeated short names. The six live statements and all training statements were checked for short-name conflicts in their earlier declarations and had none.

| Retrieval policy | Statements with a hit / 73 | References recovered / 292 | Total packet bytes |
|---|---:|---:|---:|
| Dense loop | 56 | 91 | 103,201 |
| TRM-style | 57 | 84 | 103,173 |
| Mesh | 58 | 89 | 103,277 |
| TRM-style with LDT filter | 57 | 88 | 95,445 |
| Mesh with LDT filter | 59 | 93 | 95,312 |
| Lexical | 63 | 106 | 103,808 |
| Compact lexical | 68 | 145 | 93,381 |
| Compact lexical plus mesh | 69 | 145 | 93,518 |

The compact policies spend their evidence budget on earlier in-file declarations. This favors the metric, which counts only in-file references. Both compact policies recovered 49.7% of those references. Their matched comparison provides little evidence of added value from the neural ranker. Textual mentions are an imperfect proxy for usefulness. A correct proof can use different premises. The compact formats were designed after inspecting the development results and were evaluated only in retrieval replay.

## Decision for the next experiment

Keep the lexical policy as a mandatory control. Compare it with the routed cascade on fresh development modules containing diverse multi-step goals. Use the same prompt, action templates, evidence representation and search budget in the paired arms. Separately control the worker-selection prompt and the use of named hypotheses. Record verified solves per fixed wall-time and token allowance, including failures, cold starts and compilation. A credible TRM comparison also needs a faithful implementation and matched training compute. Freeze the endpoint and choose enough independent source groups before a confirmatory evaluation.
