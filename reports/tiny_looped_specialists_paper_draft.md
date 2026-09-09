# Tiny Looped Transformer Specialists for Symbolic Reasoning Assistance

## Abstract

Can a very small recurrent transformer provide useful reasoning assistance to a larger language model? We investigate this question through a frozen pilot comprising six 22,786-parameter models, three constructed symbolic task families, and two training seeds. The specialists perform Boolean evaluation, anchored truth-parity inference, or arithmetic search-action ranking. Each model is trained from scratch for 1,500 steps on CPU. We distinguish backend correctness from the correctness of a language model receiving the backend's fallible answer. Across 36 diagnostic questions, both learned backends solve 24 cases, compared with 35 for exact-code baselines. The orchestration language model solves all 36 without assistance; learned-assisted variants solve 36 and 35, while exact-assisted inference solves 36. Combined training takes 319.55 CPU seconds with a peak sampled process memory of 291.9 MiB. The pilot demonstrates a runnable small-memory training and evaluation system but does not demonstrate useful specialist assistance or a latency advantage. Its negative decision applies to the tested recipe, not to recurrence generally. We identify a ceiling-limited assistance comparison, insufficient standalone specialist accuracy, and missing architecture ablations as central limits on interpretation.

## 1 Introduction

The motivating hypothesis is that a large language model could design or use compact, domain-specific learned components to support reasoning. Such components might provide an intermediate judgment or guide a bounded search. Their value would depend on improving correctness or reducing the cost of a complete system, rather than merely producing plausible intermediate outputs.

We examine a narrow prerequisite for that hypothesis: whether inexpensive, newly trained specialists are useful on small symbolic problems for which exact-code baselines are available. The large language model acts as an answer-producing orchestrator. The tiny models are not trained to train other models. Nor does the experiment train a general program for managing reasoning trajectories.

The contribution is a reproducible negative pilot with separate measurements of backend capability and assisted answering. This separation matters because an orchestrator may repair an incorrect specialist output. A correct final answer therefore does not establish that its specialist supplied correct or necessary reasoning. Conversely, a ceiling-level orchestrator leaves no accuracy headroom for an assistance experiment, even if a backend has some capability.

The wider project also considered a 256-bit symbolic reasoning codec. No such codec is implemented or evaluated in this pilot. The present results provide no evidence for a connection to quantum Fourier methods or for a general learned reasoning protocol. They are not official INTELLECT-3 or ARC-AGI-2 benchmark scores.

## 2 Relationship to prior work

Recurrent application of an attention-based transformation has prior precedent in Universal Transformers, which combine self-attention with recurrence and investigate adaptive computation [1]. Our specialist uses a fixed four applications of one shared decoder block. It does not reproduce the full Universal Transformer system, and we claim neither architectural novelty nor a demonstrated advantage from parameter sharing.

Chain-of-thought prompting studies intermediate reasoning in large language model outputs [2]. Here, the learned component supplies a binary judgment or a search-ranking signal rather than a natural-language reasoning trace. No chain-of-thought distillation experiment is performed. Toolformer studies learning when and how to invoke tools [3]; our protocol automatically supplies a single specialist result in assisted arms. It therefore measures forced assistance, not learned tool selection. These distinctions constrain what can be inferred about reasoning systems from this pilot.

## 3 Methods

### 3.1 Frozen protocol and constructed tasks

The registration was committed before implementation and data generation. Source and configuration hashes were frozen before corpus generation; corpus hashes were frozen before optimization and evaluation. The data-generation seed was 20260909. Each family contains 1,200 training questions, 120 validation questions, and 12 test questions. Four test questions belong to each of three strata: in-range, longer, and composition. The validation sets were retained but not used to select checkpoints or hyperparameters.

Boolean problems contain explicit True and False leaves with fully parenthesized not, and, and or operations. Training and in-range questions use shallow random trees with maximum depths of two or three. Longer questions use depths of four or five. Composition questions use depth-four alternating skewed chains. Arithmetic and world-knowledge leaves are excluded.

Truth-parity problems describe a rooted tree of simple truth or negation relations with a known anchor and one queried value. Training and in-range trees contain four to seven nodes. Longer trees contain nine to twelve nodes. Composition questions use eight-to-ten-node chains, which are explicitly excluded from training. Optional quantified statements are outside the tested domain.

Arithmetic problems require an expression reaching a target from a multiset of positive integers, using every input once and only binary addition, subtraction, multiplication, and division. Targets range from 1 to 64. Training and in-range questions use three inputs from 1 to 9; longer questions use four such inputs; composition questions use three inputs from 10 to 15. Instances are solvable by construction. The arithmetic composition stratum changes input magnitude, so its name should not be interpreted as an isolated test of a general compositional faculty.

Generation rejects neural inputs longer than 190 ASCII characters. Hash checks verify that all 3,996 question strings are distinct across the frozen corpus. String disjointness does not establish semantic independence: structurally equivalent instances or related reasoning patterns may occur across splits.

### 3.2 Specialist architecture and training

Each specialist has a 128-entry character embedding, hidden width 32, a learned 192-position embedding, and a causal decoder block with two attention heads. The block uses pre-layer normalization, residual connections, and a feed-forward network with width 128 and GELU activation. The same block is applied four times. A final layer normalization and two-class linear head read the last nonpadding position. The resulting model contains 22,786 trainable parameters.

Three models are trained separately for each seed, 401 and 409. Boolean and truth-parity models predict binary answers directly. The arithmetic model predicts whether a successor state remains solvable after one uniformly sampled first action. Its supervision is computed with exact rational search, memoized by the multiset of rational values and the target. Thus, arithmetic labels transfer a narrow judgment from an exact procedure; they are not distilled natural-language reasoning traces.

All six runs use 1,500 optimization steps, batches of 32 sampled with replacement, cross-entropy loss, and AdamW with learning rate 0.001 and weight decay 0.01. Gradient norms are clipped at 1. Computation uses one CPU thread and deterministic PyTorch algorithms. Only the final checkpoint is evaluated. No seed selection, architecture sweep, or validation-driven tuning is performed. A Windows memory-monitor failure occurred before optimization; a measurement-only repair was recorded without changing the learning recipe.

### 3.3 Backend comparison

Exact Boolean evaluation and truth-parity propagation provide nonlearned baselines. For arithmetic, both learned and exact-code backends use the same legal-action mechanics and a limit of 32 expanded search states. The learned backend ranks actions using its classifier; the exact-code baseline uses canonical action order. Arithmetic success therefore measures a hybrid of learned ranking and symbolic execution, not standalone neural expression generation.

The arithmetic reference checker parses a restricted expression grammar, verifies input multiplicities, and evaluates exact rational values. Solvability by construction does not guarantee success under the 32-state evaluation limit. Accordingly, the exact-code backend is not an unlimited oracle in the reported arithmetic comparison.

### 3.4 Assisted answering

The orchestration model is gpt-5.6-terra with low reasoning effort, accessed through an authenticated noninteractive hook. Four arms are evaluated: language model alone, assistance from seed 401, assistance from seed 409, and assistance from exact code. Assisted prompts add one automatically generated specialist answer using the same result schema. The language model is explicitly told that this answer is fallible and may be corrected.

Each family is presented as a batch of 12 questions, once per arm, yielding 12 calls and 144 answer entries. Questions are identical across arms and ordered by stratum. Arms run in the fixed order alone, seed 401, seed 409, and exact. There are no retries or feedback between arms. Labels and arithmetic solution witnesses are withheld from prompts. Tools, files, web access, and code execution are prohibited by the evaluation protocol. Final output must map question identifiers to answer strings; missing or unparsable answers count as failures.

This is a fixed-prompt endpoint comparison, not repeated sampling from a fully specified local language model. Shared question batches may introduce within-call dependence. The design does not estimate endpoint variability or independently randomize arm order.

### 3.5 Decision criteria

A positive screen required both learned seeds to achieve at least 11 of 12 correct answers in every family; learned-assisted accuracy at least ten percentage points above language-model-only accuracy; no family loss greater than one case; assisted correctness matching or exceeding exact assistance; and at least a twofold backend speed improvement at equal or better correctness. Failure yields a no-go decision for the frozen recipe. Infrastructure incompletion is distinguished from a completed scientific comparison.

These criteria were not changed after observing the test results. However, an accuracy-improvement requirement becomes unattainable when the baseline scores 100 percent. The observed ceiling limits this particular gate's informativeness about assistance, independently of the other capability and latency failures.

## 4 Results

### 4.1 Backend correctness

Table 1 reports solved questions before any language model correction. Each family contributes 12 questions.

| Family | Learned seed 401 | Learned seed 409 | Exact code |
| --- | ---: | ---: | ---: |
| Boolean evaluation | 8/12 | 9/12 | 12/12 |
| Truth parity | 5/12 | 4/12 | 12/12 |
| Arithmetic search | 11/12 | 11/12 | 11/12 |
| Total | 24/36 | 24/36 | 35/36 |

Both learned backends reach 66.7 percent over this equally weighted diagnostic mixture, versus 97.2 percent for exact code. Neither seed meets the per-family capability criterion. Arithmetic search matches the exact-code solve count, but Boolean and truth-parity performance falls below their baselines. Matching total scores across seeds does not imply identical errors or a reliable estimate of training variance.

### 4.2 Assisted correctness

| Answering system | Correct | Accuracy | Change from language model alone |
| --- | ---: | ---: | ---: |
| Language model alone | 36/36 | 100.0% | Reference |
| Language model plus seed 401 | 36/36 | 100.0% | 0.0 percentage points |
| Language model plus seed 409 | 35/36 | 97.2% | Minus 2.8 percentage points |
| Language model plus exact code | 36/36 | 100.0% | 0.0 percentage points |

All batches completed. The seed-409 assisted arm loses one Boolean in-range question; the remaining family-by-stratum cells score four of four. The results show no observed accuracy gain from assistance. They do not establish equivalence between systems or prove a causal harmful effect from the single additional error.

The evidence report provides descriptive Wilson 95 percent intervals of 90.4 to 100.0 percent for 36/36 and 85.8 to 99.5 percent for 35/36. These intervals do not account for task heterogeneity, question dependence, or endpoint variability and are not a significance test of paired differences. The 144 answer entries are not 144 independent test questions.

### 4.3 Compute and measured latency

Combined training uses 319.55 CPU seconds and 323.23 seconds of wall time. Maximum sampled resident process memory is 291.9 MiB. These measurements include the training process, not only parameter storage; corpus generation, setup, and failed-launch work are not fully metered. They should not be presented as the total cost of conducting the research.

Across the 36 backend evaluations, recorded elapsed times total approximately 0.347 seconds for seed 401, 0.320 seconds for seed 409, and 0.0021 seconds for exact code. These are single-run implementation timings, not repeated hardware-normalized latency benchmarks. Nevertheless, the observations provide no support for the required speed advantage, and the learned backends also have lower correctness.

The completed pilot uses no rented GPU or separately paid model API. It does consume the existing language-model subscription allowance. A subsequent, separate cloud attempt to host Qwen3.8-27B is terminated before model installation or evaluation. Provider timestamps and the listed rate imply approximately $16.21 of compute for that failed attempt, not a verified invoice. That spending produced no additional scientific result and is excluded from the training measurements above.

## 5 Discussion and limitations

The pilot separates feasibility from utility. Small models can be trained within a modest RAM footprint, and their outputs can be connected to an orchestrator. Neither fact establishes that these outputs improve reasoning. In this comparison, exact code is more accurate as a backend and faster in the recorded implementation. The domain choices favor exact procedures because the tasks have compact, explicitly defined semantics. The findings should not be extrapolated to domains where such procedures are unavailable or expensive.

There are two distinct obstacles. First, raw specialist accuracy is insufficient on Boolean and truth-parity questions. This remains a finding even though the orchestration model is strong. Second, a perfect baseline cannot exhibit an accuracy gain from assistance on the same questions. Replacing the orchestrator would address the headroom problem but would not repair specialist errors. Selecting successive models or decoding settings after observing these questions would also turn the screen into adaptive test-set selection rather than confirmation.

The experiment does not isolate the effect of recurrence. It includes no untied-depth transformer, nonrecurrent classifier, model-size sweep, curriculum comparison, or trained majority-class baseline. It cannot identify whether capacity, optimization, representation, supervision, or recurrence caused the observed errors. The arithmetic classifier is trained on first-action successor states and then used during search; usefulness deeper in search is not established by the training specification alone.

Only two training seeds and four questions per stratum are available. Literal hash separation is useful for detecting duplicated questions but insufficient for strong claims about systematic generalization. The proprietary orchestrator's training exposure to related problem templates is unknown. Its corrections can conceal weak backend answers, and its internal reasoning cannot be inferred from final-answer accuracy.

The result therefore supports discontinuing this frozen recipe under the stated decision rule. It does not refute small learned specialists in general, establish an upper bound on looped transformers, or validate the proposed symbolic codec. Any broader claim would require evidence not produced by this study.

## 6 Conclusion

Six tiny looped-transformer specialists were trained and evaluated in a small-memory CPU setting. Both learned backends solved 24 of 36 constructed diagnostic questions, compared with 35 for exact code. Assistance did not improve the language model's answers, and recorded backend timings showed no speed advantage. The defensible outcome is a negative result for this recipe, together with an auditable prototype and evaluation record. No broader reasoning breakthrough or official benchmark performance is established.

## References

1. Dehghani, M., Gouws, S., Vinyals, O., Uszkoreit, J., and Kaiser, L. Universal Transformers. ICLR, 2019. [arXiv 1807.03819](https://arxiv.org/abs/1807.03819).

2. Wei, J., Wang, X., Schuurmans, D., Bosma, M., Ichter, B., Xia, F., Chi, E., Le, Q., and Zhou, D. Chain-of-Thought Prompting Elicits Reasoning in Large Language Models. 2022. [arXiv 2201.11903](https://arxiv.org/abs/2201.11903).

3. Schick, T., et al. Toolformer: Language Models Can Teach Themselves to Use Tools. 2023. [arXiv 2302.04761](https://arxiv.org/abs/2302.04761).

## Appendix A Reproducibility and artifact availability

The evidence is preserved in the local project repository. Public release and independent reproduction are not claimed. Paths below are relative to the repository root.

| Artifact | Location |
| --- | --- |
| Frozen registration | `configs/specialist_value_pilot_v0_1.json` |
| Training and evaluation implementation | `research_gym/scripts/specialist_value_pilot_v0_1.py` |
| Decoder implementation | `research_gym/neural/looped_decoder.py` |
| Windows measurement repair | `research_gym/scripts/specialist_value_pilot_windows_v0_1.py` |
| Frozen corpora and six checkpoints | `experiments/specialist_value_pilot_v0_1/` |
| Per-case backend records | `experiments/specialist_value_pilot_v0_1/backend.json` |
| Recorded language model responses | `experiments/specialist_value_pilot_v0_1/hook_*.json` |
| Replay receipt | `experiments/specialist_value_pilot_v0_1/artifact_replay.json` |
| Detailed results | `reports/specialist_value_pilot_v0_1.md` |

The retained replay receipt reports 108 freshly reproduced backend records, 12 rescored language-model batches, and 3,996 recomputed unique question hashes. Timing fields are excluded from exact replay comparisons. Replaying saved language-model outputs does not reproduce the remote model's generation process. The final pilot report was committed as `f765c0e`; later deployment and closeout commits do not replace its results.

Outputs use exclusive creation to avoid silently overwriting evidence. Reproduction should preserve the original artifacts and use a separate output location. AI assistance was used for implementation, analysis, and manuscript drafting. The manuscript reports the completed pilot; it does not constitute authorization for further experiments.
