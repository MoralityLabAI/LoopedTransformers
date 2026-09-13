# Evaluation to skill prototype results

Date: 2026-09-12. Decision: **PASS MECHANISM ONLY**. No INTELLECT-3 mastery or learned planning claim.

## What now works

Two evaluation cards compile into typed pipelines assembled from a supplied reasoner library. The public interface accepts only a question string. One pipeline parses Boolean expressions, evaluates their syntax tree through predicted primitive values, and formats the answer. The other parses anchored truth-parity trees, propagates predicted values, and formats the queried truth value.

The semantic reasoner is the already-trained 9,796-parameter Candidate C v0.6 Transformer. The same cell is repeatedly called with the actual intermediate values produced by previous calls. Predictions are applied literally. Neither the evaluator label nor an exact semantic teacher supplies a corrective value to the neural execution.

The compiler finds a shortest feasible typed stage sequence in this finite library. Parsing, addressing and traversal algorithms are supplied code. This is a first implementation of evaluation contract plus reasoners producing an executable skill; it is not a learned planner or an arbitrary-evaluation compiler.

## Frozen comparison

Registration commit: `a30b167`. Final pre-data implementation repair: `b7b889d`. Data and plan freeze: `3607a56`.

There are 192 unique synthetic question strings: 96 Boolean expressions and 96 parity trees. Each family has 32 in-range, 32 longer and 32 composition questions. They are new questions from the registered generator, not official rows or reused specialist-pilot questions. All primitive transitions were already covered by the predecessor's exhaustive supervision; novelty is in the supplied question decomposition and compositions.

| Backend | Correct answers | Fully exact primitive traces |
| --- | ---: | ---: |
| Typed cell seed 307 | 192/192 | 192/192 |
| Typed cell seed 331 | 192/192 | 192/192 |
| Typed cell seed 353 | 192/192 | 192/192 |
| State masked seed 307 | 102/192 | 8/192 |
| Instruction masked seed 307 | 102/192 | 8/192 |
| Exact primitive executor | 192/192 | 192/192 |

Both masked controls answered false on every question. Their 102 correct answers equal the always-false baseline for this sample (102 false, 90 true); 53.1 percent should not be interpreted as meaningful reasoning or a universal chance rate. The three typed seeds score 32/32 in every family-by-stratum cell. The two masked policies are distinct pretrained controls but their identical observed outputs are not independent discoveries.

All registered gates pass. Forcing a legal wrong first symbol changes the actual input at the next invocation for every arm. Thirteen regression tests cover typed assembly, missing reasoners, privileged-field rejection, unsupported grammar, graph validity, resource bounds, invalid predictions and literal wrong-value propagation. Removing a required stage makes compilation fail in this library; that is not proof of universal reasoner necessity.

## Resources and evidence

Total recorded worker execution time is 86.422 seconds, within the registered 120-second budget. Individual worker times include input verification and checkpoint loading, so they are not pure model-forward latency measurements. Exact execution's worker took approximately 0.094 seconds; neural workers took approximately 15 to 21 seconds each. No speed advantage is demonstrated. Preparation, repository operations, this conversation and the later audit are outside that execution timing.

There were zero optimizer steps, zero LLM inference requests, and zero cloud charges for this experiment. Existing checkpoints were loaded on CPU with one thread. All five neural checkpoint files and predecessor source/config hashes were verified; no existing checkpoint or historical result was changed.

The post-execution audit independently recomputed all 192 labels from their question text, replayed 1,152 saved answers and 9,048 primitive predictions, checked the actual intermediate-input sequence, and reproduced the counts. It made no new model calls. This is saved-prediction replay, not an independent retraining or fresh neural-forward replication.

- [Aggregate](results/summary.json).
- [Audit receipt](results/audit.json).
- [Compiled skill plans](results/compiled_skills.json).
- [Frozen registration](registration.json).
- [Public questions](results/questions.json).
- [Evaluator-only labels](results/evaluator_labels.json), never passed to the skill API.

## Interpretation and next boundary

The experiment supports a narrow, useful bridge: a card can select a supplied decomposition and insert a trained primitive executor into an answer-producing pipeline. It does not show that the system inferred the necessary algorithms from the evaluation, that its decomposition was learned, or that it improves over exact code. Both symbolic parsing and the tiny exhaustively learned transition space make this a favorable mechanism test. The observation restriction is an API and code-path discipline, not an adversarial operating-system sandbox.

This is not a controlled accuracy improvement over the earlier 24/36 specialist pilot: representation, decomposition, questions and pretrained modules differ. The old negative result and paper remain valid for their original recipe.

The next research increment would need to expose an actual choice the controller must learn, with competing reasoners under a fixed budget and untouched confirmation cases. Alternatively, a separately registered mechanistic study could inspect the frozen cell. Neither experiment is launched by this report. Broader evaluation adapters and the all-29-task mastery contract remain open.

## Repository organization and reproduction

All new code, cards, tests and results live in this folder. The parent [CoT research tree](../../README.md) groups the earlier finite-state, candidate-ranking and specialist-assistance experiments. Their canonical files remain at original paths to preserve frozen hashes and imports.

From the repository root, the lightweight regression command is:

```text
C:/projects/LoopedTransformers/.venv/Scripts/python.exe -B -m unittest discover -s research/cot_reasoning/eval_to_skill/v0_1 -p test_skill_engine.py -v
```

The runner exposes prepare, run with an explicitly registered arm, and summary stages. Preparation freezes source and corpus hashes; arm execution enforces registered order and stops on failures; results use exclusive creation. The auditor also refuses to overwrite its receipt. Do not rerun write-producing commands into this completed directory or silently alter this instance for a new comparison.
