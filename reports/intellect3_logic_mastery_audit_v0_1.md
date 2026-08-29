# INTELLECT-3 Logic Mastery Audit v0.1

## Authoritative scope

The official `PrimeIntellect/INTELLECT-3-RL` logic parquet contains **11,647 rows across 29 tasks**. It is not a 109-row Campsite benchmark. The 109 Campsite rows are one task family within the full environment.

- Dataset revision: `a9eb9183224cec63fe9a71e7a3a80cff14868624`
- Parquet SHA-256: `91be0da16cec15ef67c6ec7e4de1371811344507df15d8a412077ce95dc39f41`
- Recovered environment commit: `36de2d0f79baff7150a758e3a44efd542accd040`
- Recovered `logic_env` tree: `3f1ef67a8ec599d1d4816e4bb54f6f3439711118`

The dataset uses `info.task_name`; the recovered April environment source expects `info.task`. A compatibility adapter is therefore required before direct evaluation.

## What the official environment measures

The environment parses a model completion, reconstructs the task-specific `Data` object from `game_data_str`, and returns the task verifier's Boolean result as a floating-point reward. The environment registry covers heterogeneous grid puzzles, symbolic transformations, language constraints, and reasoning tasks.

## Strict mastery contract

Mastery is not established by a synthetic proxy, task routing, canonical answer matching, or aggregate reward alone. It requires:

- a frozen, deterministic, per-task train/evaluation split;
- the model or solver receiving only the public question at evaluation time;
- official verifier reward `1.0` on every held-out row;
- micro reward `1.0`, macro reward `1.0`, and per-task reward `1.0` for all 29 tasks;
- zero unparseable or unsafe outputs;
- no evaluation-time access to `game_data_str`, stored solutions, reference answers, prior verdicts, or hidden canonical grids.

The verifier may receive `task_name` and `game_data_str`, because those are normal environment-side scoring inputs. They may not be exposed to the evaluated policy.

## Prior evidence and corrected interpretation

The earlier dataset-faithful Campsite replay found verifier-valid solutions for 109/109 rows, but only 92 rows were uniquely determined under its public constraint implementation. Candidate-conditioned tie-breaking reached 98/109 canonical-grid exactness. This is useful Campsite evidence, not full-environment mastery.

Candidate C v0.5 establishes reliable typed-state policy reuse on a synthetic variable-length program family. It does not count toward the official 29-task mastery score until connected to this dataset and these verifiers.

## Next experimental milestone

Recover the pinned verifier source into an ignored runtime cache, add a schema-compatible dataset/verifier bridge, freeze per-task splits, and train a question-only task router. The router is infrastructure for a solver set, not a mastery claim. Subsequent commits must add and verify solver coverage until the strict 29-task contract is satisfied.
