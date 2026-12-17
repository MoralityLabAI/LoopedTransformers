# Task Factory: synthetic curriculum selection

This is the home for the TF-02–06 Storyworld development series. [The source manifest](SOURCES.json) records every archived Git blob, original PR and commit. Historical workflows are inert inside the snapshot; check out the pinned source tip `4c159fde6dd7a5fe2f62b9749fee7df62bfa8327` to replay from the original repository root. The snapshot retains relative paths but does not bundle the rest of the source checkout or regenerated raw receipts.

| Study | Evidence and result |
| --- | --- |
| [TF-02: task factory bridge](tf02-tf06/source/research/tf02_task_factory/README.md) | 107 reachable of 960 enumerated state/horizon cells. The native generator targets a balanced mix, so the census is not model accuracy. |
| [TF-03: difficulty ranking](tf02-tf06/source/research/tf03_task_factory/README.md) | Factory 555/752 versus stratified uniform 557/752; the factory also spent more on proxy evaluations. |
| [TF-04: learning progress](tf02-tf06/source/research/tf04_task_factory/README.md) | +7.94 pp versus random shadow shrank to +1.66 pp versus productive uniform. |
| [TF-05: cross-world selection](tf02-tf06/source/research/tf05_task_factory/README.md) | +0.71 pp against compute-reallocated uniform at matched vector-work proxy; 24 wins, 3 ties, 26 losses. |
| [TF-06: label-efficient selection](tf02-tf06/source/research/tf06_task_factory/README.md) | −1.67 pp against reallocated uniform at equal label queries and vector-work proxy. |

**Decision:** preserve the verifier, cost accounting and uniform replay baseline. Retire further tuning of these selectors on the same synthetic family. The strict EvalMath preflights did not clear confirmation. No native DataGoblin/Inkling learning, real timing or FLOP advantage, or protected evaluation result is established here.
