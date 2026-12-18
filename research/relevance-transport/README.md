# RLENS: relevance transport research archive

A preservation snapshot of the publicly tracked files from [#483](https://github.com/MoralityLabAI/LoopedTransformers/pull/483), [#484](https://github.com/MoralityLabAI/LoopedTransformers/pull/484), and [#485](https://github.com/MoralityLabAI/LoopedTransformers/pull/485). The original structure is preserved under [snapshot/](snapshot/), including source, tests, figures and development receipts. The shared test/script directories on main are unchanged; to reproduce the original workflows use a separate checkout of [the exact source tip](https://github.com/MoralityLabAI/LoopedTransformers/tree/505cc43c56a3d70f5891160687f8e9c68e823c38). The archive itself is not a new run, release, or confirmation.

- [RLENS-01 development report](snapshot/experiments/lt_rlens_01/REPORT.md)
- [RLENS-02 working paper](snapshot/experiments/lt_rlens_02/PAPER.md)
- [RLENS-03 claim ledger](snapshot/experiments/lt_rlens_03/REPORT.md) and [paper extension](snapshot/experiments/lt_rlens_03/PAPER_EXTENSION.md)

Keep the results scoped: RLENS-03 reports a negative bounded R−J effect in all 33 dense cells despite a positive scaling slope. Basil coda-only transport improved norm stability, but was below J on bounded damage in all six tested cells. The phase diagram is exploratory; no sealed confirmation is claimed. The finite proofs, developmental interventions and hypothesis map are separate evidence classes.

The serialized maps under RLENS-01 are original experiment outputs, not production model weights. Files are preserved without executing or deserializing them. [Git blob manifest](SOURCE_BLOBS.tsv) contains original paths, modes, object IDs, and corresponding paths in this snapshot.

- #483: `e3724a073e0343e6afcf08ba08a6a361684a3338`
- #484: `57e144e9eb198ea3cb339f3cf3d819bc6dd4b5ab`
- #485: `505cc43c56a3d70f5891160687f8e9c68e823c38`
