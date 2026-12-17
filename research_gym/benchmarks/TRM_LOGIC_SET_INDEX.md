# TRM logic and set registers: development archive

Original benchmark paths are retained so the cross-folder imports and compact receipts still resolve. These are finite synthetic CPU studies, not native TRM or confirmation results. Distinguish exact finite witnesses from learned pilot outcomes. No model training or external data access was launched during consolidation.

| Study | Original PR | Evidence to retain |
|---|---|---|
| [TRM-RESUME-01](trm_resume_01/README.md) | [#475](https://github.com/MoralityLabAI/LoopedTransformers/pull/475) | Exact logic and deterministic resume oracle. |
| [TRM-LOGIC-02](trm_logic_02/README.md) | [#476](https://github.com/MoralityLabAI/LoopedTransformers/pull/476) | Strict-trace pilot with tied and untied controls. |
| [TRM-LOGIC-03](trm_logic_03/README.md) | [#477](https://github.com/MoralityLabAI/LoopedTransformers/pull/477) | Fewer logical loops; no reliable wall-clock gain. |
| [TRM-SET-01](trm_set_01/README.md) | [#478](https://github.com/MoralityLabAI/LoopedTransformers/pull/478) | Persistent latent register scored 551/2,304 strict traces; discrete reset scored 2,304/2,304. |
| [TRM-SET-02](trm_set_02/README.md) | [#479](https://github.com/MoralityLabAI/LoopedTransformers/pull/479) | Closure penalties degraded exact traces; the shared-W additive opcode result is scoped to the stated cell. |

The archive preserves the 20 original Git files at source tip `28a32a69e4cd89bd96c3a28acccd7a43b4d21c37`. [Canonical checkout checksums](trm_logic_set_archive_sha256.txt) are for the Git text bytes. Consolidation verified the source hashes embedded in the archive validators. Full training and receipt recovery were not rerun.
