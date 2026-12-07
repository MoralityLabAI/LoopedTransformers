# DORY-LOOPD-02: isolate the historical position-14 flip

Status: code and operator protocol only, not yet compiled or executed against the pinned local runtime. Keep DORY-LOOPD-01's NO-GO and deployed decoder unchanged. No new checkpoint result, no adapter fitting, no graph surgery.

Evidence: [DORY-LOOPD-01](https://github.com/MoralityLabAI/LoopedTransformers/tree/010ef86084df699ccf9146115f7b20a44d6ae506/research/loopd/dory-loopd-01), including the public diagnostic trace, source, development and fault receipts. Sequential prediction at generated index 14 is ID 26223, logit 22.875925, runner-up 22.808529 (runner-up ID was not recorded). Original block prediction is ID 44433, logit 22.924248, with ID 26223 at 22.861509. The expected continuation and tokenizer-rendered historical reason-04 prompt are reconstructed by the launcher from the archived files. The divergent block begins at generated index 12, after three fully accepted 4-input-token blocks. Row 1 consumes generated token 13 and predicts index 14. A no-fault oracle can already fail, so investigate grouped computation and cache history before training.

## First experiment

Use the same local Dory Q4_K_M checkpoint, library digest and two-pass configuration as the prior report. Check idle GPU and sufficient memory; do not interrupt other inference or training. The new program uses a fresh context per arm and forced identical token IDs, avoiding differences caused by greedy continuations after the first divergence. It records the two relevant prediction rows, top two IDs/logits, both historical candidate logits, full-vocabulary RMS and max-absolute logit difference from the serial reference, exact argmax agreement, and finite checks. It does not expose internal KV tensors; prefix construction and rollback are behavioral probes only.

| Condition | History before g12 | Verification tail |
|---|---|---|
| serial_auto | Original tokenwise API | Original tokenwise API |
| serial_explicit | Same | Explicit one-row batches |
| serial_then_w2 / serial_then_w4 | Same | Width two / four |
| serial_w4_poison | Same | Width four, replace g14/g15 inputs |
| chunk_then_serial / chunk_then_w4 | Three four-token blocks, no removal | Width one / four |
| chunk_noop_w4 | Three blocks, suffix-removal call at current end | Width four |
| rollback_serial / rollback_w4 | Wrong g10/g11 removed and replayed | Width one / four |
| cold_then_serial / cold_then_w4 | Single prompt-plus-g0..g11 prefill | Width one / four |

The poison comparison evaluates only rows 0 and 1, whose causal inputs are identical to the clean width-four condition. Later rows have different inputs and are excluded. The reference is rebuilt for each backend, not a forced GPU-vs-CPU equivalence assumption.

Run separately in Linux/WSL; the parent directory for outputs must already exist. Do not run on the laptop if the device is busy.

```bash
cd research/loopd/dory-loopd-01
bash run_prefix_audit.sh /path/outside/repo/dory-audit-gpu gpu
bash run_prefix_audit.sh /path/outside/repo/dory-audit-nograph no_graph
bash run_prefix_audit.sh /path/outside/repo/dory-audit-cpu cpu
```

The launcher checks checkpoint and loaded libllama SHA-256, builds a separate executable outside Git, preserves raw logs and partial rows, and imposes external process timeouts. For graph-off, inspect graph-switch-source.txt and the actual pinned runtime logs: the presence of the environment-variable name in source does not establish it took effect. Verify that the GPU-default process actually reuses graphs, graph-off does not, and zero GPU layers does not silently offload other compute. If the runtime does not provide a verified graph switch or a CPU-only mode, label the corresponding control blocked. Archive full dependency hashes and backend/kernel flags if they differ. A changed library/precision is a new configuration, not a replay of the old digest.

## Decision tree

- If serial_auto and serial_explicit disagree, inspect batch ABI, positions, output selection and graph dispatch first.
- If serial_then_w4 differs from serial_explicit with the same forced serial history, block shape alone suffices in that measured configuration. Compare width two, selective output logits, and graph-off; capture layer/loop/LM-head tensors under the pinned source's existing graph callback, with graph-off instrumentation as its own condition.
- If grouped prefix followed by serial tail differs, prefix accumulation contributes independently of the final block shape. Compare cold prefill and the earliest matching forced-prefix position with fresh contexts.
- If noop_rm changes the grouped-prefix result, isolate the remove call. If real_rm diverges relative to serial, inspect per-loop cache positions/sequence ownership and retained rows, while accounting for the grouped computation before removal. Add a matched control that feeds the same correct four-token block without removal; the wrong-suffix arm alone cannot establish causality of rollback.
- If future poison changes the earlier-row argmax or logits, inspect causal masking, output indexing and graph reuse before numerical remedies.
- If the historical pair does not recur, retain the new result and check reference IDs, input rendering, library identity and runtime logs. Do not claim the defect is fixed based on a nonreproduction.

When the first reproducible contrast has been isolated, instrument the earliest differing layer/loop on the **same forced prefix**, compare per-loop KV contents where the runtime exposes them, and test a deterministic/common numerical kernel against the lean original sequential reference. A heuristic logit-margin fallback has no general error bound. Keep changes opt-in and charge any fallback or serial replay in timing. Only then implement graph splitting with an explicit saved-state ABI and per-loop KV ownership; prove split continuation agrees with monolithic evaluation on fresh roots before attempting a learned shallow proposer.

## Scope and evidence gate

Existing lookup results: 496 emitted tokens per arm, 464 post-first tokens, 467 versus 452 calls, 44 of 86 proposals accepted. The call ratio alone is 1.0332x at equal per-call cost, and actual measured throughput is 0.99966x. Final-token materialization and asynchronous phase timers remain unmatched; do not infer a universal ceiling. Two-pass Dory costs 112 logical visits and one-pass costs 72; a one-pass proposal is expensive relative to the current target. Favor shared input-stack reuse after parity and split-graph qualification, or a cheap parallel head; do not assume the Inkling speed ratio transfers.

Unit = one previously exposed diagnostic prompt. Planned 12 conditions per backend, two identical-prefix output rows per condition plus two same-shape poison comparisons; these are correlated, not independent replicates. Actual new units and cases = 0 at authoring. Primary engineering contrast is exact sequential vs grouped argmax on the fixed prefix; physical manipulation is batch width/history/rollback, not a claimed learned mechanism. No matched-sham distribution, causal effect floor, power estimate or sealed evaluation; zero mismatches is an engineering requirement, not a population claim. Verdict REDESIGN_OR_PILOT_ONLY. No adapter or performance promotion. After root-cause repair, preregister fresh independent roots, equal final-token and EOS materialization, repeated warmed paired timing, peak VRAM/RSS and actual traffic. Preserve all variants, failed receipts, and untouched confirmation data per AGENTS.md and EvalMath.

Test status: source-level review only. Local Dory header/library, checkpoint and RTX 3050 are unavailable to this authoring environment. Native compilation, all controls, timing and parity remain operator-run. The summary checker validates the expected condition inventory and reference identity; it cannot certify actual graph or CPU mode. Commit only shareable code and sanitized results; keep machine paths, weights and private logs out of Git.
