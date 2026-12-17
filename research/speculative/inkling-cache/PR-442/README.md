# FG-LDT-01: mature-cache transport and block verification

Source: Suleymanzade et al., arXiv:2611.33896v1 (2026-11-25), https://arxiv.org/abs/2611.33896. Companion canonical pilot: MoralityLabAI/DataGoblin, branch research/fg-ldt-01-20261201.

## Native qualification (pending)
Pin the Inkling 2 Mini model/checkpoint, tokenizer, server commit and recurrent schedule. Use existing CPU runner; do not assume ordinary llama.cpp completion exposes loop-specific K/V. If no mature-cache read and per-depth incremental verification API exists, report blocked. Do not simulate native latency. Use a local in-process backend; llama.cpp server may serve teacher traces separately. Preserve the frozen verifier hash and adapters separately. InkyNano must report expert loading, bandwidth, peak RSS/VRAM and end-to-end time.

1. Capture keys/values entering each recurrence pass and verify autoregressive incremental against full prefill. Test batch sizes 1/2/4; FP32 then BF16/Q8/Q4 separately.
2. Draft mask slots with the shared shallow block, rank 4/8/16 draft-only adapter, widths 1/2/4/8/16 and elastic depth 0/1/2/4. Train on teacher trajectories with exact root provenance. Separate all-depth and final-depth verifier objectives in small models.
3. Test shallow cache, deep cache, identity transport, parameter-matched learned low-rank K/V transport, and depth permutation sham. Use transport on the drafter only; protect verifier caches.
4. Force mismatch at every position of every registered width, including all-accepted bonus, EOS, context boundaries, partial commits, stale-cache IDs and cancellation. Verify committed token and cache prefix parity; log max error and argmax margin. For sampled decoding implement exact conditional acceptance and residual correction; no claim of bitwise equivalence from tolerance.
5. Measure warm/cold prefills, committed/draft tokens, bytes transferred, block and correction time, total wall time and memory. Fixed AR and prompt lookup are mandatory. Compare actual token rate; no surrogate speedups.
6. Split by independent problem root, train/calibration/sealed confirmation. Include Boolean/modular worlds, Lean proof fragments, code, Storyworld. Freeze actions/selection before confirmation. Report negative results, bootstrap paired roots, do not consume existing BPD ARG-03-N sealed data.

CPU reference: one seed, 32 test roots, 384 committed tokens per arm, 11/11 greedy parity; learned mature-cache transport 1.677 committed/cycle vs 1.422 untransported. AR 1167 tok/s vs transport 988 tok/s. A second seed passed 152 forced rollback cases (maximum KV absolute difference 9.54e-7). These are synthetic 18,656-parameter results, not native throughput. No paid run authorized.
