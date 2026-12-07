# DORY-LOOPD-01: native verification pilot

**Status: FAIL / research only. Do not use this speculative decoder for production.** The prototype calls the existing quantized Dory llama.cpp library; it does not modify the deployed decoder. Batch-shape-dependent output disagreement breaks the required greedy parity. The recurrent drafter and adapter remain unimplemented, and no 1.5x advancement gate has been met.

## Runtime and architecture

Checkpoint: Dory1.0 4B Q4_K_M GGUF, SHA-256 `7c70b0d949722201a5af6bc42c1d2552a300901d93d194f13c3fe1fb1cea3cab`, 2,431,669,408 bytes. Runtime source revision `98a74c97ea09ac72f6ceda1559808fc0a2f447ce`; loaded `libllama.so.0.6.0` SHA-256 `061b864fafd2aab1846ea9cb477969d03c2cf476b56fb10aaa05c0a9fe020cb2`. Local CUDA library was previously built with Dory instrumentation. Model tensors are unchanged.

The GGUF describes 72 physical layers: 16 input, 40 shared recurrent, 16 output; default four recurrent passes (192 logical layers). The prior local optimized deployment overrides this to two passes (112 logical layers); all measurements here use two, not the default four. There are 16 attention heads, 4 KV heads, 256 dimensions per head, hidden width 2560, a 1024-token sliding window, and interleaved attention and feed-forward layers. Recurrent attention uses per-loop KV; attention-free layers have no KV. The graph adds the saved input-stack state at each loop entry and normalizes it. The runtime invokes all configured loops, the output stack, and the shared head in a single graph. A one-loop override is a different full graph including output layers, not an exposed intermediate logit or resumable first loop. Graph callbacks can observe internal tensors, but no tested API resumes the remaining recurrent passes using retained activations; reusing them requires graph splitting and correct per-loop cache ownership. The public `llama_memory_seq_rm` API removes a suffix across the sequence's cache layers, but tests below show token parity is still not assured.

Hardware: Intel i5-11400H (6 cores / 12 logical), NVIDIA RTX 3050 Laptop GPU 4 GiB. CUDA offloaded 113/113 logical layers including output. Runtime logs show 2131.48 MiB GPU model buffers, 28 + 84 MiB KV buffers, 286.02 MiB GPU compute buffer, and CUDA graph reuse; a point sample showed 2649 MiB VRAM in use, not a measured peak. Context 512, batch/ubatch 512, one CPU thread, flash attention disabled. CPU-only and NPU were not benchmarked; NPU availability was not established. Full weight/KV traffic, kernel launch counts, peak RAM/VRAM, and per-depth timings were not measured.

## GPU development sweep

32 distinct hand-authored prompts across reasoning, code, mathematics, structured output, and prose, generated at most 16 tokens, alternating arm order, one warmup pair and one measured sweep. Outputs in `development-results.jsonl`. The greedy arm is a lean per-token `llama_decode` loop in the same library and configuration, rather than an independently timed production application. It avoids the source reader's instrumentation callback. This is a development pilot, not a repeated or statistically independent benchmark. 496 emitted tokens in each arm, 32/32 identical sequences for prompt lookup.

| | Greedy | Lookup width 3 |
|---|---:|---:|
| Decode seconds, summed | 33.0705 | 33.0819 |
| Post-first-token throughput | 14.031 tok/s | 14.026 tok/s |
| Median prefill/first-token time | 106.8 ms | 103.7 ms |
| Verifier calls | 467 | 452 |
| Drafts accepted/proposed | - | 44 / 86 |
| Reached by position 1/2/3 | - | 30 / 20 / 13 |
| Accepted by position 1/2/3 | - | 21 / 13 / 10 |

The measured ratio is 0.9997x, not an acceleration. Throughput counts only tokens after the first, which comes from prefill. The lookup path materializes its last emitted token whereas the greedy path does not; this asymmetry is conservative for the experiment but prevents claiming a fully matched endpoint. `llama_decode` calls can enqueue GPU work; per-call timers in the raw receipts do not fully attribute GPU cost. Prefill excludes model loading and tokenization. Temperatures reached 89 C during the run. A separate process was active on the host, so timing is observational and not an isolated benchmark.

## Parity failure and negative result

The diagnostic takes the saved greedy continuation as an oracle draft (teacher generation is outside timing), and on four 16-token prompts injects a wrong token at each of three positions, plus a no-fault control. `check_faults.py` deliberately returns nonzero: **4/16 cases mismatch**, all four derived from `reason-04`; 12/12 other cases match. Every injected-fault case had at least one rejected round, but rejection counts do not independently prove each fault was rejected at its intended position. The no-fault oracle itself rejects in the failing prompt. These four cases are correlated variants of one prompt, not four independent failures. See `fault-summary.json` and `diagnostic-results.jsonl`.

On a fresh replay, the first difference occurs at generated position 14 (zero based): sequential greedy chooses token 26223 with best/second logits 22.875925/22.808529. With an oracle draft in a causal verification block, the same prefix chooses token 44433 with best/candidate logits 22.924248/22.861509. Both are close contests, but the cause has not been isolated: kernel shape, cache state, rollback, or another runtime issue remain hypotheses. A batched verifier argmax is therefore not a proof of exact parity with the optimized sequential decoder. The 32-prompt lookup pass does not override this failure. Exact parity requires a verified numerical/algorithmic remedy; a top-logit margin heuristic alone is not a proof.

## Reproduce

Files assume Linux/WSL and the existing Dory library and GGUF, with CUDA libraries under `DORY_ROOT/cuda/lib`. Set `DORY_ROOT` to the corresponding runtime directory if different. The source and library must be the matching Dory-enabled revision above. Run `bash build.sh`, `bash run_pilot.sh`, `bash run_development.sh`, `bash run_faults.sh`, `bash run_diagnostic.sh`. The fault script is expected to fail on this recorded backend. All inputs are synthetic, and no checkpoint is included. Reruns overwrite local receipts. Results vary with GPU load and backend numerical behavior.

## Next experiment

First build a minimal block-versus-step logit/KV comparison at the recorded divergent prefix, including fresh-cache recomputation, no-rollback control, CUDA graph on/off, and CPU comparison. Locate the first layer/loop where outputs diverge and test whether a numerical mode can establish argmax parity without removing Q4 kernels. Once correctness is resolved, expose the saved input-stack state and first-loop output with per-loop KV ownership, verify continuation from that split against the monolithic graph, and only then test a frozen-backbone shallow draft/adapter trained on separate Dory generations. Compare learned widths 2, 3, 5, 8, prompt lookup, deferred anchor, hybrid, and oracle with identical materialization, warmed rotated repeats, CPU/GPU profiling and independent development roots. Oracle generation is charged separately and cannot be reported as a practical speedup. The present work does not implement or evaluate these arms and has no NPU or 1.5x claim.
