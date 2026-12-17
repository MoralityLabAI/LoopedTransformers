# CIM-02: native trace bridge for CIM-01

Canonical simulator: [BPD CIM-01, commit ce263dcf](https://github.com/MoralityLabAI/BPD/tree/ce263dcfe9dc42dae77f9490ed01d8b6c9fb2f2a/research/workstreams/fusion-and-runtime/cim_01_residency), [draft PR #278](https://github.com/MoralityLabAI/BPD/pull/278). This bridge uses that exact core SHA-256, without duplicating the simulator. The CLI rejects a mismatched core hash. Read the BPD report, LoopedTransformers AGENTS.md, and EvalMath mechanistic-resolution skill before native experimentation.

## Reproduce

Use Node 18+ and the commit-pinned BPD checkout. Set CORE to the absolute path of its cim.mjs.

```sh
sha256sum -c SHA256SUMS
node test_bridge.mjs "$CORE" > replay_test.json
cmp test_receipt.json replay_test.json
node bridge.mjs "$CORE" fixture.json 0 6 12 32 > replay.json
cmp receipt.json replay.json
```

The standalone fixture and all 16 assertions ran successfully under Node v22.16.0 on CPU (four positive assertions and 12 rejection checks); actual weight reads 8 versus 24 bytes for the cloned-address control at 6 bytes resident capacity. Fixture checkpoint/output digests are synthetic placeholders. No native model, quality evaluation or silicon measurement was run. No GPU, protected cohorts or paid compute. Repository-wide and hosted tests were not run here.

## Trace contract and limits

Single-stream, greedy decode, development-only input. Emit one JSON document containing schema CIM-TRACE-v1, stage development, mode single_stream_greedy_decode, the local checkpoint and output token SHA-256 digests, accepted_tokens and ordered events. The accepted output token index starts at zero. Each event has contiguous order, token, nonnegative loop index, kind, and a positive exact byte count. Use weight, activation, kv, adapter_read, adapter_write. For immutable weight blocks also provide an opaque storage_id (stable across weight-sharing aliases; never log raw process addresses or credentials). Byte counts include quantization metadata when physically loaded together. Non-overlapping cache granules must be identified consistently, including fused views; the adapter cannot establish this from the document. Input provenance, phase separation, hash truth and trace completeness remain the caller's responsibility. Scope tags are format checks, not authorization or proof that a trace is unsealed.

The weight-only simulator consumes event bytes instead of decimal MB. Output demand/external/unique/peak fields are bytes. Compare observed storage identity with a counterfactual loop-cloned address, preserving logical weight demand and order. Logical activation, KV and adapter byte totals are kept separately; their caches, transfer rates, writeback, compute, power and interconnect are unmodeled. The bridge assumes immutable weights; reject native runs with merged/mutating backbones. It accepts only the greedy decode schedule, excluding speculative and batched schedules until their dependency and accepted-token accounting are implemented.

## Next native work

Implement a trace producer on one local SHA-locked DataGoblin checkpoint and one permitted looped MoE. First verify identical instrumented/uninstrumented greedy outputs and loop-level weight granules; record model hash, tokenizer, config, trace digest, hardware and exact commands. Use small fresh development prompts, never sealed cohorts. Capture per-loop active expert identities and byte counts, hardware counters when available, time and energy at a specified measurement boundary. Sweep capacities without changing outputs. Native task and causal interventions need separately registered root-level controls and strict EvalMath preflight before making scientific claims. This fixture supplies no sham calibration, model roots or behavioral result. Future LoopD comparisons must charge rejected drafts and legal dependency order; TinyLoRA needs immutable backbone plus read/write sidecar traffic. Compare joules per accepted token and task-successful completion after a genuine power calibration. Keep synthetic estimates separate from native measurements. Current evidence verdict: source/fixture-only, ready for trace-producer implementation.
