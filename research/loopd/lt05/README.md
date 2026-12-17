# LT-LOOPD-05: adaptive anchored decoding and two-block pipeline

Development only. Read the repository AGENTS.md and EvalMath mechanistic-power / FSI-01 requirements. Prior LT-LOOPD-04 hosted run passed: https://github.com/MoralityLabAI/LoopedTransformers/actions/runs/47779578209.

## CPU pilot

One newly trained four-loop tied Transformer checkpoint (seed 20261210), width 48, four attention heads, vocab 32; 2400 pretrain motifs, 384 adapter-fit motifs, 16 calibration motifs and 24 fresh dev motifs. Canonical cyclic rotations are separated across splits, excluding 80 previous development motifs. New checkpoint avoids dependency on external weights; results are not a paired checkpoint comparison to LT-LOOPD-04. Rank-8 QKV LoRA plus learned mask, visible known token, 240 updates alternating width 2 and 3, frozen backbone. Teacher loss 3.437879 -> 0.138843; adapter loss 3.385386 -> 1.007541. Teacher correctly generated 576/576 truth tokens, structural ceiling.

128 calibration prefixes (8 per root), 384 action observations, binned minimum suffix softmax confidence at .5/.8 with 8 global-distribution pseudocounts. For candidate width k, conditional expected accepted prefix A, rejection probability p, median verifier cost V_k and already-paid proposal cost D, score deferred (V_k+D)/E[A], immediate (V_k+D+p*V_1)/(E[A]+p). Width-one option also charges D if incurred. Adaptive starts with width 3 except tails and may truncate it. Confidence and policy execution included in measured wall time, but their costs are not separately isolated in the score or profiling. Calibration cost estimates include no one-time training cost. The objective is a heuristic local rate; it does not account for future prefix distribution or device contention. Calibration can change policy choices when timing changes; archived receipts freeze the original cost and policy table. All five speculative arms passed 120/120 full sequence comparisons, with fresh logits and per-loop cache audit after every speculative round (atol=rtol=4e-5); six warmed, rotated timing sweeps checked all 864 output sequences including greedy. Timing excludes prefill, includes draft/verify/rollback/choice, and has no audit cost. One CPU thread; PyTorch 2.10.0+cpu; local runtime 30.625 s.

|Arm|Verifier calls|Verified positions|Draft calls|Draft positions|Accepted/proposed suffix|Correction calls|Median decode s|Speed|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|greedy|576|576|0|0|n/a|0|.379290|1.000|
|w2 immediate|429|717|288|576|147/288|141|.376396|1.008|
|w2 deferred|387|758|371|742|189/371|0|.380754|.996|
|w3 immediate|387|815|219|647|189/428|161|.345086|1.099|
|w3 deferred|303|868|289|854|273/565|0|.312304|1.214|
|adaptive|330|848|316|934|246/518|1|.352790|1.075|

Adaptive choices: 13 width-1 immediate (includes tails), 1 width-2 immediate, 113 width-2 deferred, 202 width-3 deferred. Adaptive is slower than best fixed arm; additional proposal work and confidence/policy costs are plausible explanations, not independently measured causal contributions. Cost medians in ns: V1=664594.5, V2=688891, V3=671039, D2=210798.5, D3=229506.5. No 1.5x gate pass. No real model, GPU, memory profiling or multi-seed inference in this stage. Unit=canonical motif, 24 development units and one model seed; 120 correlated comparisons; no independent confirmation, mechanistic sham/physical dose or significance claim. REDESIGN_OR_PILOT_ONLY.

## Two-block stage scheduler (separate evidence class)

Integer recurrence modulo 31, vocabulary 3, prefix length 2, first block width 3 (known first token, arbitrary suffix), second block width 3 generated from first block's shallow terminal state. Enumerate 81 cases per depth 2/4/8. Additional exhaustive injection enumerates every possible second block, 2187 per depth, exercising acceptance lengths 1..6 including full acceptance. 243+6561=6804 exact finite checks passed. Verify dependency ordering and each cell against serial computation, retain accepted prefix, discard suffix and complete greedily; final states and tokens exactly match serial. Simulated ideal independent unit-time depth workers with a one-tick second draft; control starts second draft only after first block's full-depth completion. First block draft/prefix prefill not charged in either arm. Cancellation after the first mismatch is inferred from the preceding verified token's finishing time; same-tick completed work charged, later work cancelled, remaining tokens repaired serially. The full scheduled state table is computed and cropped, while cancellation timing is calculated analytically. This is not actual asynchronous neural execution, fused attention, GPU traffic, or a hardware performance model. Exhaustive injected proposals are controls, not a realistic acceptance distribution.

|Depth|Ideal ticks overlap/control|Natural shallow-roster cancel+repair ticks overlap/control|Discarded completed cells overlap/control|
|---|---|---|---|
|2|8/9|936/938|74/74|
|4|10/13|1827/1836|373/337|
|8|14/21|3624/3638|1661/854|

All 243 natural shallow proposals have some suffix rejection. Ideal ticks exaggerate achievable improvement when acceptance is low. At depth 8 nearly twice the cancelled work buys only ~0.4% simulated latency improvement. Exact state result is restricted to this finite integer recurrence.

## Replay

Run in this directory on CPU:
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python adaptive_pilot.py
    python pipeline_sim.py

The first command writes adaptive_receipt.json; preserve the archived original receipt before replay, since hardware calibration/timings are variable. The second writes pipeline_receipt.json and pipeline_injected_rows.json; the deterministic exhaustive raw rows are regenerated rather than checked in uncompressed. Original SHA256:
- adaptive_pilot.py 5eb61f984703d45fc5dd2448a64cbb04b697673b22a5981607b76d25ff789500
- adaptive_receipt.json 7719402a675d13288cd473ce0da0224473d58734a599784b37f8707672f96e47
- pipeline_sim.py 8a0a30776b20a7c82f4147860bdda8368d23a50864a4df8ca50aeb4e5e8b04ac
- pipeline_receipt.json fa55f6925530a9ca68fecbf76502ddd8d10f1dcacfdb689ec2ad674b53d66c5d
- pipeline_injected_rows.json 1aeffe0d38cc5f9c41033000b644d3a877c1ede666191c8e5c00814573dc7ee1

Teacher state SHA256 d8358b67abb6ed266430908935fa2294a335386e2a07adfcad22704e6d3bb22b. Stored row and per-arm timing receipts support independent audit. Keep protected checkpoint weights out of Git.

## Next phase

LT-LOOPD-06: direct measured GPU calibration on a frozen accessible real recurrent checkpoint, use fixed width-3 deferred as incumbent, compare a precomputed constant-cost confidence gate (avoid repeated softmax) and early exit from a proposed block. Train wider adapters with diverse continuation structure; evaluate EOS, near-ties, real cache ABI, quantized precision, per-arm VRAM, CUDA synchronization and real prefill/decode costs. Run cross-depth scheduler only after acceptance/work break-even on development; charge abandoned candidates and cancellation. Use fresh independent sources and separately registered confirmation. No GPU work authorized/executed in this pilot.
