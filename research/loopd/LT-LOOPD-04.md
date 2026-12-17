# LT-LOOPD-04: deferred correction and fair timing control

Development experiment stacked on LT-LOOPD-03. Same regenerated frozen teacher (SHA256 08a8d9c5e9acf4fb260c14d212aee618d4006d5a590b09787d2f29b11c049a43), same training roster and two matched rank-8 adapters, 32 new canonical cyclic motif roots (seed 105) excluding the 48 previous dev motifs. One CPU thread, PyTorch 2.10.0+cpu, 24 generated tokens per ordinary sequence, width 3 including guaranteed anchor. No real checkpoint/GPU available. No new claim about trained-model reasoning.

## Algorithm and invariant

At loop entry, all emitted tokens have materialized per-depth KV. Retain the longest verified candidate prefix, stop at accepted EOS, crop every recurrent cache to its length and keep the corresponding causal verifier logits. The next greedy token is available from those logits. Immediate correction materializes it separately after rejection; deferred correction holds it unemitted until the next verification block, where it is the known anchor. Full acceptance also leaves the next token known and unemitted. Both paths materialize every final output token, even at a short tail or EOS. The function internally audits final cache materialization but returns tokens/counts/timing rather than exposing a resumable cache API. Proof sketch: given the exact causal prefix cache/logits, the known anchor equals the greedy next token; each subsequent accepted slot equals the verifier argmax conditioned on the same prefix; cropping removes rejected causal suffix state. Induct over accepted prefixes. Floating-point parallel vs sequential kernels can diverge near argmax ties; finite FP32 replay is evidence only for tested cases.

## Replay
From research/loopd:
```sh
python deferred_pilot.py
python timing_control.py
```
First run generates deferred_receipt.json; second reads it and asserts the regenerated teacher hash and root roster. Timing results depend on environment. Compare token outputs and integer counts separately from elapsed times. First source SHA256 8a1582f4cc83647ef0e2d3891a7f82384fe9e44fd88b4428222db1252b4d3b20, receipt d14d4a44789e5f982cd7924790f3d9dba2c7853a7402cfb3cedf950ad3fcd780; control source ee518e0d0f7872daf54f7169672eeb013b5e961a310285298e29278fbf215c8b, receipt 1b022fa46f61f790ed647cfb948ac50c0c79c793923734d09a3c426307274e68. Original run 64.36 s with training/audits/timing, peak whole-process RSS 358136 KiB.

## Engineering outcomes

128/128 ordinary parity, 256/256 forced first-round suffix rejection, 512/512 tails (0/1/2/4), 384/384 synthetic EOS, 512/512 context-cap boundaries (remaining 0/1/2/3 at cap 56), 128/128 perturbed prefixes: 1920 speculative checks. Cache tensors and last logits checked against fresh prefix recomputation after each audit round, atol=rtol=4e-5, argmax exact. Additional 1152/1152 output checks in six timing-control sweeps (includes both greedy arms). Teacher output 768/768 truth tokens on ordinary motifs, a structural ceiling. Nonordinary audit outcomes are asserted and counted; only ordinary per-root token strings/counts and sweep timing are stored as rows. The EOS marker is a selected toy vocabulary token, not a reserved pretrained tokenizer EOS; forced faults exclude EOS. Invalid prefixes, near-ties, resume through external KV API and non-FP32 precision are not fully tested.

| Arm | Accepted/proposed | Verifier calls | Verified positions | Draft calls | Reject rounds | Separate correction calls |
|---|---:|---:|---:|---:|---:|---:|
| greedy | n/a | 768 | 768 | 0 | 0 | 0 |
| hidden immediate | 370/537 | 398 | 935 | 276 | 111 | 111 |
| hidden deferred | 419/652 | 349 | 1001 | 333 | 138 | 0 |
| visible immediate | 372/538 | 396 | 934 | 277 | 107 | 107 |
| visible deferred | 412/661 | 356 | 1017 | 338 | 145 | 0 |

Initial generic greedy comparator included speculative validation and cropping per token. Its apparent 1.529x hidden-deferred speed failed the comparator audit. Retain those results for provenance and use the lean sequential control instead. The control reruns all arms, balances their order with six rotated sweeps, includes all draft/verifier/correction costs, excludes auditing, and checks the same outputs. All arms materialize final output. Ratios of medians; no population inference.

| Arm | Median decode s (excl prefill) | Speed vs lean greedy | Median full sweep s | Full speed |
|---|---:|---:|---:|---:|
| lean greedy | .584323 | 1.000 | .613929 | 1.000 |
| generic greedy | .625759 | .934 | .653417 | .940 |
| hidden immediate | .438550 | 1.332 | .470306 | 1.305 |
| hidden deferred | .440676 | 1.326 | .469875 | 1.307 |
| visible immediate | .453291 | 1.289 | .483535 | 1.270 |
| visible deferred | .467861 | 1.249 | .495942 | 1.238 |

Timing variability is large (see all six samples). No 1.5x gate pass or established deferred-correction wall-time benefit. Hidden immediate has the highest decode median speed; tiny hidden full-sweep difference is inconclusive. Fewer calls but more positions and drafts explain why call count alone is not a sufficient metric.

## Hardware break-even and next phase

Use first-order work model cost = a * verifier calls + b * verified positions + c * draft calls with nonnegative coefficients. For hidden deferred to beat hidden immediate on these rows: 49a > 66b + 57c. For visible: 40a > 83b + 61c. These are arithmetic break-even conditions for this model, not measured hardware parameters; attention length, cache copies, draft widths, and kernel fusion change the cost. LT-LOOPD-05 should calibrate costs on the local real checkpoint and build an adaptive draft-width/deferral controller against both fixed policies. Freeze new roots, charge profiling and fallback, separate prefill/decode and memory traffic, retain failed arms. Use a CPU simulator for cross-depth scheduling before real GPU timing. Real DataGoblin/InkyNano weights, cross-depth pipeline, reusable tree, CUDA optimization, GPU peak memory, multi-checkpoint generalization remain open.

EvalMath: 32 development motif units, one checkpoint, 128 correlated ordinary arms plus 1792 correlated faults/boundaries; 1152 timing replay outcomes reuse roots. Primary engineering outcomes exact greedy parity and >=1.5x lean-baseline decode throughput; planned four speculative arms, actual four plus generic/lean greedy. No mechanistic intervention dose/sham envelope/power/independent sealed confirmation. REDESIGN_OR_PILOT_ONLY. Do not count checks as independent roots. No significance/equivalence claim, no ARG-03 held-out access. Decision to add stronger greedy comparator was post-observation and documented. 
