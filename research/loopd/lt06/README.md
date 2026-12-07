# LT-LOOPD-06: pre-draft gate and native checkpoint handoff

Development continuation of LT05. Read root AGENTS.md and EvalMath mechanistic-power/FSI-01. LT05 hosted CI succeeded (https://github.com/MoralityLabAI/LoopedTransformers/actions/runs/47788417522). Real checkpoint and CUDA device unavailable in current runtime (torch 2.10.0+cpu). This stage tests CPU synthetic decoding and a finite native-driver contract, not real-model or GPU throughput.

## Mixed-period CPU pilot

Same tied 4-loop width-48 architecture, one fresh seed 20261211; 1800 teacher-train motifs, 384 adapter-fit motifs, 16 calibration roots, 24 fresh development roots, disjoint canonical cyclic rotations and hash buckets. Periods 2/4/5 exclude the prior period-3 family. Development counts 3/13/8 respectively. Teacher trained 320 updates on 57-token sequences; one rank-8 QKV adapter trained 240 steps alternating widths 3 and 5 with teacher-generated on-policy prefixes. All widths are inclusive of the known verifier anchor. Teacher loss 3.491579 -> .286328; adapter loss 2.556219 -> .513393. Teacher continuation truth 529/576 (72/72 period 2; 286/312 period 4; 171/192 period 5). Preserve teacher mistakes as well as correct tokens.

The proposed gate calculates a top-two verifier-logit margin before invoking the shallow drafter. Freeze two calibration quantile edges and a lookup table over widths 1,3,5. Calibration has 112 prefixes and 336 width observations, winsorized per-width timing (10th/90th percentiles), eight global pseudo-observations per bin, objective summed time/accepted tokens. Edges 5.152286 and 6.542149; selected table [5,5,5]. Width 1 in the calibration includes generic verification overhead (the real timing baseline is lean sequential greedy). No evidence for useful gate discrimination. The gate pays topk and host scalar extraction every iteration even when the table is constant. A future implementation can compile a constant table into a fixed-width dispatch. Timing selection is hardware-dependent. Do not infer that width 5 is globally optimal.

|Arm|Full verifier calls|Verified positions|Draft calls|Draft positions|Accepted/proposed suffix|Median decode s|Relative speed|
|---|---:|---:|---:|---:|---:|---:|---:|
|greedy|576|576|0|0|n/a|0.529973|1.000|
|fixed3|303|870|289|856|273/567|0.458514|1.156|
|fixed5|265|1209|252|1196|311/944|0.384677|1.378|
|gate|265|1209|252|1196|311/944|0.395345|1.341|

72/72 speculative sequences match lean greedy; fresh per-depth KV and logits compared after each speculative step (atol=rtol=5e-5). 384/384 timing replay checks across four warmed, rotated sweeps. Timing includes speculative work and policy cost, excludes prefill and audit; actual GPU memory unavailable. 23.045 s total. Teacher hash 35e46608a188541a68cff4e716bebfa62ec0875ad5163504ba8892803dfcf9c6. Gate/width5 exact per-root work counts coincide; no 1.5x gate pass. One checkpoint, adaptive dev roster, no heldout confirmation, no causal effect claim, no sham/dose/power calibration. Motif is experimental unit (24); the 72 arms and 384 replays are correlated, not new roots. REDESIGN_OR_PILOT_ONLY. No ARG-03 access.

## Native checkpoint driver (different evidence class)

`native_driver.py` is a generic deferred decoder/benchmark, no real checkpoint implementation. Native greedy materializes every emitted token. Driver requires backend-specific cache length, crop, fresh-state audit and per-position logits. `test_native_driver.py`: 4/4 unittest tests passed, including exhaustive 27,000 bounded mock cases across prefix, width, forced proposal mismatch, output length, EOS and context cap; 25 additional gate cases; benchmark smoke (4 audit/18 timing rows) and invalid bound checks. These are exact tests of a deterministic mock integer recurrence, not FP32 or GPU proof. Near-tie parity on native kernels, EOS reservation semantics, cache ABI and actual VRAM remain untested. A CUDA synthetic smoke was attempted; fail-closed exit 1: CUDA requested but unavailable; no CPU fallback.

## Replay

From this directory inside LoopedTransformers:

    python gate_pilot.py --device cpu --out replay_gate.json
    python -m unittest -v test_native_driver
    gzip -dc gate_receipt.json.gz > archived_gate.json

Calibration/timing can vary by machine; archived raw receipt records the original decisions. See NATIVE_HANDOFF.md for local RTX 5080 integration. Source hashes in SHA256SUMS; local receipt SHA256 ad055d4d1b0fbb589af26d0571bb5bd1f00f16e50ac49827a3d8313ccc43d36d. The native GPU runner needs an explicit model-specific backend and local weights. Do not infer real model compatibility from the mock.
