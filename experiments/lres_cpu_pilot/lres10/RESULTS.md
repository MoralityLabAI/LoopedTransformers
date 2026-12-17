# LRES-10: normalization-aware native stabilization preflight

Status: four-root fixed-prompt proxy replication and synthetic native-hook contract qualification pass. **Native Inkling execution blocked**: no local official checkpoint shard or pinned Transformers runtime in the chat CPU environment. No model weights modified, downloaded, or remote requests made. Native R3 parity, behavior, FP-Solve comparison and full repository CI remain unverified.

## Architecture correction

The pinned wrapper at eelbaz/Recursive-Self-Improving-Loopers@765453d13878804c49876a656f39b57a4384dca4, rse_looper/looping.py, resets h and blocks to prelude values on every extra pass, then feeds previous completed and partial block banks into message_input. See also research_gym/inkling_routing_01/{README.md,hooks.py,core.py} and research_gym/ink_fp_audit_01/local.py for the previously established reader and loader contracts. This differs from directly accumulating a residual stream in LRES-09. For positive beta, RMSNorm(beta*x)=x/sqrt(mean(x^2)+epsilon/beta^2); scaling before normalization nearly cancels when epsilon is negligible. BF16 rounding and very small activation magnitudes can break exact invariance. This is a source-derived prediction, not a native activation measurement.

## Proxy replication (not native)

Four independent roots 3600000..3630000, same LRES09 fixed-prompt model, splits, training and metrics; 1600 updates per core; all validation d4 accuracies 100%. Per root 4096 train, 384 unused calibration, 192 validation, 512 test, both families. Grids frozen before running the four roots: scale q*beta (.55,.65,.75,.85,.95,1,1.1); update h+beta*(q-h) (.25,.5,.75,1,1.25,1.5,2); norm cap (0.75,1,1.25,1.5,2,3,4) times the train-only median pass4 norm per memory slot. Select on validation mean of d15, d5..15 macro, path survival across families, no-op if no gain. All arms applied after pass4, separate early audit applies from pass1 without reselection. Chosen scale [.75,.75,.85,.75], update [2,2,2,2] (over-relaxation), cap [.75,.75,.75,.75]. No real native weights, held-out family or Jacobian analysis here.

| Arm | Pointer d15 | Stack d15 | Stack d5..15 macro | Stack survival | Stack d4 early |
|---|---:|---:|---:|---:|---:|
| Ordinary | 24.023 | 1.660 | 47.976 | .098 | 99.902 |
| Update | 41.309 | 7.812 | 65.385 | 2.246 | 98.926 |
| Norm cap | 100 | 83.594 | 90.953 | 64.648 | 100 |
| Scale | 100 | 85.254 | 92.347 | 66.699 | 100 |

Pointer d4 and early d4 100% all arms. Full pointer path survival plain 18.555%, update 36.523%, cap and scale 100%. Scale improves stack endpoint on all four roots and achieves 100% early d4 on all four. Equal process CPU budget, 50ms, three repeats with random arm order, cyclic 64-example batches, complete in-budget batches only: correct endpoints plain 119, update 212, cap 750, scale 823.5. Timing machine-specific. Core training 33.532 CPU s; validation sweeps .574 CPU s; excludes preparation, ordinary evaluation and timing. Reproduce from repo root:

    PYTHONPATH=experiments/lres_cpu_pilot/lres09 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiments/lres_cpu_pilot/lres10/scale_followup.py --roots 4 --steps 1600 --out proxy_receipts.json

Raw proxy receipt SHA256 5c0f6eda4169e701d022d0a86dc166be122931bd702d85e345fba9fb9da5ae31.

## Hook fixture (synthetic, not actual Transformers class)

    python experiments/lres_cpu_pilot/lres10/test_native_hooks.py

PyTorch 2.10.0+cpu, seed 371001, 2 samples x 7 positions x 32 channels, synthetic RMS-normalized two-bank reader with 4 query streams, 12 reads/pass. 30 paired cells (FP32/BF16 x R3/R4/R5 x 5 arms). Six cache guard rejection checks; shape/order/count checks, no change before pass4, exact no-op and R3 outputs, raw bank immutability within fixture and restoration after hook removal. At R4, beta .75, relative L2 change in all delivered messages at first intervention pass (not model logits):

| Site | FP32 | BF16 |
|---|---:|---:|
| Pre-normalization bank scale | 1.3341e-7 | .0020800 |
| Bank delta mixing | .0165510 | .0167491 |
| Post-reader message scale | .25 | .2500166 |
| Message cap relative to pass3 | .2638809 | .2642678 |

All metrics on fixture only. Raw hook receipt SHA256 2266e54040172d99c58ca5a323a131c5c9a996573548405bdbe86fd1b9a6fe8e. Python syntax checks and native runner dry run passed. Native hook checks shape, visit count, bank identity and previous writer match; it does not independently certify no external in-place writes in the native implementation. Native code still needs real HF API qualification.

## Native development run

Use existing packed-expert loader in research_gym/inkling_routing_01/checkpoint.py. Requires local official snapshot and Transformers 5.24.0, verified pinned upstream clean checkout. No downloads or network fallback, CPU default two threads. Existing checkpoint loader requires 19.5 GB packed shard; host RAM guard 4 GiB available. For CUDA optional memory budget with 2 GiB headroom. Base verifies official metadata and weight SHA; edited FP-Solve requires caller-supplied hash plus external provenance (hash alone does not authenticate the edit). Keep original checkpoints immutable. First run prefill only with two roots:

    PYTHONPATH=. python experiments/lres_cpu_pilot/lres10/native_runner.py --snapshot PATH_TO_BASE --upstream PATH_TO_PINNED_RSE --out runs/lres10_base_prefill --device cpu --threads 2 --roots 2 --depths 3 4 --mode prefill --run

Runner compares native R3 and wrapped R3: same top1, max full-logit delta <=.05, relative writer delta <=.005 across all writer visits. Abort on parity or reader/writer contract failure. With depth4, intervention begins at reader pass4, affecting all tokens and all 12 reader calls, never directly edits final coda or stored banks. Arms: plain, bank_scale .75, bank_delta .75 mixing two previous writer banks, message_scale .75 across delivered Q/K/V/MoE, message_cap .75 of same reader/channel per-token pass3 RMS. Identical dose coefficient does not imply equal realized L2 dose. Prefill is diagnostic, not correctness. For paired exact generation grading, rerun with fresh output directory and --mode behavior; use --max-new-tokens 128, --roots 2 then 8 after resource qualification, --depths 3 4 (5 only after R4). Compare edited snapshot with --checkpoint fpsolve --sha256 VERIFIED_EDITED_SHA256 in separate run using same roots, depth and arms. All runs cache-free due to unqualified upstream cache contract. Record raw answers, exact verifier correctness/completion/repetition, timing, RSS, writer RMS, message doses, next-token changes. Native R3 preserved by construction for hooks activated at R4; actual parity remains mandatory.

This first development grid uses beta .75 as a diagnostic dose from synthetic observations, not a recommended native optimum. No paid remote calls, no training. No adaptive parameter selection or authorization claim. It does not yet implement a full closed-form directional native mixer, actual equal-time native comparison, locked confirmation, or Jacobian analysis. After verifying native site sensitivity, calibrate a small grid including identity, compare pre/post sites at matched realized doses, freeze before fresh verifier roots, and evaluate correct-answer losses as well as rescues. A native message-scale null may occur if later layers normalize again. Native behavioral gains over original and FP-Solve are unmeasured.
