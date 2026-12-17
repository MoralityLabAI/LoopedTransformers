# LT-LOOPD-02: trained synthetic teacher

CPU development pilot on the same tied recurrent backbone as LT-LOOPD-01. Motivated by LoopD and Floodgates; the deep-cache arm is a matched cache-depth ablation, not a full Floodgates reproduction. No real DataGoblin/InkyNano checkpoint was available in the execution runtime. Model training uses 250 updates with batch 24, sequence length 25, three-distinct-token periodic motifs. Canonical cyclic rotations are hash partitioned into teacher-train, adapter-fit and dev buckets. One checkpoint seed; 2400, 384, 24 unique motif roots respectively. Adapter fit uses six prefix lengths 6/10/14/15/19/23, matched initialization and 180 AdamW updates. Width 3 throughout. Shuffled targets are a fixed within-batch cyclic derangement. Untrained adapter is a zero-update control. Teacher weights hashed before and after adapter work. Synthetic motifs and checkpoints are generated from seeds, no protected data.

## Replay

From research/loopd, Python and PyTorch 2.10.0+cpu:
```
python trained_pilot.py --out replay02.json
```
Compare token strings, row counts, teacher hash, losses and acceptance against trained_receipt.json; elapsed times are environment dependent. Local run took 25.285 s including training, audits and timing. Source SHA256 9ef26c7fb76f03c1f340b3f1cce7d893b729885113822ca6ca30324c3c461ba0; local original receipt SHA256 6772bdfc75a9a3525415c87b0823a0f7a5e25340c2d7badcffd528e29782d6ef.

## Result

96/96 normal speculative arm/root sequences and 72/72 forced rejection tests matched sequential greedy exactly (all three first-round rejection positions, 24 roots). Every audited cache and next-token logit vector matches fresh causal recomputation within atol=rtol=3e-5. Teacher truth accuracy 361/576; training loss 3.489 to 0.311. The shallow adapter outperformed its matched controls in development acceptance. All arms failed the 1.5x speed gate.

| Arm | Accepted / proposed | Verifier calls | Median full decode + prefill wall s | Relative speed |
|---|---:|---:|---:|---:|
| baseline | n/a | 576 | 0.361204 | 1.000 |
| shallow | 304/977 | 616 | 0.540816 | 0.668 |
| deep | 124/1307 | 909 | 0.752446 | 0.480 |
| shuffled | 66/1488 | 1025 | 0.863448 | 0.418 |
| untrained | 95/1415 | 970 | 0.797627 | 0.453 |

Timing: single CPU thread, batch one, 24 output tokens per prompt; 3 warmed sweeps with rotated order, audit disabled, draft and correction compute included, training and audit excluded. Per-position accepted/reached counts and baseline tokens in the receipt. Count denominator includes invalidated suffixes. Full-verifier calls are not FLOPs or memory traffic. Relative speed includes prefill and is not a pure decode throughput result.

## Limits and next experiment

The backbone learned positional embeddings on positions 0..23 only, while development generation may extend to 41. This extrapolation confounds long-continuation results; adapter fit uses teacher-generated continuations but mostly short prefixes. LT-LOOPD-03 should pretrain over every position in the intended context, calibrate teacher task quality over the full 24-token generation window, fit on on-policy rolled prefixes, and include a free known-next-token anchor (available in verifier logits before the draft), with matched no-anchor controls. Freeze fresh roots before any new comparison. Charge adapter, verifier, and discarded KV traffic; separate prefill and steady-state timings and peak RSS. Then build the cross-depth pipeline and tree with identical greedy semantics and measure actual throughput. GPU/real-model pilot requires local weight access; record checkpoint identity, precision and cache ABI before execution. No pipeline/tree, EOS/context boundary tests, peak-memory measurement, or real checkpoint results in this run.

EvalMath: unit = cyclic motif root, n_units=24 dev, n_cases=96 paired arm/root sequences plus 72 correlated fault tests; one checkpoint. Primary engineering contrast = exact greedy parity and >=1.5x speed. Planned/actual four draft arms, three timing repetitions, development only. Physical causal dose, matched-sham tail, power and sealed confirmation are not established. Shuffled-target and untrained adapters are engineering controls; they do not identify a mechanism. No significance or equivalence claim. REDESIGN_OR_PILOT_ONLY. ARG-03 held-out data untouched. 
