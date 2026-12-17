# LT-LOOPD-03: known-token anchoring

CPU development experiment, stacked on LT-LOOPD-02. Reproduce with Python and PyTorch 2.10.0+cpu on Linux from this directory:
```sh
python anchored_pilot.py --out replay03.json
```
Source SHA256 da3e51c966aadb2c1ec460efe47a8f7363520b629448f87afd52fa99e7855ee8. Raw receipt SHA256 99b3155dbce714a4a443d479dd43896d0d5b67787e38d2227af34ebcc7699315. Numerical replay can depend on build; wall time varies. Greedy mismatch fails closed. Model state reproduced from seed.

## Protocol
Train one tied four-loop teacher for 350 AdamW steps, batch 24, on 2400 three-token periodic motifs with sequence length 57 (input positions 0..55). Fit on 384 disjoint motifs at six lengths (6,10,14,18,22,26) after teacher-generated rollouts of (0,3,6,9,12,15) tokens. The 24 new development motifs exclude all prior LT-LOOPD-02 dev motifs by canonical rotation. Each rank-8 adapter uses matched initialization and 240 updates. Vanilla predicts all three slots. Hidden and visible anchor both insert the verifier's already-known next token before verification; both train only slots 2 and 3, and visible alone receives the embedding at slot 1. The guaranteed token is excluded from speculative acceptance counts. Single-token tails bypass draft in both anchored arms. All full-verifier calls, correction, cache writes, and candidate drafting are charged. Five warmed sweeps rotate arm order; decode and whole sweep wall time are stored separately. Peak RSS is entire process, not per-arm or GPU VRAM.

## Results
Teacher truth 576/576; pretrain loss 3.45215 to 0.13531. 72/72 ordinary speculative sequences, 96/96 forced first-round suffix rejection cases (positions 2 and 3, both anchored arms), and 216/216 short output cases (1,2,4 tokens) match greedy. Audit compares current logits and all layer KV caches with fresh causal recomputation (atol=rtol=4e-5). Teacher hash unchanged after fitting and evaluation.

| Arm | Spec accepted/proposed | Verifier calls | Verified positions | Median decode s | Speed | Median whole sweep s |
|---|---:|---:|---:|---:|---:|---:|
| Greedy | n/a | 576 | 576 | 0.474403 | 1.000 | 0.498191 |
| Vanilla | 447/696 | 373 | 825 | 0.485169 | 0.978 | 0.505865 |
| Hidden | 262/403 | 314 | 717 | 0.400437 | 1.185 | 0.420531 |
| Visible | 269/400 | 307 | 707 | 0.414109 | 1.146 | 0.440304 |

Visible anchor has 8 better, 4 worse and 12 tied per-root acceptance fractions versus hidden. Pooled difference 2.24 percentage points; descriptive development result only. Hidden arm fastest in this run. Total process RSS 359692 KiB; run 33.16 s. Both anchored arms exceed baseline in median timing; none meets >=1.5x advancement gate. The greedy output has a structural ceiling on this easy generator. Vanilla has a different loss and denominator; the matched anchor contrast is hidden vs visible only. Single teacher, adaptive development sequence, no causal sham or sealed confirmation, no inference of equivalence or significance. Evidence unit = motif (24 roots); 72 correlated ordinary cases, 96 fault and 216 short-generation checks. EvalMath verdict REDESIGN_OR_PILOT_ONLY. No ARG-03 held-out data accessed.

## Next phase
Test lazy correction: keep the verifier's next guaranteed token pending until the next block so rejected suffixes do not require a separate full-depth corrective call; after full acceptance keep the bonus next token pending as well. Verify against immediate correction and greedy at every prefix, including EOS/context bounds and tail, without dropping cache or position costs. Freeze a new independent root set. Compare wall time, speculative acceptance, full verifier invocations, verified positions and peak per-arm memory; retain 1.5x speed and exact parity gates. Then port a real frozen checkpoint and implement the cross-depth pipeline and tree. Real checkpoint, multi-seed confirmation, EOS/context limits and GPU work remain outstanding. No claim to reproduce LoopD or Floodgates speedups.
