# LT-LOOPD-01: diffusion-assisted recurrent decoding

Development reference motivated by [LoopD](https://arxiv.org/abs/2612.03418) and [Floodgates](https://arxiv.org/abs/2611.33896). This is an independent CPU scaffold, not a reproduction of either paper. The frozen 4-loop transformer uses a shared attention/MLP block, learned positions and per-depth caches. A rank-8 QKV LoRA and learned mask jointly draft three tokens during training. Candidate suffixes are verified in a causal block; the accepted prefix is retained, rejected KV entries discarded at every depth, and the target's greedy correction appended. Fresh prefix recomputation checks the cache after each round. No EOS token, batching across sequences, deep-cache drafter, continuous pipeline, tree, GPU kernel, actual model checkpoint or serving integration yet.

## Replay
From this directory, use Python with PyTorch (tested 2.10.0+cpu):
```sh
python gym.py --out receipt.json
```
One CPU thread, seed 20261207. Local run completed in 12.22 seconds including training and audits. A loss decrease and exact token parity are asserted. Floating-point cache comparison uses atol=rtol=2e-5. Cross-build numerical argmax differences must fail closed, not be hidden. All five learned widths use the same width-3 adapter; widths other than 3 are out-of-training-width development diagnostics.

## Results (local CPU)
| Arm | accepted / proposed | verifier calls (384 baseline) |
|---|---:|---:|
| learned width 1 | 33 / 384 | 735 |
| learned width 2 | 37 / 704 | 707 |
| learned width 3 | 47 / 984 | 681 |
| learned width 4 | 52 / 1232 | 664 |
| learned width 8 | 34 / 2352 | 700 |
| forced first-token reject, width 3 | 0 / 1104 | 768 |
| oracle width 3 | 384 / 384 | 128 |

112/112 sequences, 2688 output tokens matched greedy. Training loss 1.0284984111785889 to 0.5334055423736572. All 384 forced rejection rounds recovered. The oracle arm is an upper-control on verifier call counts; its actual teacher drafting and audit compute are excluded from those counts. Counts are not timing speedups: every verification handles a variable number of tokens. The learned arms failed the acceleration gate. No end-to-end speed test was performed.

See compact_receipt.json for per-root prefixes, baseline token strings, and per-arm counts. Every arm's generated tokens matched its root baseline. The replay generates the fuller JSON with per-position acceptance/reach and duplicated output sequences. Original full receipt SHA256 4efb3d900f6ddd3b24f98305e75528f5bec794ae6636b2671d2c6d4e91df2f93 includes non-reproducible elapsed time; source SHA256 4d87acb328155848c73276e7103a26b9c6cc6efe39bb3e8e95daf5ea7e42e3a2.

## Next phase: frozen pretrained checkpoint

* Port the adapter to InkyNano / DataGoblin without changing backbone, tokenizer, baseline recurrence or existing pretraining. Inspect model architecture and cache semantics first. Collect teacher targets at diverse continuation positions (this pilot trained only at position 8). Separate sources by root/document and checkpoint seed, avoid test contamination, and hold out independent tasks.
* Compare learned shallow-cache vs deep-cache drafting and no-adapter/shuffled-target controls, fixed compute and token budget. Train width 3 and explicitly train alternative widths before comparison. Include forced rejection at every position, EOS, context cap, near-tie and cache-branch rollback cases. Require exact greedy sequence parity, including quantized/FP16/BF16 models as separate arms.
* Implement alternating block scheduler first, then interleave shallow drafting and deeper verification across depth, then reusable token trees. Compare real end-to-end decode tok/s and time-to-first-token on identical hardware and model. Report warmup, prefill, discarded work, adapter costs, memory and synchronization. Require >=1.5x measured decode speedup and zero token mismatches on frozen held-out set before advancing. Oracle call-count control is diagnostic only.
* BPD/LoopScope follow-up: preregister root-level difference in draft acceptance under matched norm/rank intervention vs sham at a named recurrent state, with untouched greedy verifier. Register a candidate scientific floor of 5 percentage points at fixed dose, calibrate dose and sham on independent development roots, then compute sample size via EvalMath preflight. No causal claim from probes alone.

## EvalMath evidence gate
Unit: source prompt for decoding tests (16 synthetic dev roots; 96 training roots); one checkpoint seed. Cases: 112 correlated arm/root sequences. Primary endpoint: exact greedy parity; acceleration endpoint >=1.5x wall decode speedup remains unmeasured. Physical intervention dose and sham floor not applicable to this engineering run. Planned/actual arms: 7; multiple widths are exploratory. No sealed confirmation readout, no population independence claim, no mechanistic resolution or power estimate. Verdict REDESIGN_OR_PILOT_ONLY for learned acceleration and mechanism; parity smoke PASS on tested cases only. Causal controls deferred. Consulted [EvalMath skill](https://github.com/MoralityLabAI/EvalMath/tree/main/skills/evalmath-mechinterp-power) and [FSI-01](https://github.com/MoralityLabAI/EvalMath/blob/main/paper/finite_sample_inference.md). Preserve confirmation data for subsequent preregistration.
