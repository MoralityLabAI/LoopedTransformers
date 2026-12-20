# Arm 4B audit | What transfers to Pocket Goblin?

**20 December 2026** · Reviewed [bed6fb7](https://github.com/MoralityLabAI/LoopedTransformers/blob/bed6fb7e5d39e30052ce3a1078a8bbb55111c6b0/research/lean_cgrt_hrm400/lcgrt_v3/arm4b_sudoku_2x2_ablation/REPORT.md) against its [saved results](https://github.com/MoralityLabAI/LoopedTransformers/blob/bed6fb7e5d39e30052ce3a1078a8bbb55111c6b0/research/lean_cgrt_hrm400/lcgrt_v3/arm4b_sudoku_2x2_ablation/summary.json), implementation and regenerated inputs.

**Keep stabilized dense mixing and the stabilized two-state model as candidates.** The reported scores reproduce from the stored counts. The strongest result is the dense model’s advantage over its stabilized peer counterpart on this generator. The study cannot establish superiority over the reference TRM, the proposed mechanism, or transfer to Lean proof search.

## Two findings change the decision

### 1. One solution template covers the entire benchmark

The [generator](https://github.com/MoralityLabAI/LoopedTransformers/blob/bed6fb7e5d39e30052ce3a1078a8bbb55111c6b0/research/lean_cgrt_hrm400/lcgrt_v3/arm4_sudoku_cgrt_vs_trm/sudoku_engine.py#L333-L365) constructs one grid using `1 + (3 × (r mod 3) + floor(r/3) + c) mod 9`. It permutes digits, rows within bands, bands, columns within stacks and stacks, optionally transposes, then removes clues. Despite the comment about random fill, it returns the permuted template directly. All [five Arm 4B splits](https://github.com/MoralityLabAI/LoopedTransformers/blob/bed6fb7e5d39e30052ce3a1078a8bbb55111c6b0/research/lean_cgrt_hrm400/lcgrt_v3/arm4b_sudoku_2x2_ablation/fresh_families.py#L34-L192) use it. Training augmentation uses the same transformations.

I regenerated both datasets from their seeds. Every record matched the local cache. All **1,390 clue grids are distinct**. The repository solver found one solution per puzzle. Its singles propagation left blanks on all 140 Arm 4B out-of-distribution (OOD) puzzles, consistent with the selection criteria.

I then gave a template matcher **only the clues**. It enumerates allowed spatial rearrangements, discards arrangements inconsistent with repeated digits and fills in the digit relabeling. It recovered every reference solution.

| Split | Recovered |
|---|---:|
| Arm 4, all splits | 670 / 670 |
| Arm 4B training | 500 / 500 |
| Arm 4B in-distribution test | 80 / 80 |
| Arm 4B Hard | 60 / 60 |
| Arm 4B Extreme | 40 / 40 |
| Arm 4B Centrosymmetric | 40 / 40 |

This is a search-based diagnostic. It shows a shortcut exists, without identifying how the networks solved any puzzle. The test changes clue layout and difficulty while holding the underlying solution class fixed. Generalization to other solution classes remains unmeasured. A stress test should hold out entire solution classes and include a separately sourced puzzle corpus.

### 2. The baseline omits a central part of the reference TRM

The [reference MLP block](https://github.com/SamsungSAILMontreal/TinyRecursiveModels/blob/c01103738605ba39d1430519b1ee0c62f4c707f8/models/recursive_reasoning/trm.py#L62-L104) applies RMS normalization **after** the token and channel residual additions and uses a gated token mixer. The [local baseline](https://github.com/MoralityLabAI/LoopedTransformers/blob/bed6fb7e5d39e30052ce3a1078a8bbb55111c6b0/research/lean_cgrt_hrm400/lcgrt_v3/arm4_sudoku_cgrt_vs_trm/models.py#L36-L82) applies RMS normalization **before** each branch and leaves the sums unnormalized. Its token mixer is a two-layer SiLU network. Both use a two-state recurrence. They differ precisely where stability is being tested.

The [stabilized local variant](https://github.com/MoralityLabAI/LoopedTransformers/blob/bed6fb7e5d39e30052ce3a1078a8bbb55111c6b0/research/lean_cgrt_hrm400/lcgrt_v3/arm4b_sudoku_2x2_ablation/models.py#L190-L306) also changes width (240 to 232), channel expansion, initialization, input normalization and both adapters. At the training depth of four cycles, the OOD mean is already **71.90% versus 17.38%**. The advantage cannot be attributed solely to preventing late overflow. The reported gains measure a package against this local baseline. A faithful post-normalized TRM control is essential before claiming an improvement over TRM.

## What the numbers support

I recomputed solve rates for 528 combinations of seed, model, family and depth, checked the three-seed aggregates, and reproduced all 96 calibrated model/family/budget estimates and all 12 OOD factorial rows. The six parameter counts match instantiated models, from 936,178 to 945,537. All 18 runs record 2,200 steps, batch size 128, and zero skipped nonfinite-loss steps. These are checks on recorded results. I did not repeat training or GPU timing.

Regenerating the figure reproduced the exact PNG pixels and the SVG apart from the timestamp. A scan of the 11 original Arm 4B files found no personal path patterns. Their committed Git blobs total 1,708,583 bytes. The quoted 1.685 MB does not match that file set.

### Extra depth helped on this generator

Each percentage weights the same 140 puzzles equally within each of three fits, then averages across fits. Differences use integer counts before rounding. K counts loop iterations, T counts outer cycles. A TRM cycle here calls ten mixer layers.

| Local model | Earlier depth | Later depth | Change |
|---|---:|---:|---:|
| Dense pre-normalized | K32 · 71.19% | K96 · 65.24% | −5.95 pp |
| Peer pre-normalized | K32 · 69.76% | K96 · 65.95% | −3.81 pp |
| Dense stabilized | K32 · 80.71% | K96 · 88.10% | +7.38 pp |
| Peer stabilized | K32 · 58.57% | K96 · 67.38% | +8.81 pp |
| TRM local baseline | T4 · 17.38% | T24 · 0.00% | −17.38 pp |
| TRM stabilized | T4 · 71.90% | T24 · 89.76% | +17.86 pp |

For each stabilized model the OOD family means are nondecreasing across the recorded depths, with plateaus. Individual seeds can regress. Peer stabilized on Extreme at seed 29 goes from 25/40 at K48 to 24/40 at K64. Dense stabilized beat peer stabilized in all nine seed–family comparisons at K64 and again at K96. The weighted K96 gap was **20.71 points**. The gain from stabilizing the peer model itself was mixed. At the 4.4848 ms estimate it was +5.00, −6.66 and +0.84 points for Hard, Extreme and Centrosymmetric respectively.

### What fits within the timing budgets

The [calibration](https://github.com/MoralityLabAI/LoopedTransformers/blob/bed6fb7e5d39e30052ce3a1078a8bbb55111c6b0/research/lean_cgrt_hrm400/lcgrt_v3/arm4b_sudoku_2x2_ablation/benchmark_clean_latency.py#L36-L156) times newly instantiated models on batches of 60 Hard puzzles. The reported time is batch median divided by 60, a throughput measure. All families use that calibration. The [interpolation](https://github.com/MoralityLabAI/LoopedTransformers/blob/bed6fb7e5d39e30052ce3a1078a8bbb55111c6b0/research/lean_cgrt_hrm400/lcgrt_v3/arm4b_sudoku_2x2_ablation/run_arm4b.py#L282-L306) connects adjacent depths and holds the last score flat past the end. [Figure panel D](https://github.com/MoralityLabAI/LoopedTransformers/blob/bed6fb7e5d39e30052ce3a1078a8bbb55111c6b0/research/lean_cgrt_hrm400/lcgrt_v3/arm4b_sudoku_2x2_ablation/generate_arm4b_figure.py#L115-L155) uses those estimates.

The claim that stabilized TRM tied or beat every cell is incorrect even under this interpolation. At 4.4848 ms the dense stabilized model leads on Extreme **85.39% to 84.98%** and Centrosymmetric **88.33% to 85.81%**. TRM leads on Hard **89.43% to 88.04%**. The local TRM gain over its baseline across these three families and the two headline budgets spans **65.51 to 88.33 points**.

As a sensitivity check I selected the deepest measured setting whose median fits each budget, without using accuracy to choose the depth. This avoids fractional cycles and picking a different best-scoring depth for every test set.

| Model | ≤ 4.4848 ms · setting, time, weighted OOD | ≤ 7.0278 ms · setting, time, weighted OOD |
|---|---:|---:|
| Dense stabilized | K64 · 3.8382 ms · **87.14%** | K96 · 6.6363 ms · 88.10% |
| TRM stabilized | T12 · 4.0323 ms · 86.43% | T16 · 5.4234 ms · **88.57%** |
| Peer stabilized | K64 · 4.4848 ms · 66.43% | K96 · 7.0278 ms · 67.38% |
| TRM local baseline | T16 · 4.4048 ms · 17.38% | T16 · 4.4048 ms · 17.38% |

At the larger budget the baseline on Hard still scores 16.67% at T16. Its interpolated 2.67% incorporates T24 at 7.5279 ms, which exceeds that budget. The corresponding TRM gain falls from 88.33 to 73.89 points. Dense leads by three solved instances at the lower budget, and TRM leads by two at the higher budget across the three fits. Neither a winner nor equivalence is established.

Timing noise is material. Across 44 model-depth settings, the median interquartile range divided by the corresponding median time was **39.4%**. The two peer anchors had ratios of 46.1% and 48.7%. The script uses 11 fixed-order rounds with CUDA synchronization. The saved file lacks round samples, GPU load traces and checkpoint identities. It cannot independently verify the idle-GPU claim or quantify uncertainty in the ranking. Measure trained checkpoints in randomized order at batch one and at the intended serving batch size.

## What the implementation identifies

- **The graph condition bundles two changes.** [Peer attention](https://github.com/MoralityLabAI/LoopedTransformers/blob/bed6fb7e5d39e30052ce3a1078a8bbb55111c6b0/research/lean_cgrt_hrm400/lcgrt_v3/common.py#L41-L67) adds learned per-head edge biases and masks non-peers. The [loop comparison](https://github.com/MoralityLabAI/LoopedTransformers/blob/bed6fb7e5d39e30052ce3a1078a8bbb55111c6b0/research/lean_cgrt_hrm400/lcgrt_v3/arm4b_sudoku_2x2_ablation/models.py#L51-L187) also bundles post-normalization, depth-scaled initialization, adapter and narrower feed-forward layers. Both loop conditions already normalize the static input. A mask-only effect or a necessary 0.92 cap cannot be inferred.
- **The spectral bound is local.** Recorded checkpoint maxima for the [adapter](https://github.com/MoralityLabAI/LoopedTransformers/blob/bed6fb7e5d39e30052ce3a1078a8bbb55111c6b0/research/lean_cgrt_hrm400/lcgrt_v3/common.py#L119-L189) range from 0.9136 to 0.9157. Projection occurs every fourth optimizer step and on the last step. For fixed input, the loop Jacobian includes the [core](https://github.com/MoralityLabAI/LoopedTransformers/blob/bed6fb7e5d39e30052ce3a1078a8bbb55111c6b0/research/lean_cgrt_hrm400/lcgrt_v3/common.py#L82-L106) Jacobian multiplied by the state matrix. Its norm need not be below one. A regression test constructs a block with state matrix 0.9 times identity and zero residual branches where normalization expands a small difference. This refutes the claimed implication, while leaving the trained dynamics open. Any two non-peer cells already connect in two hops through their row–column intersection. No experiment measured a per-hop decay of `0.92^d` or a particular deduction.
- **Norm overflow is a diagnostic.** At T24 the baseline records an infinite norm and zero solved grids. It records zero grids with nonfinite logits. A norm calculation can overflow with finite inputs. No saved component-level check resolves the cause of failure.
- **Seed labels control the data stream better than initialization.** [Model construction](https://github.com/MoralityLabAI/LoopedTransformers/blob/bed6fb7e5d39e30052ce3a1078a8bbb55111c6b0/research/lean_cgrt_hrm400/lcgrt_v3/arm4b_sudoku_2x2_ablation/run_arm4b.py#L365-L375) precedes [seeding](https://github.com/MoralityLabAI/LoopedTransformers/blob/bed6fb7e5d39e30052ce3a1078a8bbb55111c6b0/research/lean_cgrt_hrm400/lcgrt_v3/arm4b_sudoku_2x2_ablation/run_arm4b.py#L70-L144). Initialization can depend on prior RNG state and model order. Batch draws have a dedicated seed and augmentation uses the reset global generator. The runner did not log the actual streams. The loop and TRM share cell-weighted cross-entropy, but supervision depths, weights, detachments and a TRM halt loss differ. Equal steps and parameter counts do not equalize training compute. Replay of training also requires `--steps 2200` because the default is 2,500.

## Lean evidence and scope

The [Lean theorem](https://github.com/MoralityLabAI/LoopedTransformers/blob/bed6fb7e5d39e30052ce3a1078a8bbb55111c6b0/research/lean_cgrt_hrm400/lcgrt_v3/arm4_sudoku_cgrt_vs_trm/SudokuLean/Sudoku.lean#L355-L363) checks digits, clue preservation and peer consistency. I ran the [certifier](https://github.com/MoralityLabAI/LoopedTransformers/blob/bed6fb7e5d39e30052ce3a1078a8bbb55111c6b0/research/lean_cgrt_hrm400/lcgrt_v3/arm4_sudoku_cgrt_vs_trm/sudoku_engine.py#L515-L611) using Lean 4.33.1 on the 140 cached OOD reference solutions in five batches of 28. They matched the regenerated solutions. All passed with `Quot.sound` and `propext`. This checks valid grids. It says nothing about how the models reasoned or whether they can generate proofs.

| Deepest setting | Solved per seed (17, 29, 43) out of 140 | Mean | Recorded union |
|---|---:|---:|---:|
| Dense stabilized K96 | 115, 116, 139 | 88.10% | 140 / 140 |
| TRM stabilized T24 | 126, 126, 125 | 89.76% | 136 / 140 |
| Peer stabilized K96 | 92, 100, 91 | 67.38% | 114 / 140 |

The original 11 certification chunks add up. [The runner](https://github.com/MoralityLabAI/LoopedTransformers/blob/bed6fb7e5d39e30052ce3a1078a8bbb55111c6b0/research/lean_cgrt_hrm400/lcgrt_v3/arm4b_sudoku_2x2_ablation/run_arm4b.py#L537-L589) retains summary counts and truncated source hashes. It discards the Arm 4B puzzle-level predictions, per-seed hit sets and generated certificate sources. The saved artifacts cannot reconstruct which checkpoint produced a particular solution or independently reproduce the original unions. No checkpoint solved all 140.

For [Arm 4](https://github.com/MoralityLabAI/LoopedTransformers/blob/bed6fb7e5d39e30052ce3a1078a8bbb55111c6b0/research/lean_cgrt_hrm400/lcgrt_v3/arm4_sudoku_cgrt_vs_trm/extrapolation_summary.json), the raw-clue Hard counts were 33 and 35 out of 60 at K32, then 44 and 45 at K64. The gain is **17.50 points**. The 80/90 and 83/90 ID lists contain distinct OOD puzzle IDs for the [extra-feature model and its consensus variant](https://github.com/MoralityLabAI/LoopedTransformers/blob/bed6fb7e5d39e30052ce3a1078a8bbb55111c6b0/research/lean_cgrt_hrm400/lcgrt_v3/arm4_sudoku_cgrt_vs_trm/run_arm4_extrapolation.py#L302-L332). They describe coverage across runs.

## Decision for a compact Lean orchestrator

**Evidence class** — Exact replay of stored arithmetic and finite reference-grid checks. The architectural evidence is exploratory and power-limited. The primary audit contrast compares stabilized dense and stabilized peer at K96 on 140 source puzzles in three clue families, with three training seed labels and one template class. The same puzzles recur at every depth. One puzzle changes a family score by 1.67 or 2.50 points. Even three same-direction independent seed differences would have a minimum two-sided sign-test probability of 0.25 under sign symmetry.

The audit examined six models, four budgets and three OOD families retrospectively. No prospective comparison count, minimum meaningful effect, matched-sham calibration, independent confirmation set or power plan is documented in the reviewed files. Paired puzzle outcomes are unavailable. A paired correctness test cannot be reconstructed from the margins. The reported ± values are sample standard deviations across three fits. They exclude timing uncertainty and variation across solution classes.

**Next test** — Before scaling a controller toward 27B parameters, compare one compact controller alone, with a faithful TRM worker, with a stabilized dense worker and with a stabilized two-state worker. Keep the Lean verifier, retrieval corpus, token allowance, hardware and total wall-clock budget fixed. Track accepted proofs per theorem family, elapsed time, generated tokens, retrieval cost and verifier calls, including failures. For context selection, compare curated MCP retrieval against equal-token unranked retrieval with theorem and proof leakage excluded. Evaluate an LDT hybrid separately once the worker comparison is interpretable.

Use development theorem families for tuning. Freeze the primary contrast, meaningful improvement, control variation and required family count before opening new held-out families. Save every paired outcome, proof, rejection, seed, checkpoint, retrieved context and timing sample. Only a gain in kernel-accepted proofs under the fixed budget would support transfer to this goal.

## Reproduce the audit

From `research/lean_cgrt_hrm400`, using the repository Python environment, run the following commands.

```sh
python -B -m lcgrt_v3.arm4b_sudoku_2x2_ablation.audit_arm4b --lean
python -B -m pytest -q -p no:cacheprovider lcgrt_v3/arm4b_sudoku_2x2_ablation/test_audit_arm4b.py
```

The [replay](audit_arm4b.py) regenerates both datasets in memory by default. Supply `--cache DIR` to read the two existing dataset files, whose split digests are checked. Omit `--lean` for a CPU-only replay without certificate execution. The [recorded results](audit_arm4b.json) combine the CPU replay with the five reference certificate receipts. The [five audit tests](test_audit_arm4b.py) and 33 existing tests passed. No benchmark inputs, training code or historical reports were modified.
