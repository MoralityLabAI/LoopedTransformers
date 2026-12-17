# CATLOOP-13: learned observable quotient refinement

Public synthetic development pilot. An unconstrained six-dimensional tanh recurrent network with 259 parameters learns a scalar output from a four-state grammar. Every operator has its own learned affine map shared across visits. The oracle tracks two bits, with only the first immediately visible; empty and swap suffixes distinguish all four reachable states. Independent oracle parity checked 9331 words.

Six paired seeds; 640 Adam updates of 12 words each. Terminal and random-prefix arms consume one label per word; dense supervision consumes all prefix labels with per-word normalized loss. All arms share the same training words and initialization. Training words may repeat; every fit/dev/test/long/patch word is unique and disjoint from the other banks and training. All banks share a public grammar. No native model runs or prospective power.

Start with the model's binary output. Greedily add the actual model's output after one operation when it reduces development majority decoding errors by at least two points, up to three total binary coordinates. Oracle states supervise refinement; preserve a colliding pair split by each addition. Fit a majority decoder and abstract successor table on a separate fit bank. Unseen signatures/transitions count as failures. Final ordinary and longer banks are excluded from selection. Sampled closure is not an all-depth proof; binary coordinate count is not intrinsic real dimension.

For the first selected suffix, compare a future-gradient direction projected into the current scalar-head nullspace against random head-null and double-tangent-null edits. L2 norm 0.20; current logit preserved to 1e-10. Orient edits toward reducing correct-label margin. Record future changes, correctness corruption/recovery, radius and off-box edits. These are constructed tangent controls, not reachable donor or native BPD mediation tests. No calibrated sham floor or causal confirmation.

| Supervision | Visible accuracy | Head-only semantic | Refined semantic | Refined closure | Long semantic | Long closure |
|---|---:|---:|---:|---:|---:|---:|
| terminal | 100.00% | 50.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| random_prefix | 99.38% | 49.69% | 99.06% | 99.67% | 98.44% | 99.50% |
| dense_prefix | 100.00% | 50.00% | 99.69% | 99.93% | 99.79% | 99.91% |

Run `node research/catloop/quotient.mjs > quotient.json` for the full receipt. The compact committed summary retains learned weights, decoder, table, alias witnesses, outcome triples and perturbation summaries. The full CI artifact retains per-root perturbations. Zero model calls. Native transfer remains pending.
