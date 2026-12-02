# RSR-01: recurrent sampler replay

CPU pilot, inspired by arXiv:2611.41862. Frozen design before inspecting outcomes.
This is an independent synthetic recurrent model experiment; it is not a replication
of the paper's transformer runs and uses no teacher, network rollout or GPU.

## Registration

- 5 paired seeds (0–4), two exact-oracle task generators (8-node pointer chase and prefix XOR), 3 sampler precisions (FP32, simulated symmetric INT8, INT4).
- Shared two-sublayer tanh recurrence, width 48, depth 1/2/4 for training and 1/2/4/8/16 for evaluation; small model deliberately chosen for CI.
- 48 AdamW updates per cell, 32 examples per update, sampler synchronization every 8 steps. Identical initialization, task roots and common random action uniforms across arms; the actual sampled actions can differ.
- Evaluation uses fresh deterministic roots, 128 examples per depth per seed. Root-disjoint sampling does not imply unique semantic examples; the XOR domain especially can overlap.
- Eight arms: naive policy gradient, truncated importance sampling (cap 2), full-vocabulary score centering, full activation/logit replay, replay with activation trust (tau=.1), loop-boundary/logit replay, rank-4 SVD residual/logit replay, and full replay with fixed-direction local Jacobian trust (tau=.5).
- The reward is exact answer agreement, with a detached expected-reward baseline. Exact scalar oracles cross-check every generated label.
- Separate diagnostic grid: fresh and deterministically perturbed sampler (weight noise sigma=.015), all depths and precisions, same actions and advantages for all gradient comparisons.
- The differentiable reference uses the recorded sampler's quantized/stale weights and state values with identity straight-through quantizer derivatives. This is a specified surrogate, not the true derivative of a discrete quantizer. Gradient cosine, relative error, reference norm, trust retention, and zero-gradient cells are reported.
- Payload estimates count incremental activation and raw-logit replay tensors as FP32 (rank-4 factors for compressed boundaries). The common action/distribution stream is excluded. This is an oracle-compression experiment; it still captures full traces and performs SVD locally, not a demonstrated transport savings.
- All arms evaluate their own trained sampler after final synchronization. Report exact greedy counts, expected verified reward, paired seed deltas versus naive PG, wall time and peak RSS. Do not select a winner from a favorable subgroup without labeling it exploratory.

## CI qualification

Run `python research/rsr01/campaign.py --seed 0 --output results/seed-0.json`.
The workflow runs five independent CPU jobs, with a per-process virtual-memory limit
of 6 GiB and a 12-minute job timeout. Aggregation requires all five seed receipts.
Checks include independent sampler-forward equivalence, score-centering/logit-replay
gradient equivalence, no-mismatch FP32 gradient parity, exact replay logits,
finite gradients, complete diagnostic and training grids and memory accounting.
Null/negative research effects are valid outcomes; only contract violations fail CI.

## Scope

The Jacobian trust arm uses one fixed unit probe and is only a heuristic for the
local state Jacobian mismatch. Its score need not track the whole unrolled
parameter gradient. The current experiment uses fake quantization and a small
recurrent MLP. Actual quantized inference kernels, routing/halting, native
DataGoblin tasks, Inkling rollouts and a Lean proof are follow-up work.
