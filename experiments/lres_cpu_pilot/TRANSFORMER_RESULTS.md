# LRES-08: natural depth extrapolation in a tied two-block transformer
2026-11-30. Positive matched-pass pilot; competence and equal-CPU gates not fully met. No native Inkling or paper-scale LoopRes replication.

## Reproduce
```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiments/lres_cpu_pilot/transformer.py --roots 8 --steps 1800 --base 2200000 --out transformer_receipts.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiments/lres_cpu_pilot/fused_audit.py --source transformer_receipts.json --out fused_receipts.json --roots 0 3
```
PyTorch 2.10.0+cpu, single-thread deterministic algorithms. Local protocol written before smoke; 300-update smoke seed 2100000 failed competence (22.9%,26.0% validation d4); 1800-update smoke seed 2110000 qualified (99.0%,100%). Both excluded. Training steps frozen at 1800 before primary seeds 2200000..2270000. Resume after transient transport interruption used per-root atomic receipt checkpoints. Eight roots, 2048 train / 384 calibration / 192 validation / 512 test tapes per root, evenly split between two families. Within root, initial-state/family/four-op prefixes are disjoint across partitions; atomic transitions and shorter prefixes may repeat.

Task families: affine permutations s <- a*s+b mod 8, and XOR translations s <- s XOR op on three bits. Each pass consumes a new external operation embedding. The recurrent memory consists of two 16-dimensional tokens, followed by one op token with learned position vectors. Two distinct pre-norm self-attention/MLP blocks (two heads) share weights across passes, with residual connections, no explicit graph or symbolic transition in the core. Readout is linear in flattened memory. Train supervised on exact states through four passes using AdamW lr .004, batch 48, gradient clipping 1. No artificial faults. Evaluate natural out-of-trained-horizon sequential transduction; this differs from repeated reasoning over a fixed prompt.

Fit after pass four using directions U=[q-h,g-h,previous_g-h,h], where g,q are current first/second block memory outputs. Class logit anchors average training logits at passes 1..4, pooled across both families. Collect ordinary rollout states at passes 5..8 on the 192 affine calibration tapes, regress readout-projected U onto anchor(target state)-readout(h). Identity-centered ridge lambdas .001,.03,.3,3 plus exact identity; clip coefficient values to +/-3. Select using affine validation mean of endpoint, late mean accuracy and full late-path survival, ties prefer identity. Fit and validation selection use affine only; XOR is held out from coefficient fit and selection but included in core and anchor training. Controls: scalar q-h, random width-four dictionary with q-h and three fixed orthonormal directions, shuffled target labels (globally permuted within affine fit rows), validation-selected scalar grid [0,.5,.75,1,1.25,1.5,2], ordinary core and stop4. All arms make 16 calls; stop4 discards all updates after pass four and cannot consume subsequent operations, so is only a diagnostic, not a realistic reasoning early-exit control. Dictionary width matched to random, empirical algebraic rank not measured. No authorization gate, adaptive coefficients, Jacobian measurement or native BPD attribution in this pilot.

## Primary results
Mean across eight roots, exact accuracy %. Survival means every state correct at passes 5..16 (not all 16).
| Family / arm | d4 | d8 | d16 | late mean | survival |
|---|---:|---:|---:|---:|---:|
| Affine plain/fixed/shuffled | 96.48 | 85.35 | 65.23 | 78.38 | 51.37 |
| Affine random | 96.48 | 85.25 | 66.06 | 78.33 | 51.32 |
| Affine scalar | 96.48 | 85.45 | 65.92 | 78.41 | 51.32 |
| Affine native | 96.48 | 85.99 | 72.80 | 81.83 | 60.50 |
| Affine stop | 96.48 | 11.96 | 13.48 | 12.29 | 0 |
| XOR plain/fixed/shuffled | 98.68 | 93.99 | 81.49 | 90.14 | 71.63 |
| XOR random | 98.68 | 93.36 | 81.20 | 89.72 | 71.29 |
| XOR scalar | 98.68 | 93.60 | 81.30 | 89.84 | 71.29 |
| XOR native | 98.68 | 94.92 | 88.13 | 92.81 | 81.93 |
| XOR stop | 98.68 | 12.84 | 12.21 | 12.55 | 0 |

Native d16 paired gain vs plain/fixed: affine +7.568 pp [3.760,11.377]; XOR +6.641 pp [1.611,14.111]. Root bootstrap 10000 draws seed 87, unadjusted exploratory percentile intervals. Six positive roots, two ties (identity) in both families; same signs for late and survival gains. Root-specific d16 gains affine [0,3.52,0,16.80,11.72,10.94,7.81,9.77], XOR [0,.39,0,30.08,5.86,5.86,1.95,8.98]. All fixed and shuffled arms select identity. Seven roots pass preregistered 90% per-family validation d4 threshold; root 7 affine 89.58%, included in all-root primary aggregate; seven-qualified-root sensitivity affine 68.30->75.56%, XOR 83.76->90.07%. Preservation of d4 is by construction, as the mixer starts at pass five. No fully independent locked replication. All natural failures arise under extrapolation, not synthetic corruption.

## CPU and fused implementation
Primary 50ms process-CPU budgets, cyclic 64-example batches, only completed batches counted; fixed arm order, one measurement per cell, repeat examples possible. Mean correct endpoints per budget: plain 347.75, native 320.875, random 313.875, fixed 335.625. Primary equal-CPU gate fails. Training 91.978 CPU s; calibration/selection 3.974 s (anchor construction excluded); ordinary test rollout 1.590 s. All machine-specific.

Algebraically, h+Ua = (1-a0-a1-a2+a3)h+a0*q+a1*g+a2*previous_g. No dictionary materialization needed; skip mixer entirely for exact identity. Post-hoc audit on reconstructed roots 0 (identity) and 3 (large natural failure and successful repair), not independent new seeds. Assert reproduced endpoint accuracies, compare all 512 endpoint predictions; stack/fused agreement 100% each, maximum logit differences .000354 and .000175. Five 100ms trials per arm per root, randomized arm order, cyclic 64 batches. Mean correct endpoints:
| Root | Plain | Stack | Fused |
|---|---:|---:|---:|
| 0 | 952.0 | 847.4 | 952.0 |
| 3 | 464.4 | 573.6 | 620.4 |
This is implementation feasibility, not an eight-root equal-budget result. Audit retraining 22.654 CPU s; timed probes additional. Model checkpoints not retained; reconstructed from seed and configuration. Primary receipts SHA256 0d30711bb97b9a0a36d9e8414823d1565515920ac620d4297b056a1f64731b5c; audit receipts 752a6ee1186e52d684ac8986b45a7ddfa07bb87f6159fff05e25ba1f062829ed.

## Decision / next gate
Partial pass for natural tied-transformer depth extrapolation with four calibrated signed coefficients. The core already learns the underlying operations and receives a fresh operation each pass, so do not equate the result with latent reasoning depth on a fixed input. Require a fully qualified, independently seeded fixed-prompt iterative-reasoning campaign (e.g. pointer chase or bounded stack), comparison against learned structural-only and full LoopRes-style mixers, ordinary additional training, and equal CPU budgets using the fused implementation. Separate relative-depth and task-conditional progress supervision; evaluate clean trained-depth intervention (currently bypassed), actual rank, trajectory survival, held-out families and Jacobian amplification. Native Inkling validation, full repository CI and calibration-trained authorization remain outstanding.
