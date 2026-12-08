# TRM-SET-02: canonical latent closure and an architectural obstruction

Parent: 425a643d5dcfae250ce424a65240c25aad9f095c (TRM-SET-01). Branch: research/trm-set-02-20261208. Evidence classes: descriptive CPU development results, deterministic same-host replay, and a separate elementary real-arithmetic impossibility argument.

## Protocol

Reuse the 512 parent training roots (depth 8, n=4/8). Allocate 1,024 fresh development roots, 32 per universe n=4/8/16/32, depth 8/16/32/128 and ordinary/excluded-motif condition. All 2,304 train, prior development and new development roots have distinct IDs and first-eight-opcode sequences. All 32 local opcode/state combinations are available during training. The per-element architecture factorizes the set operations; larger universe sizes do not test cross-element reasoning.

Four arms, three paired fit seeds (11,23,47), width 16, 482 parameters each, 500 AdamW updates at lr .004, batch 32. Same parent task loss plus .25 times full local primitive BCE for all arms. Persistent and reset controls give zero weight to both closure losses. Local closure gives weight 1 to MSE between T_o(encoder(s)) and encoder(f_o(s)); trajectory adds weight 1 to MSE between actual recurrent outputs and encoded correct intermediate states. Encoder targets are trainable and not detached. All arms compute the auxiliary terms, with their specified weights. Reset uses the parent's straight-through hard membership bottleneck; inference costs differ. The three persistent arms have identical inference structure. No oracle state is given during inference. Weights and loss choices were fixed for this pilot; no loss-weight sweep, norm constraint, detached-target control, opcode-conditioned transition matrix, or matched-sham calibration was run.

Primary endpoint: exact full trace. 1,024 independent task-root IDs; three fit seeds per arm, 12 fits, 12,288 correlated root-fit outcomes. Fit-seed replication is separate. All arms and roots retained; readout exposed for development. No causal intervention dose, calibrated effect floor, preflight, inferential significance, sealed confirmation or causal BPD claim. Numerical closure residual is scale-dependent. Before causal inference, register a matched physical intervention, scientific effect floor, fresh roots, sham calibration and EvalMath preflight.

## Results

| Arm | Strict /3072 | Final /3072 | Primitive /96 | Mean local L2 residual | Mean minimum prototype separation |
|---|---:|---:|---:|---:|---:|
| persistent | 676 | 2084 | 96 | 4.2711 | 3.0351 |
| closure | 7 | 827 | 62 | 0.7931 | 0.8310 |
| trajectory | 2 | 718 | 55 | 0.4943 | 0.4191 |
| reset | 3072 | 3072 | 96 | 4.7311 | 3.0064 |

Strict traces at depths 8/16/32/128 (768 root-fit outcomes at each depth): persistent 335/226/106/9; closure 6/1/0/0; trajectory 2/0/0/0; reset 768/768/768/768. Per-seed strict counts (11,23,47): persistent 248/327/101; closure 0/1/6; trajectory 0/0/2; reset 1024/1024/1024.

Enumerated local words of lengths 1 through 5 starting at every two-bit state: 149,792 prefix endpoints per fit, 1,797,504 endpoints total. At length five (393,216 endpoints per arm pooled over three seeds), exact local output counts were persistent 359510, closure 199126, trajectory 167974, reset 393216. Earlier nodes and all arm/seed counts are in the deterministic receipt. These are finite word-endpoint counts, not independent roots or arbitrary-depth proofs. All 96 scalar-radius invariant-box screens (8 radii per fit) failed; 72 concern persistent policies, 24 concern the reset control's underlying continuous cell. The screen is ordinary float64 arithmetic, not a rigorous directed-rounding certificate; failure of this sufficient condition does not exclude other invariant regions.

## Exact obstruction (separate mathematical evidence)

Let the four canonical vectors be e_00,e_01,e_10,e_11. Suppose for every state s and opcode o the transition T_o(e_s)=tanh(W e_s+b_o) equals e_{f_o(s)}, coordinatewise, with one shared matrix W and an arbitrary opcode bias b_o. For each output coordinate j and pair s,t, the sign of T_o(e_s)_j-T_o(e_t)_j is the sign of W_j(e_s-e_t) by strict monotonicity of tanh, independent of o.

Take s=00,t=11. Complement A maps these inputs to 10,01; complement B maps them to 01,10. Exact closure requires the sign of e_10,j-e_01,j to equal its own negative, so e_10,j=e_01,j for every coordinate. Take s=01,t=10 and repeat: the targets are 11,00 versus 00,11, giving e_00=e_11. Hence an injective canonical representation of the four states cannot satisfy the full exact closure equations in this architecture, at any finite width. The result is independent of training, the size of the data, and the readout. It applies to exact equality to one canonical vector per state. It does not rule out correct approximate trajectory execution, multiple latent representations per state, or opcode-conditioned linear weights.

A quantitative version: for either reversed target pair p,q, let D=||e_p-e_q||_2. In each coordinate at least one of the two opcode output pairs is ordered opposite to (or tied relative to) its target pair. Its sum of squared endpoint errors is at least (e_p,j-e_q,j)^2/2, by projection onto the halfspace of ordered scalar pairs. Summing across coordinates, the four transition errors have summed squared norm at least D^2/2. Thus at least one has L2 error >= D/sqrt(8). This supports a structural tension between separation and canonical closure. It is not a proof of the learned optimization dynamics.

## Verification

CPython 3.13.5, torch 2.10.0+cpu, one CPU thread and deterministic algorithms. Two full executions produced byte-identical full receipts. Python compilation passed. All 12,288 per-root strict/final scores were verified against the full trace masks and bit-error count consistency; root lists regenerated. No hosted CI, cross-host numeric replay, wall-clock comparison, saved weights, or native TRM run claimed.

From this directory:

    python -m py_compile experiment.py verify.py
    python verify.py
    python experiment.py
    python verify.py receipt.json

Remote archive strict_final.xz.b64 stores base64(xz(raw uint8 bytes)), seed 11/23/47, arm persistent/closure/trajectory/reset, lexicographically sorted cohort keys n/depth/motif, then root order. Bit 0 is full trace exactness; bit 1 is final correctness. All 12,288 records are present. The full 267,740-byte JSON receipt (including masks, bit errors, root IDs, geometry, word counts and box screens) is hash-locked and reproducible from source; it is supplied separately in the local download, not uploaded in full through the GitHub text connector.

SHA-256:
- experiment.py: 9d4f3607d12063424dec1c8d1bbe3f2f611a241e02c66c553c3e969c81150358
- parent experiment.py: ae0b4581c0cd8261a9b149c5c20f7b98026e88874cac78c9b50a4c6c9d0eead8
- verify.py: d4c040deb53831ebcfb9fd36ab1efbea0d26dc52afec4e8747c2669f54066393
- strict_final.xz.b64: ddc105083f1843dca1a609381a88eb8ad8593bdaa60dec1e0b1bcb5691a007f7
- decoded archive: 4ca5f2f1e73167338f4fbc1a4b79328fc2c7d6473f3ffc2e1f415d5db2f8a9c0
- full receipt: d62fd9d87b7d0ca4aca2853196acce89c8abe6e27cb5994dc87626971af0eec9

## Next action: REPAIR_OPCODE_CONDITIONING

Test T_o(h)=tanh(W_o h+b_o) or a shared matrix with a low-rank opcode-conditioned delta. Freeze noncollapsing state codes, include a fixed-code readout-margin control, and compare matched-cost parameter budgets on fresh roots. An exact four-state one-hot transition-matrix interpreter is the constructive algebraic ceiling: each column is the one-hot successor of that source state. The goal is a continuous learned implementation with positive separation, low closure error and exact strict traces; use robust invariant-region conditions only after primitive fidelity passes. Preserve the discrete reset comparator. A successful finite construction will be evidence for this toy transition system, not automatic generalization to BPD or native TRMs. No confirmation authorized.
