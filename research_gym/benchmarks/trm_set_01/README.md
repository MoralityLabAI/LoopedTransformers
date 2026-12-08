# TRM-SET-01: two-register set programs and persistent-state composition

Parent: 42660ccec610317563e0684f83ec3aa3697700f0 (TRM-LOGIC-03). Branch: research/trm-set-01-20261208. Evidence class: exact finite oracle checks, descriptive learned-policy development results, exact same-host replay.

## Protocol

The universe has n elements. Two registers A and B store subsets as bitmasks. Eight operations: A := A union B, A := A intersection B, A := A minus B, complement A, B := A, swap A and B, complement B, A := B. The exact integer-mask interpreter agrees with the independent elementwise truth table on all 2,048 opcode/subset-pair combinations for n=4, and 32 local one-element transitions.

Train on 512 unique program-prefix roots (256 each at n=4 and n=8), depth eight. Exclude the adjacent swap/copy-A-to-B motif throughout training. Development has 768 distinct roots: four universe sizes (4,8,16,32), three depths (8,16,32), two motif conditions, 32 roots per cell. The forced-motif condition inserts the excluded adjacent instructions at a random legal position. Ordinary development excludes the motif. No duplicate first-eight-opcode sequence across the 1,280 train/development roots; no root-ID overlap. The deterministic generator and root lists in the replay receipt preserve the split. The train/development split is public and already exposed. There is no sealed confirmation cohort.

Both policies have 482 parameters, width 16 per element, identical encoder, tied transition cell, opcode embeddings and readout. The persistent arm passes the continuous latent vector directly to the next instruction; the reset arm passes its own hard-decoded two membership bits through its encoder. Straight-through gradients implement the discrete reset during training. Initial inputs, supervision and batch schedule match; later inputs are the policy's own states, never oracle states. Every intermediate target is supervised. Three paired fit seeds (11,23,47); 500 AdamW updates, lr .004, batch 32, alternating training universe size. No pretrained checkpoint, native TRM or GPU. No learned corruption-repair arm in this initial study.

Parameter counts and core widths match. Total arithmetic is unequal: reset performs extra encoder, sigmoid and threshold operations, and its gradient path differs. No timing or compute-matched advantage asserted.

Unit: task root, 768 development roots; fit seed is a separate replication level, 3 per architecture. 4,608 root-fit outcomes and 86,016 per-instruction outcomes are correlated repeated measurements, not independent samples. Primary descriptive endpoint: entire program trace exactly correct in both registers at every instruction. Secondary: final exact answer, intermediate exact-state count, bit errors, initial local primitive fidelity. All arms reported. No registered causal dose, matched sham, calibrated scientific minimum, power analysis, inferential significance or confirmation authorization. Use EvalMath preflight on independent fresh development roots and matched shams before a causal intervention or confirmation claim.

## Results

| Policy | Seed | Primitive /32 | Strict trace /768 | Final /768 |
|---|---:|---:|---:|---:|
| persistent | 11 | 32 | 89 | 397 |
| persistent | 23 | 32 | 375 | 597 |
| persistent | 47 | 31 | 87 | 376 |
| reset | 11 | 32 | 768 | 768 |
| reset | 23 | 32 | 768 | 768 |
| reset | 47 | 32 | 768 | 768 |

| Depth | Persistent strict /768 | Persistent final /768 | Reset strict /768 |
|---|---:|---:|---:|
| 8 | 271 | 459 | 768 |
| 16 | 187 | 451 | 768 |
| 32 | 93 | 460 | 768 |

Persistent: 551/2304 strict, 1370/2304 final, 28999/43008 exact intermediate states and 151448 individual bit errors. Reset: 2304/2304 strict and final, 43008/43008 exact intermediate states and zero bit errors.

By universe size (576 root-fit outcomes per architecture each), persistent strict counts: n4 151; n8 150; n16 122; n32 128. Reset 576 in every cell. By motif condition (1152 outcomes each): persistent 338 ordinary, 213 forced; reset 1152 each. Motif conditions differ by construction and are not paired causal effects. The local transition table is an explicit structural ceiling, and the architecture applies shared, independent per-element rules. Larger universes are supported structurally; success does not establish general set reasoning, quantification or cross-element computation.

## Verification

Local CPython 3.13.5, PyTorch 2.10.0+cpu, one CPU thread, deterministic algorithms. Six fits completed twice. The full 1,027,986-byte JSON prediction receipt was byte-identical across the two runs. The verifier independently regenerated the task roots, recalculated scores from all predicted register pairs, and verified every one of 4,608 root-fit records and 86,016 intermediate predictions. Source compile passed. No hosted CI or cross-host repeatability claimed.

From this directory:

    python -m py_compile experiment.py verify.py
    python verify.py
    python experiment.py
    python verify.py receipt.json

Archive format: base64(xz(binary)), seed 11/23/47, lexicographically sorted string cohort keys n/depth/motif, then generator root order. Persistent scores use little-endian <IH: uint32 mask with bit i denoting exact intermediate state after instruction i+1, uint16 total bit errors for the root. Reset records are reconstructed as all-valid masks with zero errors; verified against the original prediction receipt for all 2,304 reset outcomes. The archive captures every scored root outcome; full predicted registers and exact root lists are generated by the replay command and checked against the full receipt hash. Original full raw prediction JSON is retained in the local execution bundle, not as a separate remote blob.

SHA-256:
- experiment.py: ae0b4581c0cd8261a9b149c5c20f7b98026e88874cac78c9b50a4c6c9d0eead8
- verify.py: 4566e9433e8baf950aae11415ee1f1ac69b4b602d481d50eedbc69a50be97a9d
- persistent_scores.xz.b64: 96e276856e16d650267c2371f9aa29d49e4f6d4e885832dbd364cea843f73ef4
- decoded scores: 9494ff5f44045d891c315783f03d36cccf9040e1d4b915d117124de7baddbac0
- full receipt: db5e9ef9b99d3df806ae0c2f7c74385f3bc6006083ba59a91aee853ee00f190b

## Next action: REPAIR_LATENT_TRANSITION_CLOSURE

The persistent policy's strict-trace deficit is 76.085 percentage points in this descriptive pilot. Two persistent fits have perfect initial local primitive fidelity and still fail composition. First test whether hidden-state transitions close on a common representation of the four local membership states. Define e_s for s in {00,01,10,11}; compare a latent closure objective ||T_o(e_s)-e_{f_o(s)}||^2 and trajectory state-consistency regularization against an equally trained unregularized recurrent baseline and discrete reset. Oracle state labels can supervise training; inference must remain autonomous with continuous hidden state. Keep the exact local transition table as the structural control. Include same-width, equal-update and matched-cost controls, fresh root families, per-fit primitive fidelity and strict trace. For mechanism claims, register an independent-root intervention contrast, calibrated sham variation and preflight before proceeding. The current pilot does not identify why the persistent policy fails or establish that latent closure is sufficient for this learned architecture. Keep corruption recovery and cross-element set operations for subsequent stages after clean trace fidelity. No confirmation authorized.
