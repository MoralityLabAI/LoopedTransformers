# TRM-LOGIC-02: CPU recurrent logic pilot

Evidence class: descriptive development behavior; no mechanistic confirmation, no protected data. Parent TRM-RESUME-01 commit 4133c29bab66765c883beb00f4b11f78b90cdaa6. New branch research/trm-logic-02-20261208.

## Design and scope

1024 unique four-instruction training roots (100000–101023); 64 unique roots per depth 4, 8 and 16 (240000–240063, 280000–280063, 360000–360063). Semantic instruction keys normalize unused NOT arguments and rotations modulo four. No duplicate canonical four-instruction prefix across the 1216 roots. Primitive rows intentionally overlap: 1219 of 1280 raw combinations occur in training. The exhaustive primitive readout measures fidelity, not held-out primitive generalization. Training uses 4096 teacher-forced transitions, AdamW lr 0.003, 300 updates of batch 128, seeds 11/23/47; all exits supervised. Both architectures have shared encoder and readout, reset hidden state at each instruction, and roll out their own predicted registers. Tied width 48 (3220 params), untied width 26 (3280 params). This is a local latent recurrent policy, not the full native TRM architecture. No sealed split, causal intervention, sham calibration or statistical confirmation. The physical dose and mechanistic variation floor are not applicable to the descriptive contrast; the earlier 5 pp proposed target remains unqualified. Independent units are task roots (192); 576 task-seed outcomes per architecture and 6912 arm-root-seed outcomes overall are correlated repeated measurements. All arms retained.

## Results (counts out of 192 per depth over three fit seeds)

| Depth | Tied final | Untied final | Tied strict trace | Untied strict trace |
|---|---:|---:|---:|---:|
| 4 | 132 | 101 | 106 | 55 |
| 8 | 125 | 112 | 49 | 20 |
| 16 | 105 | 88 | 12 | 1 |

Four-loop exhaustive primitive exact by seed: tied 855/1046/1082, untied 739/872/749 out of 1280. Structural exact solver 1280/1280. Tied final accuracy aggregate 362/576 vs 301/576. Strict trace 167/576 vs 76/576. Adaptive threshold 0.95 on minimum bit confidence yields identical trace masks to four-loop outputs on every observed root-seed, with logical loop count 19743 vs 21504 for tied (8.19% savings), and 20979 vs 21504 for untied (2.44%). Evaluator computes all exits in every case, so these are simulated logical loop savings, not observed latency or energy savings. Parameter matching does not match arithmetic: width-48 square cores have 3.41x the MACs of width-26 cores. At each depth, tied one-loop and two-loop arms are retained; no claim of compute-matched superiority.

Corruption injection forces the true midpoint register XOR 1, replacing any prior model error. Replay from the initial register restores the clean policy trajectory by construction, and costs an additional half program of internal loops. This is an externally triggered recovery baseline, not learned corruption detection or a proof that the recovered trace is correct. Ignore vs replay final counts, tied: depth 4 96→132, 8 113→125, 16 103→105. Untied: 89→101, 99→112, 89→88. All root-wise masks retained. Final-answer accuracy can hide intermediate failures due to noninvertible operations.

## Reproducibility

Local CPython 3.13.5, torch 2.10.0+cpu, one intra-op thread and deterministic algorithms; full run 4.821 s on this host (one measurement). Two full local runs produced byte-identical receipts. Source compile and archive audit passed; parent gym self-test replayed. No repository-wide or hosted CI result claimed.

    cd research_gym/benchmarks/trm_logic_02
    python -m py_compile experiment.py verify.py
    python experiment.py > /tmp/trm_logic_02_receipt.json
    python verify.py /tmp/trm_logic_02_receipt.json
    sha256sum /tmp/trm_logic_02_receipt.json

Source SHA-256: 4478d2c8744b4760decef6c5d7aca411b20ec9fdf068d2c5bb93f70dfbb4686c.
Parent gym SHA-256: 8a2024722715437ce2d88775d359f3dfed74241300891e8f1747e10c4cf105ac.
Full canonical replay receipt SHA-256: e8fb691dab023be2071fe11137c66f22b5d872e969ef89f7539fab7b0ae56f1d.
Archive file SHA-256: 840d438bae1827da6ab2d81eae3914551dc95e0fbc3fcdedb2cf2dfe881cd218.
Verifier SHA-256: 7f54397c3d79caf433388f8124a403ef34bbdbc1dc52e2f3c0029649d034ed83.
Decompressed archive SHA-256: 20de4291e216c336e0a0aa3f743149bd2badde99b5cebb1b463fcab789f61fcd.

Archive format: base64(zlib(binary)); order seed 11,23,47, tied then untied, depth 4,8,16. Each block has 64 little-endian correctness masks for each of four arms (one/two/four clean, four ignore); uint8 for depth <=8, uint16 otherwise. Bit i is exact correctness after instruction i. Then 64 uint8 adaptive logical loop counts. Repair and adaptive masks equal the four-loop clean masks exactly; fixed costs are mode times depth (repair adds half depth). Verifier checks all 108 arms and 6912 outcomes against regenerated receipt. The archive preserves scored correctness and counts, not logits, model weights, or actual raw nibble predictions. Cross-host numerical replay is unverified.

## Next decision

REPAIR_PRIMITIVE_FIDELITY (engineering next action, not an EvalMath statistical verdict). First train on the complete finite primitive table and balanced opcode sampling, record opcode-specific errors and compare tied/untied at matched parameter and matched arithmetic budgets. Use fresh program roots for subsequent development evaluation; add an actual active-set early-exit runner and same-width untied baseline. Gate subsequent persistent latent, learned repair and learned stop experiments on near-exact primitive fidelity (proposed >=99% on the exhaustive finite table for each seed), then register independent root effects and matched shams with EvalMath before making a causal mechanism claim. No confirmation authorized.
