# TRM-LOGIC-03: primitive fidelity and real early-exit execution

## Scope and protocol

Parent: 1e9cd7f7be52cca95f1bb777dae88236cf60f3ed (TRM-LOGIC-02). Branch: research/trm-logic-03-20261208. Evidence class: finite trained-policy fidelity, exact archive replay, descriptive development timing. No native TRM, causal intervention, sealed data or confirmation claim.

The complete raw table has 5 opcodes × 16 input values × 16 arguments = 1,280 rows. Redundant NOT arguments and equivalent rotations are retained. Every epoch trains on every row, with 64 rows per opcode in each batch of 320, four batches, 300 epochs and 1,200 AdamW updates (lr 0.003). Three seeds (11,23,47) each fit tied width 48 (3,220 parameters), untied width 48 (10,276), and untied width 26 (3,280). The equal-width control matches linear core dimensions and fixed-depth arithmetic; the narrow control approximately matches parameter count. Shared encoder and readout; hidden state resets per instruction. All four exits are supervised. Primitive readout covers training support, not novel primitive generalization.

Fresh development roots: 540000–540063 (depth 4), 580000–580063 (8), 660000–660063 (16), 820000–820063 (32). Generator rejects canonical four-instruction prefix overlap with all LOGIC-02 roots and RESUME-01 roots 0–63, normalizing irrelevant NOT arguments and rotation modulo four. Independent task unit: root, 256 total; repeated fit seeds, architectures and exits share roots. Model-fit unit: seed within architecture. Modes 1, 2, 4, confidence .95 and .99; 180 program arms × 64 roots = 11,520 correlated root-fit-mode outcomes. All arms and raw predictions retained. Primary engineering gate: >=99% exact primitive fidelity per fit at four loops; strict trace required on development rollouts. No inferential hypothesis or effect floor is asserted; sham calibration, power, matched intervention dose, preflight and confirmation are not applicable to this finite/descriptive engineering qualification. Do not use the saturated readout to claim a causal mechanism or equivalence in a target population.

## Results

Each architecture pools three seeds. At fixed four loops, all nine fits achieve 1,280/1,280 primitive fidelity and 256/256 strict program traces. Thus 11,520/11,520 primitive checks and 2,304/2,304 strict program traces at four loops. Both confidence thresholds retain that fidelity. The exact table is a structural ceiling.

| Architecture | Parameters | Primitive exact (1 loop / 3840) | Primitive exact (2 loops / 3840) | Primitive exact (4 loops / 3840) | 95% exit loops (programs) | 99% exit loops (programs) |
|---|---:|---:|---:|---:|---:|---:|
| tied48 | 3220 | 3594 | 3839 | 3840 | 20990 | 27185 |
| untied48 | 10276 | 3577 | 3839 | 3840 | 20479 | 27430 |
| untied26 | 3280 | 3290 | 3732 | 3840 | 27660 | 35102 |

Fixed four-loop budget per architecture: 46,080 (64 roots × 3 seeds × (4+8+16+32) × 4). At .95 the loop savings are 54.45%, 55.56%, 39.97% respectively, and all 768 strict traces per architecture are correct. At two fixed loops, tied48 and untied48 each reach 763/768 strict traces; untied26 reaches 555/768. Tied48 uses 68.67% fewer parameters than untied48. At equal width the untied control uses slightly fewer .95 active loops; the study does not show compute-matched tied superiority. All four-loop architectures reach ceiling after exhaustive supervision.

## CPU timing

Actual active-set execution drops resolved rows, while fixed mode executes exactly the requested loops and reads the head once. The active-set predictions and loop counts equal the dense reference across all 57,600 table-row/mode/fit comparisons. Timing: one CPU host, one intra-op thread, 5 warmups, 21 measured calls per arm, sequential arms. Below are medians of the three fit-specific medians (microseconds, rounded).

| Architecture | 64 fixed4 | 64 a95 | 1280 fixed4 | 1280 a95 |
|---|---:|---:|---:|---:|
| tied48 | 111.1 | 217.0 | 1084.9 | 1085.2 |
| untied48 | 111.0 | 218.8 | 1093.2 | 990.9 |
| untied26 | 87.9 | 208.6 | 645.5 | 984.5 |

Important limitation: batch64 is the first 64 table rows (AND-only), whereas batch1280 is the whole table. Timing is for primitive calls, not end-to-end program latency; no randomized scheduling, process isolation, throughput, or cross-host inference. No reliable tied-model wall-clock speedup despite reduced loop arithmetic. Adaptive inference requires a head per active iteration and gather/scatter overhead. The full timing sample archive preserves all 1,134 observations, including slower arms.

## Replay and provenance

CPython 3.13.5, torch 2.10.0+cpu, deterministic algorithms, one CPU thread, no GPU. Two complete training executions exited 0 and yielded byte-identical canonical correctness receipts. Python compilation passed. Standalone decoder recovered all 11,520 program outcomes, all table outputs and loop counts, and all 1,134 first-run timing samples; both reconstructed JSON files matched the original files byte-for-byte. Runtime samples are not expected to replay identically.

From this directory:

    python -m py_compile experiment.py verify.py
    python verify.py
    python experiment.py
    python verify.py receipt.json

The decoder needs only the Python standard library and the parent gym. Archive: table.xz.b64 is base64(xz(raw uint8 bytes)), ordered by seed, model as in ARMS, mode as in MODES. Each mode stores the XOR difference of the predicted nibble from the oracle nibble for the 1,280 table entries, then the 1,280 exit counts for adaptive modes only. Fixed exits use the mode's constant loop count. Since the policy resets hidden state at each instruction, deterministic table rollout reconstructs all original predicted nibbles and program loop costs (verified exactly against actual neural batch rollouts). timing.xz.b64 stores 1,134 little-endian uint32 nanosecond samples ordered by seed/model/batch/mode/repetition. No weights, logits or optimizer state stored; source and seeds permit same-host retraining.

SHA-256:
- experiment.py: 651e8f9acfa69a89e21f49f23f81297dc8038466f326d1d3464649c574e8db59
- parent gym.py: 8a2024722715437ce2d88775d359f3dfed74241300891e8f1747e10c4cf105ac
- verify.py: 59bebfeacfd9cb7618d87165505df9d1c61f0d4f4edf726c210164b2ecbcfd38
- table.xz.b64: 5e6252a0261ea918b1e2bf06ac2c08d83e63424b647935ab5e337712a849e278
- table decoded bytes: 78bd0b165a79ade9ef0eb7e1d7089fd5dfb1d30b6cced71bad83b67e2fe94865
- timing.xz.b64: be8a44ea13872d8512df28af8b8565d4d7358e6a3f92ad112f993fa4330bb8e9
- timing decoded bytes: cc60b4569b8506debaafc46599be509c5b2d3abe4f72c9fc6eae6ebcec0e41b9
- full first correctness receipt: 07db34b16ae26fad86d0ca038d028e8a752a2a41871cae143095419f01663a1e
- full first timing receipt: 2d24e1b33edada2e915a11d78da0f91dbe894f9885575dda6f9e1844a6c609c2

## Next decision

PRIMITIVE_FIDELITY_PASSED (engineering milestone). The four-bit table is fully saturated. Move to TRM-SET-01: two-register finite set programs over variable universes (4,8,16 elements), with union/intersection/difference/complement, copy and swap. Hold out larger universe sizes and program compositions, and retain a symbolic interpreter and width-shared per-element rule as structural controls. Compare continuous persistent latent state across instructions against decode/re-encode, at matched parameter and compute budgets. Include strict per-step state readout for scoring, but do not expose oracle intermediate states to rollout. Add corruption recovery only after clean trace fidelity. Use fresh development roots and an explicit registered causal contrast with matched shams and EvalMath preflight before mechanistic or confirmation work. Separately, CPU exit optimization can test bucketed execution or fixed two-loop plus selective refinement on balanced, interleaved workloads, at matched exact trace fidelity. No confirmation authorized.
