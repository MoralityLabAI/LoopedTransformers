# CATLOOP-14: latent quotient supervision transfer

Frozen CATLOOP-13 terminal teachers and BPD direct-readout probes from pinned commits. A new 266-parameter operator-conditioned tanh recurrent student has one terminal and one auxiliary output head; no state representation is imposed. The primary diagnostic is long-word terminal accuracy at 192 updates, learned teacher-null bit vs teacher-visible prefix bit. Six paired teacher/student seeds; 2,304 unique words per arm. Each active auxiliary uses the same prefix index, number of binary targets and loss coefficient 0.5. Terminal-only has no auxiliary target. The random teacher direction is orthogonal to its current head; ranking and within-visible-stratum shuffling exactly match teacher latent target prevalence. Oracle hidden labels give a privileged supervision control. Each student seed uses new words, excluding full words of all upstream banks for its teacher. Prefixes may overlap, as intended. Readouts are longer than training (13–20 and 32–48 ops vs 6–12) and not used to select fits. Public grammar, no sealed confirmation or calibrated sham floor. No native checkpoints. All active arms perform the same number of updates; auxiliary arithmetic differs from terminal-only.

| Arm | Update | 13–20 visible | 32–48 visible | 32–48 semantic (head+swap) |
|---|---:|---:|---:|---:|
| terminal | 48 | 79.17% | 80.30% | 47.05% |
| terminal | 96 | 88.37% | 87.85% | 65.71% |
| terminal | 192 | 97.57% | 96.53% | 90.54% |
| visible_prefix | 48 | 79.25% | 79.25% | 44.79% |
| visible_prefix | 96 | 86.55% | 88.11% | 67.19% |
| visible_prefix | 192 | 98.44% | 98.26% | 95.23% |
| teacher_null | 48 | 85.24% | 87.50% | 65.45% |
| teacher_null | 96 | 99.57% | 98.96% | 98.44% |
| teacher_null | 192 | 100.00% | 100.00% | 100.00% |
| random_null | 48 | 84.29% | 84.64% | 60.24% |
| random_null | 96 | 94.27% | 95.05% | 87.85% |
| random_null | 192 | 99.91% | 99.91% | 99.39% |
| shuffled_null | 48 | 78.82% | 79.51% | 45.57% |
| shuffled_null | 96 | 86.37% | 88.63% | 63.45% |
| shuffled_null | 192 | 98.26% | 98.18% | 94.70% |
| oracle_hidden | 48 | 85.24% | 87.50% | 65.45% |
| oracle_hidden | 96 | 99.57% | 98.96% | 98.44% |
| oracle_hidden | 192 | 100.00% | 100.00% | 100.00% |

Primary paired deltas (teacher-null minus visible-prefix), percentage points: 0.00, 0.00, 0.00, 5.21, 4.17, 1.04. All arms and checkpoints retained. No selection based on the final readout.

Input pins: LoopedTransformers faeaec306c05a2fd5bd9cbb1abc5daab86c50bf4 (quotient_summary.json blob 3a9d9b118fd158ec8098cfe42f881db664833713); BPD 40ddac122c44e782351a624908219bce198d0f71 (direct_readout_summary.json blob 266cd1a69c4012af3d9e2cf9ebd86d1f3064d4f4). Reproduce with Node 22: `node research/catloop/transfer.mjs research/catloop/quotient_summary.json /path/to/BPD/mechinterp/bpd/experiments/catloop_invariant/direct_readout_summary.json > transfer.json`. Full CI output includes weights and per-root outcome bits; the committed receipt omits weights. No API calls. Actual target agreement, gradient finite-difference errors, all paired outcomes and training budgets are recorded.
