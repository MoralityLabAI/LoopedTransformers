# LCD native qualification and exact-completion follow-up

## Lean receipt
Run 46331169130 failed on unknown identifier abs_add. The branch was corrected between sessions using abs_add_le; run 46341432914 completed successfully at head 2631ad021a1081d4c064f76e1f90c08e762c47b0. All five theorem axiom audits passed; allowed axioms propext, Classical.choice, Quot.sound. Lean 4.34.1, Mathlib d13f23b723b8a846827a245b89c10fc7d3f11612. Verified source SHA-256 acb02b2726bbc0c7010a3c11d32490b5631907bc2be3632e2fc67ca70fcde41a.
https://github.com/MoralityLabAI/LoopedTransformers/actions/runs/46341432914/artifacts/15341833278

## Exact-completion stopping
Run OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiments/lcd_campaign/exact_halt.py --out /tmp/lcd_exact.
Fit seeds 88–95, calibration 104–111, test 112–131; 4 families x 20 seed blocks x 64 test cases = 5120. Choose penalty from eight candidates on calibration exact accuracy subject to mean <=4.5 passes. Selected .075. Freeze before generating test. All fixed depths use signed readout. Matched-budget permutation is label-blind and preserves the exact total calls; one frozen shuffle seed. Oracle is retrospective.
| Arm | Exact | Bit accuracy | Mean passes |
|---|---:|---:|---:|
| Fixed 3 | .354492 | .866284 | 3 |
| Fixed 4 | .449414 | .879924 | 4 |
| Fixed 5 | .544727 | .886971 | 5 |
| Fixed 6 | .606055 | .889022 | 6 |
| Bit policy | .547266 | .893140 | 4.132813 |
| Exact policy | .587695 | .894881 | 4.475 |
| Shuffled budget | .481836 | .878613 | 4.475 |
| Oracle | .609180 | .887386 | 3.473633 |

586 wins, 44 losses versus shuffle, +.105859 exact; descriptive seed-block bootstrap interval [.096875,.114648]. This is synthetic offline policy replay. No latency or real-weight claim, no prospective FSI-01 mechanistic confirmation, no inference about independent native roots. Generator, penalty grid and budget selected by experiment author. Raw records retained locally; reproduce with command above.
Source Git blob 99eab0ea99103da11c232138d7c5da004675db9b. Summary SHA256 656c79aba83c2b15c49bdadfdbdc307f82e161430e03b6cc292a45505a33d85a. Gzip receipts SHA256 a53408c1269893b762415bfe0dd7075d3ea8bcaa8102f9da372a7dbfb2b22753 (gzip timestamps may differ on replay).

## Native source audit
Pinned upstream Transformers e3a65e2c21abb9c25a03704f2f25852f9ad03a18, modeling_inkling2_loop.py Git blob 78498834e2806e83a1bb96eea5cf5447d9b1531f.
https://github.com/huggingface/transformers/blob/e3a65e2c21abb9c25a03704f2f25852f9ad03a18/src/transformers/models/inkling2_loop/modeling_inkling2_loop.py#L1381-L1447
First pass runs core; subsequent passes restart from pre-loop hidden/block states and use prior-pass message banks. State is augmented, not just last layer vector. On final exit, layer 18 receives hidden states, then outer forward appends the input hidden state at its boundary. A suffix pre-hook alone would modify the consumer while leaving the appended bank inconsistent. A final-visit layer-17 output replacement with a clone ensures both paths see the same edit. No recurrence after visit 3. Existing bank remains untouched; appended suffix bank intentionally contains corrected vector.
terminal_hook.py implements clean/zero/fixed/signed/RMS/matched-norm random/shuffled (external frozen coefficient). Rejects cached forward; batch one, three visits; checks suffix delivery and records realized dtype dose. Mock tests passed for all seven arms, original bank and raw writer parity, prefix preservation, hook cleanup and cache rejection. Native_trace.py mock also replayed successfully. In production, verify upstream source identity, native clean/zero logit parity, earlier states, original bank and realized sham doses; match sham within dtype tolerance. The script does not itself authenticate upstream installation or implement the paired native runner, and mock is not native parity. RMS and sham differ in realized dose after casting; log it. No checkpoint or Transformers installation here; no native inference, FP-Solve weights, actual Baby Goblin or variable depth run performed. Never activate in deployed runtime. Keep PR draft.
