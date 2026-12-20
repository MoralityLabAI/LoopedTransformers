# Lean dispatch checkpoint

**Paused on the corrected development run.** A simple sequence of Aesop, the looped retrieval worker and constructor followed by simplification covered 37 of 192 Mathlib statements. That equals the union of all ten programs on these development records. It includes one goal solved by the common initial pass.

| Stop after first success | Solved | Raw Lean heartbeats |
|---|---:|---:|
| Loop only | 20 | 923,739,260 |
| Aesop only | 20 | 111,984,797 |
| Aesop then loop | 33 | 1,020,682,674 |
| Aesop then loop then split | 37 | 1,063,706,386 |

The last sequence gained 17 proofs over loop alone and used about 15% more raw Lean work. Aesop and loop solved different goals. No adaptive scheduler can add a further development proof by merely reordering these ten fixed programs. It could still reduce work. Reserve any transfer claim for the separate panel. Raw heartbeat sums omit retrieval, MCP, loading and training.

The Lean host checked successful declarations with the source module absent and a three-axiom allowlist. The corrected ledger has 103 successful paths. The generated independent replay file still needs compilation. Five logged elaboration errors were counted as failed attempts. The original 20-proof result has its own independently checked certificates in LeanReprove.zip.

An earlier run stopped at a name collision. Its custom replay also exposed invalid elimination-depth syntax. The corrected run uses depth four and retains all refusals. The 192 development records are complete. Corrected controller training and the 208-statement evaluation are unfinished. No new trained scheduler, reference TRM win, wall-time speedup or novel mathematical result is claimed.
