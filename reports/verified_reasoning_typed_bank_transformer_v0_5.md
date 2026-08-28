# Candidate C v0.5 — Variable-Length Typed Register Bank

A tied state-isolated Transformer selects opcodes over two Boolean registers and one three-valued mode register. Native code addresses, updates, and verifies the machine state.

| Policy | Transition | Whole program | Intervention | Gate rejects | Unsafe | Parameters |
|---|---:|---:|---:|---:|---:|---:|
| `typed_bank_transformer` | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 434114 |
| `bank_ablated_transformer` | 0.628 | 0.001 | 0.000 | 0.372 | 0.000 | 434114 |
| `instruction_masked_bank_transformer` | 0.813 | 0.108 | 0.554 | 0.187 | 0.000 | 434114 |
| `opaque_state_transformer` | 0.497 | 0.002 | 0.000 | 0.503 | 0.000 | 434114 |

Promotion gate passed: **TRUE**

Train/evaluation lengths: `[6, 7, 8, 9]` / `[10, 11, 12, 13]` (disjoint: `True`).
Train/eval groups: `128` / `96` (disjoint: `True`).
Native state compilation: `True`; cross-step isolation: `True`.

Claim boundary: native code performs register addressing and state updates. The neural component learns a tied local opcode policy and is evaluated on unseen program lengths; this is not learned memory addressing or language reasoning.
