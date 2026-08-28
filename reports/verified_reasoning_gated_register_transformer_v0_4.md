# Candidate C v0.4 — Information-Gated Register Transformer

Each tied Transformer invocation sees one typed state. The compiled register is the sole cross-transition channel, and native exact gates verify execution.

| Policy | Transition | Whole template | Intervention | Gate rejects | Unsafe | Parameters |
|---|---:|---:|---:|---:|---:|---:|
| `compiled_register_transformer` | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 148930 |
| `register_ablated_transformer` | 0.752 | 0.260 | 0.000 | 0.000 | 0.000 | 148930 |
| `key_masked_register_transformer` | 0.666 | 0.180 | 0.102 | 0.018 | 0.000 | 148930 |
| `opaque_instruction_transformer` | 0.532 | 0.080 | 0.000 | 0.055 | 0.000 | 148930 |

Promotion gate passed: **TRUE**

Register compilation verified: `True`.
Cross-step isolation verified: `True`.
Train/eval source groups: `96` / `64` (disjoint: `True`).
Schedule motifs disjoint: `True`.

Claim boundary: state sequencing and register addressing are native protocol operations. The neural component learns a tied local opcode policy; this is not autonomous memory discovery, language competence, or public-task transfer.
