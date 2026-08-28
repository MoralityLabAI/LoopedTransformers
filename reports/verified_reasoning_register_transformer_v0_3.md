# Candidate C v0.3 — Compiled-Register Reasoning Transformer

This repair study supplies a typed one-step evidence register to a tied causal Transformer. Native exact gates verify execution.

| Policy | Transition | Whole template | Intervention | Gate rejects | Unsafe | Parameters |
|---|---:|---:|---:|---:|---:|---:|
| `compiled_register_transformer` | 0.935 | 0.756 | 0.751 | 0.000 | 0.000 | 148930 |
| `register_ablated_transformer` | 0.819 | 0.435 | 0.286 | 0.000 | 0.000 | 148930 |
| `key_masked_register_transformer` | 0.633 | 0.100 | 0.349 | 0.001 | 0.000 | 148930 |
| `opaque_instruction_transformer` | 0.529 | 0.068 | 0.137 | 0.050 | 0.000 | 148930 |

Promotion gate passed: **FALSE**

Register compilation verified: `True`.
Train/eval source groups: `96` / `64` (disjoint: `True`).
Schedule motifs disjoint: `True`.

Claim boundary: the runtime supplies the correctly addressed previous-evidence register. This validates use of typed working memory, not discovery of memory addressing, language competence, or public-task transfer.
