# Candidate C v0.2 — Tied Verified Reasoning Transformer

This is a group-disjoint synthetic mechanism result. A causal Transformer selects register-threaded opcodes; native exact gates compile and verify their execution.

| Policy | Transition | Whole template | Intervention | Gate rejects | Unsafe | Parameters |
|---|---:|---:|---:|---:|---:|---:|
| `factorized_transformer` | 0.830 | 0.457 | 0.394 | 0.000 | 0.000 | 148802 |
| `factorized_no_attention` | 0.712 | 0.206 | 0.000 | 0.000 | 0.000 | 148802 |
| `key_masked_transformer` | 0.623 | 0.100 | 0.345 | 0.000 | 0.000 | 148802 |
| `opaque_instruction_transformer` | 0.532 | 0.072 | 0.131 | 0.040 | 0.000 | 148802 |

Promotion gate passed: **FALSE**

Train/eval source groups: `64` / `32` (disjoint: `True`).
Schedule motifs disjoint: `True`.

Claim boundary: all local primitives are observed during training. The held-out units are source identities, complete schedule motifs, and their register-threaded recombinations. This is not a language or public-benchmark result.
