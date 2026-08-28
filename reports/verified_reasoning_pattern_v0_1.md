# Candidate C v0.1 — Verified Reasoning Pattern mechanism

This is a synthetic mechanism result for exact typed gates plus a learned tied selector. It is not a Transformer or public-task result.

| Policy | Transition | Whole template | Intervention | Gate rejects | Unsafe execution | Parameters |
|---|---:|---:|---:|---:|---:|---:|
| `factorized_visible_keys` | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 4097 |
| `key_masked` | 0.688 | 0.188 | 0.400 | 0.062 | 0.000 | 4097 |
| `opaque_instruction` | 0.549 | 0.028 | 0.000 | 0.000 | 0.000 | 4097 |

Promotion gate passed: **TRUE**

The held-out unit is a complete four-phase schedule motif. All local phase/evidence primitives are deliberately observed in training; only their schedule and domain pairing are recombined.
