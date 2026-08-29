# INTELLECT-3 Logic Question Router v0.1

This is Phase 1 routing infrastructure over the official 11,647-row, 29-task logic subset. It is not an environment-mastery result.

| Policy | Micro accuracy | Macro accuracy | Minimum task | Parameters |
|---|---:|---:|---:|---:|
| `hashed_word_char_router` | 1.0000 | 1.0000 | 1.0000 | 1900573 |
| `task_prior` | 0.0803 | 0.0345 | 0.0000 | 0 |
| `length_only_linear` | 0.7656 | 0.8358 | 0.0060 | 1900573 |
| `word_unigram_hashed_linear` | 0.9999 | 0.9999 | 0.9872 | 1900573 |

Router promotion gate passed: **FALSE**

Train/evaluation rows: `9318` / `2329`; question hashes disjoint: `True`.

Mastery remains open: the router selects a task family but does not yet produce answers. Official verifier-backed solvers are still required for all 29 tasks.
