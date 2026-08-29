# INTELLECT-3 logic solver tranche v0.1

The frozen question-only policy achieved official-verifier reward **522/523 = 0.9980879541** across six held-out task families. The learned router selected the correct head for **523/523** questions, and every produced output was parseable and safe.

| Task | Correct / rows | Official reward | Status |
| --- | ---: | ---: | --- |
| boolean_expressions | 89 / 89 | 1.0 | mastered |
| dyck_language | 95 / 95 | 1.0 | mastered |
| dyck_language_errors | 74 / 75 | 0.9866666667 | blocked by one unscoreable row |
| mathador | 72 / 72 | 1.0 | mastered |
| object_counting | 97 / 97 | 1.0 | mastered |
| word_sorting | 95 / 95 | 1.0 | mastered |

Five official task families therefore satisfy the registered exact-mastery criterion. This is a 5-of-29 milestone, not full environment mastery.

## Single failure

Held-out source row 6403 asks about `(()())<><>`, which is a valid bracket sequence. The policy emits the logically required `-1`. The row instead stores `answer="None"`, `metadata.is_valid=false`, and `metadata.first_error_pos=null`.

The pinned verifier follows the invalid branch, constructs `correct_answer = str(None)`, then attempts `int(test_answer) == int(correct_answer)`. `int("None")` always raises and the verifier returns false. A non-string output fails earlier at `.strip()`. Consequently no possible policy response can receive reward 1.0 on this row under the exact pinned verifier.

The same generator defect affects training rows 6208 and 6480. Immutable identifiers and fields are recorded in `data/manifests/intellect3_logic_unscoreable_dyck_rows_v0_1.json`.

## Receipts

- Registration SHA-256: `85c77d44197d87f84496a79e23d6eb4ea6e5ab8639d58a249b5471188046559b`
- Frozen implementation SHA-256: `e3a5d06ab4c7f720e358a6ef3a9b520f7011d8d0a20e9525b991f59cb10ac705`
- Result SHA-256: `c171f03dccbc889d0e9fb02e67ca3858f0f996e54555e298cf6d67ba3c595e83`
- Official parquet SHA-256: `91be0da16cec15ef67c6ec7e4de1371811344507df15d8a412077ce95dc39f41`
- Recovered environment commit: `36de2d0f79baff7150a758e3a44efd542accd040`
- Evaluation split SHA-256: `844808e6a45c51485e719f03c69f7679b03d54b3b13122397e08687a4b37f98d`

The result preserves the official failure. No metadata normalization, verifier patch, or held-out target feedback was used for policy inference.
