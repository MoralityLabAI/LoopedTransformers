# INTELLECT-3 logic solver tranche v0.2

The frozen question-only policy achieved official-verifier reward **172/175 = 0.9828571429**. The learned router selected the correct head for **175/175** questions, and all outputs were parseable.

| Task | Correct / rows | Official reward | Status |
| --- | ---: | ---: | --- |
| web_of_lies | 91 / 91 | 1.0 | mastered |
| word_sorting_mistake | 81 / 84 | 0.9642857143 | three unobservable phantom-thought labels |

Web of Lies adds one exact official task family, bringing the cumulative exact count to 6 of 29. The trace replayer also solves every held-out Word Sorting Mistake row whose stored label refers to a displayed reasoning error.

## Phantom-thought defect

Rows 8289, 8350, and 8379 contain correct visible traces ending at Thoughts 2, 4, and 6. Their stored answers are 3, 5, and 7 respectively—thoughts that do not exist in the question.

The pinned generator samples `mistake_step` before producing the trace. At termination it clears the planned mistake only when `step_counter < mistake_step`; equality is incorrectly retained. Thus a trace that ends immediately before the planned injection carries a latent error label even though no error was injected. The latent random plan is absent from the question, so a question-only policy cannot distinguish these examples from genuinely correct traces labeled `No`. Hardcoding post-evaluation question hashes would violate the registered leakage boundary.

The defect affects 15 training rows and 3 evaluation rows; all identifiers are recorded in `data/manifests/intellect3_logic_phantom_thought_rows_v0_1.json`.

## Receipts

- Registration SHA-256: `370217a38483df13cc9fb285db73081c398c2c0ad802e5ed89da886f033d2680`
- Frozen implementation SHA-256: `705de8c8dbd30b2f774a05c63ad39f4066a6918ac4bdd4e8c1309aeb26b4fe7b`
- Result SHA-256: `ed3dfb81b868d4626805c3f84ec11e115923e6fd7f3cbc20d5afa57ed51ab5c1`
- Official parquet SHA-256: `91be0da16cec15ef67c6ec7e4de1371811344507df15d8a412077ce95dc39f41`
- Evaluation split SHA-256: `844808e6a45c51485e719f03c69f7679b03d54b3b13122397e08687a4b37f98d`

The result preserves all three official failures and uses no held-out target feedback for inference.
