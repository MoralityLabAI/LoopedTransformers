# Specialist-value pilot: source-integrity checkpoint

Date: 2026-09-08
Status: source-byte integrity PASS; semantic audit and experiment registration INCOMPLETE.

The user requested execution. This checkpoint performs only the bounded, read-only provenance portion of preflight. No corpus generation, training, checkpoint scoring, paid API call, or held-out data inspection occurred.

## Verification

Computed SHA-256 with PowerShell Get-FileHash and compared with source_receipts in configs/intellect3_logic_solver_tranche_v0_1.json (Boolean expressions and Mathador) and configs/intellect3_logic_solver_tranche_v0_2.json (Web of Lies). All six comparisons passed.

Recovered source root: C:/projects/LoopedTransformers/.venv/intellect3-cache/logic-env-36de2d0/logic_env/games/tasks.

| Task | Source relative to root | SHA-256 |
| --- | --- | --- |
| Boolean expressions | boolean_expressions/scripts/boolean_expressions.py | 1138c33d0f5122480b00580b79e2e6d6bb5a16d11e860fd6e521ddf5ebe6b8e0 |
| Boolean expressions | boolean_expressions/scripts/boolean_expressions_verifier.py | bff3efab1554e26eeec5be44e8c3875209122a6fb5ccb3d1d676e333a2e1b282 |
| Web of Lies | web_of_lies/scripts/web_of_lies.py | b5fce1fbff1b0729ce12d0936428cc873e20b34f2504312d9a4f51bd8827b618 |
| Web of Lies | web_of_lies/scripts/web_of_lies_verifier.py | 69107d38282abb4756c22c6770120fbf4e327d5fa7001a6c99f08197820b00b2 |
| Mathador | game_of_24/scripts/game_of_24.py | 59f13f01092687532cdb2f636018bad479fbe4a298e73ae7ebbb0ad83ee156eb |
| Mathador | game_of_24/scripts/game_of_24_verifier.py | 5e5af5f9f641c92d76e72d0d1c2ee5c27b0dcc5673bb4751581225fdff0db8f9 |

An initial lookup assumed a _generator.py suffix; enumeration established the generator files use the task name alone. Missing-path output from that lookup is not an integrity failure. The final comparison used the resolved paths above and terminated on any mismatch.

This does not authenticate the entire environment tree, audit dependencies or prompt templates, establish semantic correctness, or certify any model result. No task is promoted from provisional status by a byte-integrity check alone.

## Remaining launch requirements

- Explicit LLM usage/spend and CPU/RAM resource allocation; model/provider selection.
- Source-level semantics, malformed/ambiguous/boundary-case audit and development-exposure accounting.
- Frozen architecture, structural splits, sample counts, seeds, prompts/tool contracts, cost meters and quantitative go/no-go thresholds.
- Completed preregistration before any new experiment generation, training or scoring.

The pilot draft remains unchanged. The unfinished untracked panel generator and all previous artifacts are preserved. The separate frozen queue was not inspected or modified by this checkpoint.
