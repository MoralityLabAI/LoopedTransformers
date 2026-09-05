# Candidate C v0.6: prediction-driven state feedback

Result: **passed the registered finite-state mechanism gates** on 2026-09-04.
Registration commit: 29542b5. Implementation/tests: 827c562.
Matched result: d3e0b84. Work is isolated on codex/candidate-c-v06-rollout;
the main worktree's Intellect-3 comparison continues independently.

## What changed

The shared Transformer predicts the semantic value to write into a typed register.
Its exact, legal prediction is executed literally. That resulting state is the
input to the next model invocation. The runtime performs addressing, type
constraints and scheduling; it never replaces a prediction with the teacher's
answer. The evaluator computes reference traces separately.

This closes the specific v0.5 gap: its model was evaluated on preconstructed
states and its exact gate could substitute the required opcode. v0.6 predicts
actual register values, including a trit or a pair of bits where appropriate,
rather than a binary accept/transform decision about supplied states.

## Registered results

Each row averages seeds 307, 331 and 353. Every run uses 9,796 parameters,
960 optimizer updates, 160 epochs and one CPU thread.

| Policy | Local transition accuracy | Whole state-trace accuracy |
|---|---:|---:|
| typed cell | 100.00% | 100.00% |
| state masked | 65.625% | 1.667% |
| instruction masked | 67.361% | 2.917% |

The typed cell scored 100% on all three seeds separately, including every initial-
state counterfactual. Each seed was evaluated on the same 320 synthetic programs:
64 each at lengths 6, 9, 13, 25 and 50. All three seeds also passed the forced-
first-symbol test: changing the applied symbol changed the next working state.
The exact oracle solved every program. No invalid model symbols were emitted;
legal alphabets are enforced by a structural output mask shared across policies.

Peak process RSS was 281,681,920 bytes (about 282 MB). The sum of measured
training-and-evaluation wall times across nine runs was 94.93 seconds, excluding
process startup, Git commits and later checkpoint verification. These timings
were collected while the separate Intellect-3 experiment was also running;
they are resource observations, not a hardware speed comparison.

## Verification and reproducibility

Nine tests passed. They cover all 576 local semantic cases against an independent
reference, every alternative legal symbol, invalid-symbol behavior, wrong-write
propagation, forced errors, final-state reconvergence hiding earlier errors,
deterministic program generation, control parameter equality, and incomplete
result-matrix rejection.

All nine saved checkpoints were reloaded with strict state-dictionary matching.
Local scores, complete rollout/intervention results (including recorded sample
traces), and the aggregate were reproduced. The replay receipt is
experiments/verified_reasoning_rollout_v0_6/checkpoint_replay_receipt.json.

From this worktree, using the parent project's virtual environment:

    C:/projects/LoopedTransformers/.venv/Scripts/python.exe -m unittest tests.test_verified_reasoning_rollout_v0_6 -v
    C:/projects/LoopedTransformers/.venv/Scripts/python.exe -m research_gym.scripts.verify_candidate_c_rollout_v0_6

The verifier is read-only unless --output is supplied, and refuses to overwrite
an existing receipt. Registration, implementation, each of the nine trained cells,
and the aggregate were committed as separate steps. Original results and the
registered Intellect-3 inputs were not modified.

## Interpretation and limits

This is positive evidence that a small shared Transformer can supply reliable
semantic outputs in a genuinely prediction-driven finite-state execution loop.
The controls show dependence on the state/instruction interface. The result
does not establish an advantage over ordinary symbolic execution, a lookup table,
an MLP, or another Transformer architecture.

All 576 local cases were supervised exhaustively. There are only 12 register
states. The program compositions are new, but their primitive transitions are
known. With deterministic exact local predictions and a correct executor, exact
composition is expected; perfect long traces do not establish discovery of new
reasoning algorithms. No natural-language tasks or official Intellect-3 data
were used, and this contributes no official benchmark score.

Instruction order and addressing remain supplied. This is a concrete component
toward the GCPT proposal, not its complete protocol compiler. The 256-bit codec's
encoding specification remains unavailable.

## Next research decision

The local-transition/feedback prerequisite is now demonstrated for this finite
domain. A new registered experiment should increase what the model must discover:
either choose the next instruction from a goal, or learn a structured transition
family beyond an exhaustively covered state table. Change one of those at a time.

For instruction choice, compare a neural controller with exact search under the
same program grammar, maximum depth and candidate budget. Hold out complete
solution motifs and problem groups, require execution from the model's own state,
and preserve raw failures. Include a small exact-solver baseline to expose how
much performance comes from the supplied language and runtime. For expanded
transition learning, include an equal-budget MLP or table baseline. Neither path
should be described as Intellect-3 transfer until tested on permitted task data.
