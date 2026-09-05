# Candidate C v0.6: literal prediction-driven register execution

This experiment repairs a specific evaluation limitation in v0.5. Its teacher
could correct proposals and its model was scored on preconstructed traces.
Here the predicted symbol is written literally into state, which supplies the
next invocation's input. The teacher is available only for supervised training
and separate scoring. The runtime enforces types, destinations and instruction
order, without selecting the correct value.

The frozen JSON registration is configs/verified_reasoning_rollout_v0_6.json.
No protected or official data is used. The main worktree's frozen v0.3.1
comparison continues independently; these changes must remain on this isolated
branch until it finishes.

The finite task has two bits and a three-valued mode register. An instruction
asks a shared Transformer for a bit, trit or pair of bits. A wrong legal answer
changes the actual state and can affect downstream predictions. Supervision
covers all 576 primitive cases. This intentionally tests the prerequisite of
reliable local execution; it does not test learning unknown primitives.

All instruction sequences are new compositions of known local cases. Evaluation
includes lengths 6, 9, 13, 25 and 50, full state traces, separate final-state
accuracy, and initial-state counterfactuals. A forced wrong first symbol must
appear in the next state. A trace may later reconverge naturally (e.g. an
independent overwrite); reconvergence must not hide the earlier error.

The exact oracle establishes solvability. State-masked and instruction-masked
neural controls test dependence on the declared interface at equal parameters
and optimizer updates. No advantage over classical execution or over other
Transformer architectures is claimed by this experiment.

Acceptance: the frozen per-seed and comparison gates all pass. Failure remains
a valid result and is recorded without changing this instance. On success, the
next question is learning/composing a larger semantic space or choosing program
instructions, with new registration and controls. The original 256-bit codec
still needs its actual encoding specification before integration.
