# Frozen-cell activation patching v0.1

Local follow-up to the evaluation-to-skill prototype, borrowing controlled restoration and intervention-accounting discipline from the VPD September 12 draft. Registration is committed before implementation and neural execution.

The shared cell is invoked by a supplied symbolic executor; this is not a native two-pass language model. We change internal activations on one invocation, not output symbols, and let subsequent predictions execute literally. Counterfactual questions remain valid: donor transfer measures causal sensitivity, not correction of a model error.

Eight fixed Boolean/parity templates, both bit orientations, all three existing typed checkpoints, two predefined sites. Slot zero versus its norm-matched random direction is the primary comparison. All-slot results are descriptive, not a site-selection procedure. No retraining, SAE, official benchmark data or cloud resources.

Full encoder-state replacement immediately before a linear head is an instrumentation positive control, not deep localization evidence. Post-attention slots have already mixed information, so other slots cannot simply be called semantically irrelevant. Successful transfer does not demonstrate a uniquely necessary or sufficient semantic circuit.

## Execution and receipts

Eight unit tests passed before freezing (0.253 seconds test time, plus interpreter startup). Tests use synthetic tensors and an untrained model fixture, not the pretrained experimental checkpoints. PyTorch warns that optional NumPy is absent; this experiment does not use NumPy.

Run from the repository root with the existing research Python environment:

```
python -B -m unittest discover -s research/cot_reasoning/mechanistic_interpretation/activation_patching_v0_1 -p test_experiment.py -v
python -B research/cot_reasoning/mechanistic_interpretation/activation_patching_v0_1/experiment.py freeze
python -B research/cot_reasoning/mechanistic_interpretation/activation_patching_v0_1/experiment.py run
python -B research/cot_reasoning/mechanistic_interpretation/activation_patching_v0_1/audit.py
```

Artifact creation is exclusive: these commands do not overwrite or retry completed runs. The parent kills its only worker at 120 seconds. All three seeds form one bounded run. The audit makes no transformer forward calls; it checks saved raw activation tensors, recomputes linear-head logits and replays literal primitive outputs through the existing executor. It is not an independent implementation of the transformer or parser.

For each seed the tensor bank contains baseline site activations for the first two invocations, actual before/after intervention tensors, post-intervention encoder output, and the frozen linear readout. Trials retain all primitive inputs, logits and outputs. No labels enter the neural cell; known template semantics are used only for validation and scoring. One random direction per condition is a small descriptive control, not a null distribution.
