# Internal activation transfer in a frozen shared primitive cell

Date: 2026-09-12. **Completed bounded mechanism screen; not a circuit discovery or capability improvement.**

## Outcome

The prespecified post-attention left-slot transplant changed the first primitive and final answer to the counterfactual donor's answer in **16/48** directed case/checkpoint combinations, compared with **2/48** for norm-matched random perturbations. This is evidence that particular internal activation changes can control the cell's prediction and propagate through the supplied symbolic executor. It does not identify a uniquely necessary semantic feature, explain how attention computes the relation, or demonstrate native neural recurrence.

All 1,440 interventions completed. The worker took **15.69 seconds**; the parent recorded **16.89 seconds**, including startup/shutdown. One CPU thread, zero optimizer steps, zero cloud use and zero paid calls. Eight regression tests passed before freezing. The saved-data audit passed for every intervention without new transformer forward calls.

## Design and provenance

Borrowed the intervention/restoration discipline from [VPD v006, sections 5–7](C:/projects/VPD/output/paper_versions/v006_2026-09-12_experiment_closeout/PAPER.md): inspect actual changes, use restoration and controls, and distinguish an intervention's effect from a semantic explanation. No VPD weights, parameter components or sparse autoencoder were used.

Three existing 9,796-parameter typed Candidate C v0.6 checkpoints (307, 331, 353), hash-checked against the predecessor's frozen source and checkpoint receipts. Eight fixed program templates, two bit orientations, two sites and 15 conditions per site: 3 × 8 × 2 × 2 × 15 = 1,440 interventions. The public questions and all runner/auditor sources were frozen before execution.

The neural cell receives only six typed values. Supplied parsing/scheduling controls the repeated calls. Boolean templates use double/four NOT, AND-then-NOT, and OR-then-NOT. Parity templates use four fixed edge sequences. Donor and recipient differ only in the first Boolean literal or parity anchor, and have opposite valid answers. No evaluator answer is supplied to the cell, and no output symbol is overwritten by this experiment.

An intervention transplants a complete 32-dimensional slot or all six slots at invocation zero. Random controls add one deterministic Gaussian direction of equal norm within the same slot. Late full transplants target invocation one. Both transfer directions are present: a forward change and its reciprocal restoration are not independent observations. Neither question is a model error; “restoration” here is recovery of a selected original trajectory from a counterfactual input.

## Results

Each row below pools 16 directed questions × three checkpoints. First-primitive and final-answer transfer counts agree except for deliberately late patches.

| Condition | Post-attention final transfer | Encoder-output final transfer |
|---|---:|---:|
| Sham | 0/48 | 0/48 |
| All six slots | 48/48 | 48/48 |
| Slot 0: input left position | 16/48 | 16/48 |
| Slot 1: input right position | 6/48 | 6/48 |
| Slot 2: state-mode position | 0/48 | 0/48 |
| Slot 3: operation position | 16/48 | 16/48 |
| Slot 4: instruction-bit position | 0/48 | 0/48 |
| Slot 5: instruction-mode position | 0/48 | 0/48 |
| Norm-matched random at slot 0 | 2/48 | 0/48 |
| Norm-matched random at each other slot | 0/48 each | 0/48 each |
| Late all-slot transplant | 48/48 | 48/48 |

Every late transplant preserved the first invocation's logits and symbol. Every sham preserved the complete output trajectory. All 48 unpatched question/checkpoint cases had correct answers and exact primitive traces. Instrumented versus ordinary fast-path baseline logits differed by at most 0.000003815, below the frozen tolerance. Full transplants passed all positive-control checks.

The left-slot finding is heterogeneous:

| Checkpoint seed | Left-slot transfer | Random left-slot transfer | Operation-slot transfer |
|---|---:|---:|---:|
| 307 | 2/16 | 0/16 | 8/16 |
| 331 | 2/16 | 0/16 | 4/16 |
| 353 | 12/16 | 2/16 | 4/16 |

Thus the pooled effect is driven mainly by seed 353. The operation slot also carries intervention-sensitive information even though the public operation does not change between each pair. Attention has already mixed information across slots: the slot's input name is not a demonstrated semantic label for its hidden representation. Zero answer flips also do not imply zero logit effect or absence of encoded information.

## Interpretation and important limits

1. **We moved beyond output forcing.** Saved raw tensors show an internal intervention before the readout; saved logits and literal trace replay connect it to subsequent model inputs and the final answer.
2. **We did not discover a unique circuit.** Transplanting a whole slot can move multiple entangled properties. No within-slot feature, attention head or parameter component was identified or tested for necessity.
3. **The two sites are not independent confirmations.** This one-layer model has only a position-wise feed-forward/residual/normalization block between post-attention and encoder output. A complete donor-slot transplant therefore propagates locally to the corresponding donor encoder slot. Matching slot-transfer counts are structurally expected, not evidence of two separate mechanisms. Full encoder replacement before the linear head is especially a positive control rather than localization.
4. **The sample is tiny and deliberately repetitive.** Sixteen directed questions reuse ten distinct first-primitive inputs: NOT, AND with right=1, OR with right=0, and XOR with right=0/1, each with left=0/1. These were already exhaustively supervised in v0.6. Longer templates test propagation, not new primitive states. No significance test or generalization-to-populations claim is justified. One random direction per condition is not a robust null distribution.
5. **No capability gain is established.** Baselines were already perfect here. This does not improve the earlier specialist pilot, solve missing INTELLECT-3 families, train a reasoner compiler, or validate a 256-bit reasoning codec.

The evidence supports an invocation-specific causal sensitivity result with checkpoint-dependent allocation across slots. It does not yet establish a shared semantic mechanism across checkpoints. The next informative experiment would distinguish attention-based routing from the downstream linear readout, using a newly registered head/path intervention and controlled nuisance variation. No such follow-up was launched.

## Reproducibility and audit boundary

- [Registration](registration.json), [public questions](results/questions.json), [source/checkpoint freeze](results/source_freeze.json).
- [Aggregate receipt](results/summary.json) and [audit](results/audit.json).
- Per-seed baseline/trial JSON and raw `.pt` tensor banks preserve before/after patch states, encoder outputs and readout weights. The audit verifies patch location and magnitude, recomputes the linear readout, checks causal-order controls, and replays every saved primitive output through the existing executor. It does not independently reproduce transformer internals or the parser.
- Optional NumPy was absent; PyTorch emitted a warning, but the experiment uses no NumPy and all checks completed.

Commits: registration `7c0c783`; implementation/tests `427d850`; pre-run freeze `d3d77b1`; run receipts `da24afe`. Audit and this report are committed separately. Original sources/checkpoints and unrelated worktree changes were preserved.
