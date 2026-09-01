# Intellect-3 reasoning shaper v0.2 — candidate-conditioned verifier

## Decision

Do not refit or officially audit v0.1. Its registered Phase 5 gate failed.

The nine matched runs produced grouped-holdout top-5 means of `0.3467` for
the tied-looped model, `0.4667` for the single-visit control, and `0.4800`
for the output-ablated control. All six non-`REFUSE` holdout rows have exact
parameterized program IDs absent from fit, while every corresponding
`base_program_id` is fit-supported. The output ablation winning also shows
that v0.1 did not learn demonstrated transformations reliably.

v0.2 replaces flat program-ID classification with candidate-conditioned
compatibility scoring and restores spatial interactions in the grid encoder.

## Protected boundary

- Read only the committed training-demonstration dataset from v0.1.
- Preserve its fit, calibration, and grouped-holdout source assignments.
- Never load protected evaluation rows.
- Never place official held inputs or outputs in neural tensors.
- Derive color maps and other parameters only from visible demonstrations.
- Permit held-input execution only after exact replay of every visible pair.

## Phase A — reasoning-distillation candidate dataset

For each committed demonstration task:

1. Reconstruct its visible `(input, output)` pairs.
2. Enumerate the frozen v0.23 candidate catalog from the first pair.
3. Execute each candidate on every visible input.
4. If direct outputs match, label the candidate compatible.
5. Otherwise derive a color map from candidate outputs to visible targets;
   label compatible only if the mapped candidate replays every pair exactly.
6. When no family is compatible, add a positive `REFUSE` candidate.
7. Retain all compatible families, up to 15 deterministic hard negatives
   that nearly match shape/palette behavior, and up to four easy negatives.
8. Encode the candidate by stable source-function tokens and catalog flags,
   not by a source-specific parameter hash or an opaque class index.

The expected upper bound is 20,000 candidate-task examples. Deduplicate by a
canonical hash over demonstrations, candidate descriptor, and binary target.
No candidate may cross the source split of its parent task.

Dataset gates:

- every non-`REFUSE` grouped-holdout family occurs in fit;
- source groups and canonical demonstrations remain split-disjoint;
- every positive candidate independently replays all visible demonstrations;
- every negative candidate fails at least one visible demonstration;
- generation is byte-deterministic;
- evaluation rows and official held outputs are absent.

Commit: `Build candidate-conditioned reasoning dataset`

## Phase B — spatial candidate-conditioned model

Use the same `d_model=96`, four heads, feed-forward width 192, six tied visits,
and 1.5M-parameter cap.

Task encoder:

- embed ARC colors and input/output role;
- add normalized row and column coordinate channels;
- apply three shared masked 3×3 convolution layers before pooling;
- pool masked mean and masked maximum per grid;
- project each input/output pair to one task token.

Candidate encoder:

- tokenize the stable source-function name on `_`, `.`, and digit boundaries;
- embed catalog flags such as color preservation and learned parameters;
- encode candidate tokens with one shared Transformer layer;
- prepend the candidate embedding beside the persistent task-state token.

Reasoning core:

- one physical Transformer block reused for six visits;
- auxiliary binary compatibility logits after visits two and four;
- final compatibility and calibrated confidence logits;
- exact equal-parameter single-visit and demo-output-ablated controls.

Tests must prove spatial sensitivity, padding invariance, candidate-token
sensitivity, tied parameter reuse, equal control counts, auxiliary gradients,
and that rejected candidates cannot reach held-input execution.

Commit: `Implement candidate-conditioned looped verifier`

## Phase C — smoke and matched experiment

Smoke run: seed 211, CPU, two threads, batch 16, five epochs, AdamW `3e-4`,
weight decay `1e-4`, gradient clip 1.0. It must remain below 4 GiB, reduce
loss, keep finite gradients, achieve grouped-holdout top-5 family recall at
least 0.60, and record zero unsafe executions. Repeat once for deterministic
metrics.

Matched run: all three policies, seeds 211/223/239, 40 epochs, equal candidate
examples and optimizer steps. Checkpoint selection uses calibration only.
Report family recall at top 1/3/5/10/20, binary compatibility precision/recall,
candidate evaluations, exact-gate coverage/exactness, `REFUSE` diagnostics,
spatial buckets, parameters, RSS, and wall time.

Promotion requires the frozen gates in
`configs/intellect3_reasoning_shaper_v0_2.json`. A failed gate must be
published without threshold changes.

Commit: `Record candidate-conditioned matched experiment`

## Phase D — only after promotion

Freeze the winning checkpoint and candidate protocol, refit on all visible
training demonstrations, then run the existing 313-row official training audit.
Require at least 173 of the 182 teacher-correct rows, reward at least 0.55,
zero wrong non-refusals, and zero evaluation leakage before considering any
protected evaluation access.

