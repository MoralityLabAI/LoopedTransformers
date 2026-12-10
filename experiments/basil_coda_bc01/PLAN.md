# BC01: Basil coda development pilot

## Question and scope

Study the seven-block coda in `y = D(C^r(P(x)))` using the released Basil-1B
checkpoint. The bounded CPU run measures when the existing output head can
read an answer and how answer-position interventions change that output. A
later study can train the recurrent core to support a smaller coda.

Every scored BC01 root belongs to development. Instrumentation, prompt
format, rollout schedule, and intervention choices may change after viewing
these results. Preserve each attempted configuration and its raw outcomes.
This run has no sealed confirmation set and makes no population significance
claim. Existing ARG-03 held-out data remain outside this experiment.

The local repository instructions, EvalMath mechanistic-power skill, and
`EvalMath/paper/finite_sample_inference.md` were read before designing this
pilot. The receipts should pin the versions of those sources used by the run.

## Procedural fixtures

`fixtures.make_fixtures(n=32, seed=20261210)` constructs 32 paired source
tasks: 12 addition, 12 subtraction, and eight direct-copy controls. Every
answer is one decimal digit. One operand or copied digit changes between
the clean and counterfactual prompts. The two prompts have equal character
length and differ at one character. The runner must verify their token
length using the pinned tokenizer and record the result.

The function supports 1 through 40 roots and returns stable prefixes for a
fixed seed. Copy source digits are unique within a run. This finite generator
uses a shared template and samples arithmetic sources without replacement;
its root IDs provide accounting for interventions and do not certify broad
statistical independence. The default creates 64 prompts. Report arithmetic
and copy separately, with addition and subtraction available as subgroups.

`make_smoke_fixtures()` supplies separate interface checks. Exclude them from
the pilot rates. Record fixture JSON and its hash before scoring. Oracle
answers are metadata that only the scorer reads.

## Inputs and randomness

Use the official no-think conversation format and keep the answer position
fixed across each pair. Construct all 32 positions of the initial answer
block from random vocabulary IDs that are independent of the oracle answer.
Do not force the true digit to be present or absent: accidental equality is
part of the noise distribution. The entire block must be gold-free in this
sense, because the denoiser attends within its block.

Match initial token noise, diffusion time, recurrent count, and any random
core initialization across the clean and counterfactual prompts. Reset the
core RNG for each paired arm. Save the random seed and actual noisy IDs so
the pairing can be audited. Additional seeds remain repeated measurements
of the same root.

If the first-noise call provides weak answers, retain that result and run a
fixed four-step model-generated rollout as an additional exploratory arm.
Each later input must come from the model's own preceding prediction and
the recorded scheduler. Gold answer tokens and worked solutions must never
be used to construct a later diffusion state. For patches on divergent
rollouts, record whether the two arms share the current noisy block or only
the original seed. Prefer a shared saved block when isolating prompt effects.

## Measurements

Trace the residual stream at the core exit and after each coda block. Apply
the model's final normalization and vocabulary head to the answer position
at every boundary. These are coda-prefix readouts. Record full-vocabulary
top-one correctness, restricted-digit correctness, the correct digit log
probability, and the margin against the pair's counterfactual digit.

Check unmodified traced-forward parity against the reference implementation
on the smoke inputs. Log the precision, tolerance, and measured maximum logit
difference. Scientific interpretation waits until this check passes.

The existing head was trained on final coda states. A weak core-exit readout
can arise from a different representation basis. A rise in answer accuracy
through the coda establishes easier recovery through this particular head.
It leaves the amount of new arithmetic computation unresolved.

For every shorter-prefix readout, preserve paired wins, losses, and ties
against the full coda at the same noisy input. Readout depth and repeated
noise samples remain observations of their source root. A prefix that wins
on selected examples supplies a development result; further intervention
selection must be exposed in the report.

## Causal interventions and controls

At the same coda boundary, replace only the recipient answer-position
residual vector with its matched counterfactual donor's vector. Keep the
other recipient positions and downstream computation fixed. Reuse the
recipient's matched random state. The physical dose is replacement of one
whole residual vector at a specified position and boundary.

Run an identity patch to check delivery. For the sham, compute the
donor-minus-recipient vector at the answer position in float32, permute its
coordinates with a recorded seed, and add it to the recipient. The sham
has the same L2 perturbation norm before conversion to bfloat16. Record
the realized norm of both interventions after that conversion, because
rounding can change their doses. Keep the permutation fixed across paired
arms at a given boundary and retain all control outcomes.

Score movement toward the donor digit and away from the recipient digit.
Also retain recipient task correctness. A donor patch deliberately changes
the requested answer, so recipient accuracy loss alone does not measure
harmful coda behavior. An answer-site donor effect that grows through the
coda supports increased causal localization at that site. A patch after
the last coda block provides a readout delivery ceiling.

Whole-sequence patches, if used for debugging, have a separate engineering
label. They supply the downstream network with the donor's full state and
cannot establish answer localization. Optional single-block skips measure
the effect of that omission through the remaining coda; their inputs to
later blocks can depart from the training distribution.

## Evidence and compute planning

The endpoint for a future coda-shortening comparison is root-mean paired
change in single-digit task correctness. A development planning target is
an absolute 0.10 gain or a separately registered retention margin for a
compression study. This number states a useful target; it does not replace
measured sham variation or instrument resolution. Margin changes remain
descriptive until an appropriate continuous endpoint is registered.

Report actual root counts, prompt counts, evaluated boundaries, stochastic
replicates, and every attempted intervention. The matched-sham floor is
uncalibrated before this run. Thirty-two roots cannot support the skill's
59-independent-world requirement for a distribution-free 95/95 sham-tail
bound. Use the EvalMath preflight report on collected development summaries
to identify the next missing condition, while retaining all blockers and
the separate statistical gate. A planning verdict never changes these
development examples into sealed evidence.

Possible outcomes include an engineering replay, descriptive layerwise
readability, directional causal patch effects on these fixtures, and useful
negative results. Compression feasibility and transferred reasoning require
new training and fresh evaluation roots. Store code, raw outcomes, source
pins, environment details, and hashes in the research branch; the root
agent handles the commit, push, and remote verification.

## Follow-up: train for a smaller coda

Keep final normalization and the vocabulary head explicit in the decoder
budget. Compare a shortened coda with the existing core frozen to the same
decoder after training an update of the recurrent core. Teacher outputs
must be collected at matched, gold-free diffusion states. Include the
adapter's parameters and execution cost in any decoder-size claim.

Evaluate ordinary generation as well as single-call answer scores. Freeze
the selected architecture and comparison family before collecting new
confirmation roots. Measure latency and memory alongside distinct parameter
count, because reusing the core can move computation into extra loops.
