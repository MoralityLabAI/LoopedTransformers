# Intellect-3 reasoning shaper v0.3: Terra execution plan

## Decision inherited from v0.2

Do not promote v0.2 to exact-gate integration or the 313-row official training audit.
The canonical receipt is
`experiments/intellect3_reasoning_shaper_v0_2/phaseC_matched_result.json`
(SHA-256 `fa89fbb8af202bb843b71f2587e09536ad913919f14081d3d34675b6646310b7`).

All three v0.2 policies reached essentially perfect grouped-holdout top-5 family
recall, but the registered causal comparisons failed:

| policy | mean top-1 | mean top-5 | mean BCE | exact-gate evaluations |
|---|---:|---:|---:|---:|
| tied-looped | 0.8533 | 1.0000 | 0.1844 | 1.2800 |
| single-visit | 0.8800 | 0.9867 | 0.2472 | 1.2933 |
| demo-output ablated | 0.9600 | 1.0000 | 0.1646 | 1.0667 |

The output-ablated control is strongest on top-1 recall, BCE, and exact-gate
efficiency. The candidate pool is useful, but v0.2 does not prove that the neural
module reads demonstrated transformations. Its family ranking can be explained by
input geometry and candidate-family priors.

## v0.3 falsifiable claim

A candidate-conditioned tied-looped verifier can use demonstration outputs
causally: when the input grids and candidate pool stay fixed but visible outputs are
changed to a different valid transformation, its ranking should flip to the new
compatible family. An output-ablated verifier cannot solve both members of such a
pair above chance.

This remains an ARC-family experiment. Passing it would not prove mastery of all 29
Intellect-3 tasks or authorize evaluation access by itself.

## Non-negotiable constraints

- Work in `C:\projects\LoopedTransformers`.
- Commit every numbered phase atomically. Never combine phase commits.
- Treat the iteration-153 teacher, v0.23 symbolic catalog, source splits, and all
  existing receipts as immutable.
- Never read the protected evaluation split or use official held outputs.
- Derive every synthetic output by executing a frozen registered symbolic candidate
  on visible input grids.
- Keep both members of a counterfactual pair in the same split.
- Keep source groups, canonical demonstrations, task hashes, and candidate-pair IDs
  disjoint across fit, calibration, and grouped holdout.
- Select checkpoints on calibration paired exactness, then calibration BCE. Do not
  tune on grouped holdout.
- Use CPU, two threads, one physical reasoning block, six tied visits, and the same
  parameter/RSS caps as v0.2 unless the registration is explicitly frozen before
  any v0.3 result exists.
- If a gate fails, commit a reproducible failure receipt and stop. Do not integrate
  the checkpoint or run the official 313-row audit.

## Phase 0 — verify the inherited boundary

Verify a clean worktree and the following committed facts:

- v0.2 result status is `failed_registered_promotion_gate`;
- failed checks are exactly `demo_output_ablation_drop` and
  `tied_advantage_over_best_control`;
- all nine v0.2 runs have 2,320 optimizer steps, 298,706 parameters, zero unsafe
  executions, and peak RSS below 4 GiB;
- candidate dataset, manifest, source dataset, config, and result hashes match their
  receipts;
- evaluation and official held-output leakage flags are false.

Write `experiments/intellect3_reasoning_shaper_v0_3/phase0_lineage_receipt.json`.
Commit message: `Verify counterfactual shaper lineage`.

## Phase 1 — freeze v0.3 before building data

Create `configs/intellect3_reasoning_shaper_v0_3.json` with these fixed cells:

- policies: `tied_looped`, `single_visit`, `demo_output_ablated`;
- seeds: 251, 263, 277;
- smoke epochs: 5; matched epochs: 40;
- AdamW, learning rate 0.0003, weight decay 0.0001, gradient clip 1.0;
- task-pair batch size: 8;
- maximum parameters: 1,500,000; maximum peak RSS: 4 GiB;
- selection: calibration paired target-flip exactness, then calibration BCE;
- one spatial encoder, one candidate-token encoder, one physical reasoning block,
  and six tied visits.

Register the dataset construction and all promotion thresholds below. Record the
SHA-256 of the v0.2 result as lineage. Do not change the registration after Phase 2
reports data statistics.

Commit message: `Freeze counterfactual shaper experiment`.

## Phase 2 — build paired counterfactual demonstrations

For each source task, enumerate frozen catalog candidates using visible inputs only.
Construct a pair only when two distinct candidate families both execute safely on
every visible input and produce different demonstration outputs:

1. The factual member uses the original visible demonstrations and its exact-replay
   compatible family.
2. The counterfactual member keeps every input grid, candidate list, ordering key,
   and source identity fixed, but replaces all visible outputs with the second
   candidate's symbolic executions. Its compatible target family therefore flips.
3. Include the two target families plus the same registered hard/easy negatives in
   both members.
4. Give the pair a stable SHA-256 over source task, factual family, counterfactual
   family, and both output traces.

Prefer counterfactuals whose output dimensions match the factual dimensions. Report
both the full set and a dimension-matched subset; the latter is a required diagnostic
so output shape alone cannot explain the result.

Required dataset gates:

- at least 200 fit pairs, 15 calibration pairs, and 15 grouped-holdout pairs;
- at least 40 distinct factual/counterfactual family pairs in fit;
- every grouped-holdout target family is fit-supported;
- no pair, task, canonical demonstration, source index, or candidate-pair ID crosses
  splits;
- every generated output replays exactly under its registered symbolic candidate;
- zero evaluation rows and zero official held inputs or outputs.

If any data gate fails, commit an insufficiency receipt and stop without training.
Otherwise write a JSONL dataset, manifest, deterministic rebuild receipt, builder
tests, and a five-pair human-readable audit sample containing only visible/synthetic
data.

Commit builder/tests first: `Implement counterfactual demonstration dataset`.
Commit generated data second: `Build counterfactual demonstration dataset`.

## Phase 3 — train on paired ranking flips

Reuse the v0.2 encoder and candidate scorer initially. Add a pairwise objective for
the two target families:

- on the factual member, factual score must exceed counterfactual score by margin;
- on the counterfactual member, counterfactual score must exceed factual score by
  the same margin;
- retain candidate compatibility BCE as an auxiliary objective;
- batch both pair members together and encode shared inputs once where possible.

The `demo_output_ablated` control must receive identical tensors for both pair
members except bookkeeping labels. This makes its maximum expected flip exactness
approximately chance and turns the ablation into a structural causal check.

Add tests for output-only sensitivity, pair-order invariance, tied block reuse,
equal parameter counts, exact shared-input batching, padding invariance, finite
gradients, and zero execution authority in the neural path.

Commit message: `Implement counterfactual paired verifier training`.

## Phase 4 — deterministic smoke test

Run seed 251 `tied_looped` twice for five epochs on the full registered fit-pair set.
Require byte-identical deterministic metrics and bit-identical checkpoint tensors,
finite loss/gradients, equal task-pair counts, zero unsafe executions, parameters
below 1.5M, and RSS below 4 GiB.

Commit message: `Record counterfactual verifier smoke test`.

## Phase 5 — frozen 3 x 3 matched experiment

Run all three policies for seeds 251, 263, and 277. Use exactly 40 epochs and equal
optimizer-step counts. Validate and commit each run before starting the next seed
block. Never tune after seeing a result.

Primary metrics:

- paired target-flip exactness: both pair members rank their own target above the
  alternate target;
- dimension-matched paired target-flip exactness;
- counterfactual top-1 and top-5 family recall;
- original-demonstration top-5 family recall;
- compatibility AUC/BCE, REFUSE precision/recall, exact-gate evaluations, unsafe
  execution rate, parameters, steps, and peak RSS.

Registered promotion gates:

- tied mean paired target-flip exactness >= 0.80;
- every tied seed paired target-flip exactness >= 0.75;
- tied mean dimension-matched paired exactness >= 0.75;
- tied advantage over the best matched control >= 0.05 paired exactness;
- tied minus output-ablated paired exactness >= 0.25;
- output-ablated paired exactness <= 0.55;
- tied original-demonstration top-5 family recall >= 0.80;
- every run has zero unsafe executions, equal parameters, equal optimizer steps,
  supported holdout families, group-disjoint splits, no leakage, parameters below
  1.5M, and RSS below 4 GiB.

Aggregate with a deterministic tested script and commit the result receipt separately.

## Phase 6 — stop or promote

If any Phase 5 gate fails, publish the negative result and design the next instance;
do not integrate v0.3. If every gate passes, integration is authorized only into a
training-split exact-gate audit. The protected evaluation split remains sealed until
the broader all-29-task mastery and freeze rule is independently satisfied.

## Terra launch prompt

> Work in `C:\projects\LoopedTransformers`. Execute
> `docs/intellect3_reasoning_shaper_v0_3_counterfactual_terra_plan.md` phase by
> phase. Use Terra at high reasoning effort. Commit every numbered phase atomically.
> Treat all existing data, checkpoints, receipts, and source splits as immutable.
> Never access the protected evaluation split or official held outputs. Do not tune
> after a registered result. Stop and commit a reproducible receipt whenever a gate
> fails. Do not claim neural recovery or Intellect-3 mastery unless the separately
> sealed all-29-task audit proves it.
