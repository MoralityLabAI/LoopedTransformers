# BC01 independent receipt audit

The elementary suite reaches 64/64 first-position answers with six or seven
coda blocks. A harder development supplement reaches 21/64 with six blocks
and 28/64 with all seven. Its last block repairs eleven answers and changes
four correct digits into incorrect digits. These saved examples establish
local output damage alongside an aggregate benefit from the full coda.
The amount of computational information retained in the residual stream
remains unmeasured.

This audit reads the saved receipts and archived sources. It runs the evidence
helper on the elementary suite and adds overlap records. It performs no model
training, generation, or checkpoint mutation.

## Scope and input integrity

Both suites use one frozen `Rhine-AI/basil-1b` checkpoint at Hugging Face
revision `4a6f256d268118832c62fa6e27aa2df9c3d3bd75`, with weights SHA-256
`6de4d8a5f77c4c9dcd3ea210d21dc51c39626ec64b863f559763ff7ec31f0b92`.
The upstream implementation is pinned to
`e3a743a21e294576e3daacb8799cbf51a4f2185c`. Each forward uses BF16 weights
on CPU, four recurrent passes, a random 32-token answer block, and initial
diffusion alpha 0.001. The fixed assistant prefix `The answer is ` anchors
the first generated position. That formatting choice followed development
calibration, whose receipts remain under `results/calibration/` and
`results/calibration_prefix/`.

Those two calibration runs reuse the same eight prompt strings. Four also
occur in the elementary pilot: copy six, copy nine, `2 + 4`, and `8 - 1`.
The split is exposed development, including this prompt reuse. The harder
supplement has no exact prompt overlap with the elementary suite.

The endpoint is one full-vocabulary argmax at the first answer position.
Full-answer generation, multi-step denoising performance, and trainable coda
compression are separate endpoints. Gold answers enter the scorer. The
fixed prefix contains no task answer.

Each suite has 1,536 unique `(case_id, arm, stage)` records: 512 prefix
readouts, 576 patch/control outcomes, and 448 single-block omissions.
All six archived source hashes in the elementary manifest match the
files under `results/pilot32/sources/`; all eight archived source hashes
match for the stress supplement. The elementary fixtures hash also matches
its manifest. Across its 32 prompt pairs, saved token noise, recurrent seed,
and prefill seed match within each pair. Every pair has equal tokenizer
length and exactly one changed prompt token.

The elementary run takes 67.451 seconds and records peak RSS 3,413,044 KiB;
the supplement takes 77.257 seconds and records peak RSS 4,494,980 KiB.
These times cover the recorded probe workload. They do not measure ordinary
text-generation throughput.

Sources: [elementary manifest](results/pilot32/manifest.json),
[elementary inputs](results/pilot32/inputs.json),
[elementary runtime](results/pilot32/runtime.json),
[stress manifest](results/stress32/manifest.json),
[stress runtime](results/stress32/runtime.json).

## Elementary prefix results

| Retained coda blocks | All 64 cases | Arithmetic, 48 cases | Copy, 16 cases | Digit-restricted correct, all cases |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0 | 0 | 11 |
| 1 | 0 | 0 | 0 | 13 |
| 2 | 4 | 4 | 0 | 13 |
| 3 | 10 | 8 | 2 | 14 |
| 4 | 20 | 11 | 9 | 29 |
| 5 | 46 | 30 | 16 | 52 |
| 6 | 64 | 48 | 16 | 64 |
| 7 | 64 | 48 | 16 | 64 |

The primary three-block versus seven-block contrast has zero candidate-only
wins, 54 baseline-only wins, and ten ties. Equal procedural-pair weighting
gives the same effect as case weighting: `-27/32`, or -84.375 percentage
points. The readout head was trained on final coda states; early scores
therefore combine state content with compatibility with that head.

Six cases lose first-token correctness at an intermediate boundary.
The two losses from block two to block three change `0` into the token
` zero` for `7 - 7` and `9 - 9`. Their numerical meaning survives that
token-format change. Four subtraction problems with answer one lose
correctness from block three to block four; two read the left operand
and two produce ` the`. Every case has recovered by block six.

The final block raises mean correct-token probability from 0.859321 to
0.907167. Probability rises on 43 cases and falls on 21 while every
argmax remains correct. Confidence degradation on those 21 cases supplies
a different descriptive endpoint from a wrong answer.

Sources: [raw elementary outcomes](results/pilot32/raw.jsonl),
[primary paired outcomes](results/pilot32/evidence/primary_pairs.jsonl).

## What the donor patches establish

Only the first answer-position vector is replaced. The remaining recipient
answer vectors and recipient prompt KV entries stay available to the suffix.
The donor is the counterfactual member of the same procedural pair.

| Patch boundary | Donor-answer hits, donor patch | Donor-answer hits, shuffled delta | Recipient correctness after donor patch | Median donor displacement L2 |
| ---: | ---: | ---: | ---: | ---: |
| Core exit, 0 coda blocks | 0/64 | 0/64 | 64/64 | 7.271 |
| After 3 coda blocks | 22/64 | 0/64 | 42/64 | 38.205 |
| After 5 coda blocks | 64/64 | 0/64 | 0/64 | 115.957 |

All 22 donor-answer hits at boundary three occur on arithmetic cases;
copy transfers are 0/16 there. At boundary five, both arithmetic and copy
transfer the donor digit in every recorded case. The suffix can therefore
use donor-specific answer information at that position after five coda
blocks, even though direct prefix readout at that point solves 46/64.

Each coordinate-shuffled delta preserves the intended norm before BF16
rounding. The maximum delivered norm discrepancy across 192 elementary
shams is 0.232 percent. One boundary-five sham changes the recipient's
answer from five to seven; none produces the donor's digit. All 192 identity
patches exactly preserve the final hidden state. The two reference parity
cases also have bitwise-equal hidden states and logits.

Cross-boundary comparisons use different displacement sizes. The median
donor dose grows from 7.271 to 115.957, so a transition in donor influence
cannot by itself locate the instant when arithmetic is computed. At the
core exit, the suffix can recover the recipient answer using its remaining
states and prompt context. Distributed answer information at the core exit
therefore remains compatible with the observed zero donor transfer.

Sources: [raw elementary outcomes](results/pilot32/raw.jsonl),
[reference parity](results/pilot32/parity.json).

## Single-block omission

| Physical coda layer omitted | Elementary correct / 64 | Stress correct / 64 |
| ---: | ---: | ---: |
| 7 | 64 | 22 |
| 8 | 64 | 12 |
| 9 | 64 | 25 |
| 10 | 64 | 18 |
| 11 | 63 | 20 |
| 12 | 56 | 17 |
| 13 | 64 | 21 |
| Full coda | 64 | 28 |

The elementary ceiling makes several isolated omissions look harmless.
Every omitted-block arm scores below the full coda on the harder supplement.
Separate successful omissions provide no measurement of their combination;
later layers can compensate for an isolated missing block.

Sources: [elementary outcomes](results/pilot32/raw.jsonl),
[stress outcomes](results/stress32/raw.jsonl).

## Prompt overlap and the meaning of a root

The elementary fixtures contain 32 procedural pair IDs and 64 scored prompt
cases. Their text contains 50 unique prompts: 18 addition, 23 subtraction,
and nine copy prompts. Fourteen strings occur twice. The pair labeled
`r000` reappears reversed as `r008`, leaving 31 unique unordered pairs.

Connecting pair IDs that share an exact prompt produces 19 components.
All eight copy pairs belong to one connected component. The component
sizes are eight, six groups of two, and twelve singletons. This audit keeps
the original pair IDs and all raw outcomes. The overlap mapping supplies
the dependency evidence required for later grouping decisions.

Neither 32 IDs nor 19 components establishes an independent sample of
reasoning problems. These tasks come from small shared templates on one
checkpoint. The new stress supplement has 64 distinct prompt strings and
32 separate exact-prompt components, but its four templates and design
after the elementary run still limit generalization. All independence
flags remain false.

Sources: [elementary overlap audit](results/pilot32/evidence/prompt_overlap.json),
[stress overlap audit](results/stress32/evidence/prompt_overlap.json),
[archived elementary generator](results/pilot32/sources/fixtures.py),
[archived stress generator](results/stress32/sources/stress_fixtures.py).

## Harder development supplement

The exposed-data supplement adds eight pairs from each of four templates.
Its prefix counts for zero through seven coda blocks are
`[0, 0, 0, 0, 1, 4, 21, 28]` out of 64. The full coda obtains 8/16 on
multiply-then-add last digits, 3/16 on chained addition/subtraction,
9/16 on tens digits of two-digit addition, and 8/16 on tens digits of
multiplication.

For the last coda block, paired accounting gives eleven repairs and four
corruptions, with 49 ties. The four corruption witnesses are:

| Prompt | Correct digit after six blocks | Digit after seven blocks |
| --- | ---: | ---: |
| Tens digit of `9 * 1` | 0 | 9 |
| Tens digit of `8 * 6` | 4 | 8 |
| Tens digit of `2 * 2` | 0 | 4 |
| Start at 5, add 4, subtract 1 | 8 | 9 |

The overall last-block effect is +7/64, or +10.9375 percentage points.
Selecting one of these four wins for early exit after seeing the answer
would create an oracle policy. A useful adaptive exit must be learned
without those evaluation labels and tested on fresh task families.

Gold-donor hits at patch boundaries zero, three, and five are 7, 18, and
26 for real donors, versus 9, 11, and eight for shuffled deltas. Identity
replay already emits the counterfactual gold digit in eight cases. Raw
donor-hit counts on this suite therefore include pre-existing errors;
paired movement and the correctness of the donor's own prediction are
needed for a fuller transfer analysis. The maximum sham norm discrepancy
is 0.1564 percent, and all identity hidden-state differences are zero.

Sources: [stress outcomes](results/stress32/raw.jsonl),
[stress fixtures](results/stress32/fixtures.json).

## Evidence gates

The evidence helper ran against the complete elementary `raw.jsonl` using
the updated 17-comparison registration. The strict EvalMath preflight exits
with code 1 and the recorded error
`matched shams required per independent world`. Deletion-matched scientific
shams have not been measured for the primary prefix contrast. Coordinate
shams from the donor-patch experiment cannot supply that missing control.
The stress suite repeats 17 arm comparisons after the elementary outcomes
were visible; it remains a separate exploratory supplement. Formatting
calibration and later rollout probes add further selection exposure.

The FSI bridge completes with verdict `inconclusive` and exits 2 under
`--require-confirmed`. Its p-values are null because independent clusters
and paired-label exchangeability remain unattested. The descriptive
bootstrap emitted by the library uses the original pair IDs, which share
prompts; it has no independent-population coverage claim here. Readout
selection is exposed and the hypothesis is unregistered. The declared
scientific effect floor is 0.10, while the observed primary effect is
-0.84375. There is no sealed confirmation cohort.

Sources: [FSI receipt](results/pilot32/evidence/fsi_report.json),
[preflight input blocker](results/pilot32/evidence/preflight_input_blocker.json),
[commands and hashes](results/pilot32/evidence/evidence_run.json).

The archived elementary outcomes have SHA-256
`8b758227f9031a4c100f90ca18d6e1d33574c98f6bca8f6ead5dc978e6011608`.
Evidence integration used EvalMath commit
`814bc8f4bdac895f13c2811a204ba711503b8516` and the LoopedTransformers FSI
bridge at starting commit `68eb6f1c2cca99809e83142f6802c429decb6d3a`.
Repository publication and final remote verification are handled by the
parent run.
