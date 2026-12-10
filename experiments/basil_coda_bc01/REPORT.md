# BC01: what Basil's coda changes

**Evidence class: development experiments on one frozen checkpoint.**

BC01 found four local answer overwrites by the final coda block on saved
arithmetic inputs. The same block repaired eleven errors, raising that suite's
accuracy from 21/64 to 28/64. Causal patches show that the state at the answer
position comes to control the emitted digit during the coda. Teaching the core
to support a shorter coda remains an unrun training experiment.

## Model and experiment

The released Basil has two prelude blocks, five core blocks repeated four
times, and seven coda blocks. Its inference path executes 29 transformer
blocks. The model contains 1,000,251,648 parameters.

Sources: [pinned implementation](https://github.com/Rhine-AI-Lab/basil/tree/e3a743a21e294576e3daacb8799cbf51a4f2185c)
and [pinned checkpoint](https://huggingface.co/Rhine-AI/basil-1b/tree/4a6f256d268118832c62fa6e27aa2df9c3d3bd75).
The downloader and manifests record the weight hash.

We executed the actual model on CPU in BF16. Hooks capture the output after
the final core iteration and after every coda block. All readouts use Basil's
time-conditioned final normalization and its unchanged vocabulary head.
The initial diffusion alpha is 0.001. Every position in the 32-token answer
block starts as uniform token noise, with gold answers used only for scoring.

The native no-think format often began with `The` in calibration. We added
the constant assistant prefix `The answer is ` before block alignment. This
places the scored digit at a known position without supplying its value.
The eight calibration cases went from 0/8 to 8/8 first-token matches. Both
calibration runs and every coda readout remain archived.

The elementary suite has 24 arithmetic pair IDs and eight copy pair IDs,
giving 64 scored cases. Some prompts recur: there are 50 unique prompt strings,
31 unique unordered pairs, and 19 components connected by prompt sharing.
Four calibration prompt strings recur in this suite. These identifiers cannot
be counted as 32 independent replications.

After the full coda reached 64/64 on that suite, we added a fixed stress
generator for multiplication with digit extraction, chained arithmetic,
and two-digit addition. It supplies 32 pairs with 64 unique prompt strings.
No exact prompt overlaps the elementary suite. The supplement was selected
after inspecting the elementary outcomes and retains development status.

## Depth readout

Here, `k=0` means the core output before any coda block. Correctness requires
the exact gold digit to win across all 65,536 vocabulary entries.

| Coda blocks before readout | Elementary, out of 64 | Harder arithmetic, out of 64 |
|---:|---:|---:|
| 0 | 0 | 0 |
| 1 | 0 | 0 |
| 2 | 4 | 0 |
| 3 | 10 | 0 |
| 4 | 20 | 1 |
| 5 | 46 | 4 |
| 6 | 64 | 21 |
| 7 | 64 | 28 |

![Coda readouts and controlled answer-state interventions](analysis/coda_pilot.png)

The fixed output head becomes effective late in this path. A head trained on
final states can read earlier states poorly because their encoding differs.
This curve therefore leaves open whether the coda computes an answer,
gathers it from distributed states, or prepares it for the readout.

## Counterfactual activation patches

Each prompt has a partner that changes one digit and has a different correct
answer. Both members use identical initial token noise and matched seeds for
the recurrent state. We replace only the answer-position residual vector,
while keeping the recipient's prompt KV cache and its other 31 noisy positions.
The remaining coda then runs normally.

The elementary suite is convenient for interpreting transfers because all
unperturbed recipient and donor answers are correct.

| Patch boundary | Donor answer emitted | Shuffled-delta control emits donor answer | Median donor displacement, L2 |
|---|---:|---:|---:|
| Core output | 0/64 | 0/64 | 7.271 |
| After coda block 3 | 22/64 | 0/64 | 38.205 |
| After coda block 5 | 64/64 | 0/64 | 115.957 |

The control permutes the coordinates of the donor-minus-recipient difference
before adding it to the recipient. Within each boundary its displacement
matches the donor intervention closely: maximum relative L2 discrepancy after
BF16 rounding is 0.232% on elementary cases and 0.1564% on stress cases.
All same-state patches reproduce the original hidden state exactly.

These interventions establish answer-specific causal influence at the later
sites on this checkpoint. Their natural displacement grows with depth, which
limits comparisons of intervention strength across boundaries. At the core
boundary, answer information could reside in other positions or in the prompt
cache even when replacing this one vector has little effect.

Stress donor-hit counts require further care because the baseline is often
wrong. Identity runs already emit the partner's gold digit in eight cases.
Raw donor hits are 7, 18 and 26 at boundaries 0, 3 and 5; corresponding shuffled
controls yield 9, 11 and 8. The elementary transfer table avoids this scoring
ambiguity. All stress outcomes remain in the raw receipt.

## Concrete overwrites and the aggregate effect

The last coda block changes these correct first-token decisions:

| Problem | Oracle | After six blocks | After seven blocks |
|---|---:|---:|---:|
| Tens digit of 9 × 1 | 0 | 0 | 9 |
| Tens digit of 8 × 6 | 4 | 4 | 8 |
| Tens digit of 2 × 2 | 0 | 0 | 4 |
| Start at 5, add 4, subtract 1 | 8 | 8 | 9 |

The digit-extraction oracle uses zero for an absent tens place. The final
block repairs eleven other decisions in the 64-case suite. Its net gain is
7/64, or 10.9375 percentage points. Four saved output overwrites establish a
local behavioral effect; destruction of information in the hidden state
requires a further recoverability test.

We also omitted each coda block while retaining the remaining noisy-block
computation. Omitting blocks 1 through 7 yields elementary scores
`[64, 64, 64, 64, 63, 56, 64]`; stress scores are
`[22, 12, 25, 18, 20, 17, 21]`, compared with the full coda's 28.
These local interventions preserve the original prompt caches. Middle-block
omissions therefore measure a hybrid causal intervention. They do not measure
a deployed model with all corresponding prompt caches recomputed.

## Short denoising rollouts

Basil feeds its final pre-normalization hidden state into the next denoising
call through `LoopholeNorm`. Removing a coda suffix changes this feedback.
We tested four ancestral denoising steps, using the pinned upstream posterior
functions and the selected coda boundary for both logits and feedback.

The first 16 pairs from each suite supply 32 prompt cases. The sampler uses a
complete 32-token block, temperature zero and a greedy final draw. Seeds match
across coda variants. This is a selected development subset with fresh noise.

| Retained coda blocks | Elementary first answer token | Stress first answer token |
|---:|---:|---:|
| 3 | 0/32 | 0/32 |
| 6 | 31/32 | 8/32 |
| 7 | 32/32 | 10/32 |

Earlier retained prompt KV entries remain identical under suffix truncation,
so allocating the unused later cache slots preserves the shorter prefix's
behavior. The instrumentation still executes all blocks before selecting a
boundary. Its runtime supplies no compressed-model speed estimate.

The six-block candidate loses an elementary answer across repeated denoising,
despite matching the full model in the first-call suite. A compression loss
must account for the state passed into later calls. Full generated blocks are
saved, while aggregate correctness scores only their first answer token.
Published benchmark generation and longer reasoning traces remain untested.

## Fitted readout diagnostic

A fixed four-fold ridge probe uses saved answer-position states and chooses
among ten digits. Scaling and fitting use each training fold alone. Exact
prompt-sharing components and counterfactual pairs stay in one fold, with
zero prompt overlap across every train/test boundary. Ridge strength is one
and remains fixed throughout the analysis.

| Core-output readout | Elementary | Stress |
|---|---:|---:|
| Original head restricted to ten digits | 11/64 | 6/64 |
| Cross-fitted linear probe | 16/64 | 12/64 |
| Same probe with shuffled training labels | 7/64 | 4/64 |

These counts make early interface mismatch a live explanation. The fitted
probe has limited training data and can learn operand-to-answer associations,
so its success cannot identify completed reasoning. Its failure cannot bound
all possible decoders. The complete stage tables, folds and predictions are
in [results/probes/REPORT.md](results/probes/REPORT.md).

## What this means for compactification

Every coda block has 51,931,136 parameters. The seven blocks contain
363,517,952 parameters, or 36.34% of Basil. Including final normalization and
the vocabulary projection gives a decoder budget of 498,266,112 parameters,
or 49.81% of the model.

| Retained blocks | Total parameters after suffix removal | Parameters removed | Executed transformer blocks at four core loops |
|---:|---:|---:|---:|
| 7 | 1,000,251,648 | 0 | 29 |
| 6 | 948,320,512 | 51,931,136 | 28 |
| 5 | 896,389,376 | 103,862,272 | 27 |
| 3 | 792,527,104 | 207,724,544 | 25 |
| 2 | 740,595,968 | 259,655,680 | 24 |
| 1 | 688,664,832 | 311,586,816 | 23 |
| 0 | 636,733,696 | 363,517,952 | 22 |

The table is parameter accounting for proposed architectures. The observed
quality losses prevent a claim that those reductions preserve capability.
The first training target is six coda blocks, with a loss on the current
answer and on the next-step loophole signal. Progressive reduction toward
three blocks would test the user's proposal to make the core produce more
directly usable states. The training plan retains the general vocabulary head
and uses fresh prompts for confirmation.

An equal-block-count comparison is `(r=4,k=7)` against `(r=5,k=2)`:
both execute 29 blocks after the prelude. The latter removes about 259.7M
distinct parameters. Five loops exceed the released model's stated training
range, so that comparison needs training and its own evaluation.

## Verification, scope and provenance

Five adapter tests and six evidence tests pass. The native checkpoint's hooked
and unhooked CPU executions match bitwise on the recorded parity cases, as do
all 384 identity patches in the two main suites. The sampler checks exact
source hashes and validates posterior frequencies on 32,768 synthetic draws.
The maximum frequency discrepancy is 0.004026 against a fixed 0.015 threshold.

The six recorded model runs total about 389 seconds, including checkpoint
loading and receipt creation. Peak RSS is about 4.29 GiB. These times describe
this CPU setup and its instrumentation.

All results are exposed development data from one checkpoint. The elementary
suite has prompt reuse, the stress suite was added after a ceiling result,
and the rollover/probe choices followed that inspection. There are 17 local
contrasts per main suite, four shortened-rollout comparisons across the two
subsets, and exploratory readout comparisons across eight stages. We make no
population significance or equivalence claim from this search.

EvalMath FSI reports `inconclusive`, with p-values suppressed. Its strict
preflight preserves the missing deletion-matched sham calibration. The
independence and sealed-readout flags remain false. Refer to
[AUDIT.md](AUDIT.md) for exact prompt overlap, comparison accounting and
source-integrity checks. Raw inputs, source snapshots, activation tensors,
per-case outcomes and hashes are included in the reproducibility bundle.
