# SLT-BPD-04: retain behavior, measure actual credit gradients

Stacked on SLT-BPD-03 (#457), immutable source d19d247. Primary
causal/shuffled null, severe common trajectory-SFT regressions and early
parseable wrong stops are established. The actual mechanism inside
Inkling remains unknown. Second seed stopped on HTTP 402; do not spend
more on that run. Keep private data and previous protected cohorts closed.

The two-state weights in SLT03 satisfy C=U+D and S=U-D, where
D=d*(CE_state1-CE_state2)/uniform_token_mass. Thus the causal vs shuffle
gradient difference is 2 grad D. Matching loss mass does not control
gradient direction or size. Measure actual shared-parameter gradients.

Local objective: verified task CE + beta KL(base||student) on complete
base autoregressive prefixes + signed alpha D. Full categorical KL
uses teacher distributions with detached parameters and explicit masks.
Balance retention by root, including genuine reasoning/termination tokens.
Do not invent EOS or reproduce only the final visible answer.
KL on base prefixes cannot guarantee free-running behavior.

Measure g_task, g_retain and g_credit separately. Define anchor
g_task+beta*g_retain. For supported credit choose a=min(cap,gamma*
||anchor||/||g_credit||); compare plus/minus at the same requested
physical parameter-update norm. For frozen-lens training the same
utility can take g_credit=grad L_lens; shuffled credit then needs a
separate matched label/visit control, not simply sign reversal.
Use exact tied-loop pullbacks in BPD PR #258 LENS_NATIVE_GYM.md.
Retain actual final-answer objective and check native backward support.

objective.probe_updates implements local SGD-direction trials over a
fixed norm ladder, restores the original trainable tensor bytes and
Python/Torch RNG state between candidates, and commits the largest
admitted finite update only after all probes. No optimizer state is
used; a native Adam runner must snapshot optimizer state as well.
The caller owns immutable buffers/teacher/lens identities and cache reset.
Track actual delivered norm, rejected/zero-support trials and cost.
A retention guard is calibrated development evidence, not a guarantee
on held-out behavior. Do not tune thresholds using final evaluation.

## Constructed stress fixture

The engineered teacher has an eight-state register and a deterministic
permutation transition driven by actual emitted WORK tokens. It outputs
a full trace and final answer at base. The compact template teaches an
abbreviated path; its correct forced reports may conceal errors during
free generation. One rank-four recurrent residual adapter modifies the
register and logits at every token, with public transition table and
emitted prefix as inputs. No target label enters generation. This is
deliberately constructed to exercise the objective; it is not an
experiment establishing why the pretrained model stops early.

Measure two forced-state credit effects while clamping the other report.
This controlled estimand differs from the free-continuation SLT03
estimand. Use the actual measured effects, plus their within-example
shuffled counterpart. The two phase values are expected to differ in
this engineered controller; report them. All starts nested in distinct
permutation roots, one grammar.

Seven arms: compact uniform, compact unscaled causal, compact unscaled
shuffled, exact KL uniform, KL plus finite retention guard uniform,
guard plus norm-scaled causal, guard plus norm-scaled shuffled.
Same task roots, reference retention roots, calibration roots, paired
adapter initialization, minibatches, 24 update attempts, requested
SGD norm .25, and all three finite trial evaluations per step. Guarded
arms can reject or take smaller actual steps; report that compute and
update-norm difference rather than claiming equal delivered training.
Beta=2, gamma=.3, coefficient cap20. Guard thresholds: mean KL .08,
worst-root KL .15, mean positive early-EOS excess .02, free accuracy
at least .95 on the separate calibration bank. The unguarded arms
measure these too but accept the full step.

Use 24 compact training roots, 16 full-reference retention train roots,
8 separate guard calibration roots. Freeze all adapters before drawing
24 new development roots, 24 retention roots, 24 longer-depth roots.
Two paired seeds, all eight starts nested in root. Score greedy
free-running terminal accuracy, verified parse/stop, work and token
counts and short-wrong answers. Primary guarded scaled causal vs
guarded scaled shuffle development accuracy, +5pp floor. Archive all
trials, updates, full generated sequences, hashes, and root effects.
EvalMath preflight (vendored exact BPD blob 0ff062f76f5534d9f18425f986ae3e750397f50c)
uses 24 root-level effects, unverified independence, exploratory sham
contrast, unsealed development. No confirmation/scientific winner.

Run:
    python -m unittest experiments.slt_bpd04.test_contract -v
    python -m experiments.slt_bpd04.retention_gym --out runs/slt04

## Native implementation path

native_trace.py is an additive, bounded free-only collector using the
old pinned Native transport and its stop-on-402/429 guard. It archives
actual raw completion token IDs and verified final visible answer.
Only correct, below-cap, nonempty stop completions from declared train
or calibration roots are admitted to hard-target replay. It records
failure/cap rows; never fabricates hidden tokens or an EOS. No live
provider call is needed for the CI fixture. Supply a fresh private root
bundle, pinned LCD/Lean, and configured free credential to collect:

    python -m experiments.slt_bpd04.native_trace --roots NEW_PRIVATE_ROOTS --lcd LCD_CHECKOUT --lean LEAN --out PRIVATE_BASE_ROLLOUTS

This helper is not a hosted full-KL or custom-gradient trainer. Greedy
raw-token imitation is hard-target replay, not the exact KL objective.
The current SLT03 pinned API wrapper exposes chosen-token logprobs and
cross_entropy, not a verified full-vocab teacher distribution or actual
parameter gradients. Do not substitute scalar sampled NLL for KL.
First verify the API's actual capabilities on free tier, without bypassing
billing/rate stops. Prefer the local native adapter for exact KL, actual
gradient scaling, finite rollback and lens supervision. Use complete
native model generation and verified task/retention gates before
optimizing lengths. Old TRN08 atlas is unqualified; use raw/reversible
lenses only after separate qualification. No NDIF. No paid fallback.

## Completed pilot and local utility binding

[RESULTS.md](RESULTS.md) records the CI run and independent audit. The guard reduces collapse but fails held-out retention, and the primary credit comparison remains negative. The additive native_utility.py interface implements a single shared dense LoRA, an actual invocation-cotangent smoke check, immutable bounded full-vocabulary reference banks, streamed root-balanced native gradients and finite rollback trials. Bind a real model's full-prefix logits and free-generation verifier. It requires separate native backward qualification, same-checkpoint reference identity and explicit calibration thresholds. The model loader, packed-kernel parity, semantic lens qualification and actual GPU run are still owner-side requirements. No task selection or commit from evaluation; utility_trials always rolls back. The integration tests use a small differentiable recurrent module only.
