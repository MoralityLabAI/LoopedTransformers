# Native LF-DFLASH-01 handoff (prospective design; unrun)

## Objective and limits

Test whether multiple recurrent visits improve future-token drafting at equal
trainable parameters and equal fitting exposure on a frozen causal checkpoint.
The primary endpoint is normalized accepted prefix length for eight proposed
tokens beyond the same verified anchor. This is a predictive efficiency
hypothesis; a BPD mediation hypothesis requires a separate causal dose/null
study. Never substitute a draft cache for the target cache.

Resource envelope: CPU and system RAM only, 2 compute threads, hard 6 GiB
process-tree RSS budget under an external cgroup/job-object supervisor,
25-second smoke timeout per native forward subprocess, at most 30 minutes
total for initial capture and small fit. Refuse to launch when hard limits
cannot be applied. No paid API, GPU, remote target calls, untrusted remote code,
or new model downloads. Keep existing protected cohorts sealed.

## Stage 0: native interface audit

Start with a locally available hash-verified GSF-10 trained causal teacher,
then a locally available Baby Goblin/Direct A causal checkpoint (record exact
checkpoint, tokenizer, config, code and fixture hashes). A TRM solving Sudoku
as a final board is unsuitable for token-speculation claims unless it exposes
an actual autoregressive token policy and a defined verifier. Use it only for
state-probe engineering otherwise. Consult LoopedTransformers AGENTS.md,
the Floodgates README, GSF-10/FG-05/FG-06, and EvalMath's power skill.

Inventory the native prefix cache and position/mask semantics. Capture per-visit
features at the same last verified prefix token, including first/last visit,
at least two middle taps when available, and multiple distinct physical-layer
taps within a visit when the architecture permits. All taps must come from
the causal prefix, never from teacher-forced future tokens. Record
(root, trajectory, position, target checkpoint, target state/cache identity,
physical layer, visit, dtype, shape, content hash) for each capture. Cache
features only for committed tokens. Charge extraction, retention, projection,
and memory traffic. No target or cache mutation is allowed during draft.

Freeze a trace of ordinary greedy target decoding; verify one-token and
batched target logits at each position, including mismatch, full acceptance,
EOS, sequence cap, cache rollback, padding, context boundaries and tie-breaks.
Check exact generated tokens and predeclared logit tolerance; a failed parity
gate stops the study. Greedy only. Sampling needs the true conditional
proposal law and exact rejection correction; it is out of scope.

## Stage 1: on-policy capture and fit

Use benign arithmetic, pointer-chase, Boolean repair, proof-like and
storyworld sequences from independent newly generated source roots.
Generate target continuations at temperature zero. Use the same verified
anchor for every arm; if a next token is already known from target logits,
condition on that anchor and exclude it from scored speculative proposals.
Logits for the following k positions are the supervised labels/target tokens.
Keep fitting, development calibration and confirmation roots disjoint by
source world/family; separate target checkpoint seeds from fit seeds.
Capture train-only normalization and projection parameters; never learn from
dev/confirm features. Check sample diversity and saturation before fitting.

Primary arms with identical projected feature width and trainable parameter
budget (report exact counts and active FLOPs): final-only, first-only,
physical-layer taps where meaningful, all-loop ordered fusion. Secondary:
loop differences, train-only low-rank spectral fusion; rank-matched random
and shuffled/donor controls for a later BPD-guided arm. Match activation
normalization, input width, optimization updates, tokens, precision and
seeds; match active rank and account for redundant repeated features.
Use a block-conditioned small decoder (parallel masked slots; fixed candidate
length and read-only causal teacher cache). Use 1M parameters for the primary
native pilot, within +/-1% count; explore 4M/16M only after the resource and
acceptance gates pass. Evaluate k=2,4,8,16 using a fixed registered policy.
A separate adaptive draft-length experiment must calibrate confidence/loop
convergence only on development data, then freeze thresholds.

## Stage 2: fair verify and measure

For proposal d[1:k], verify its causal positions with the unchanged target.
Accept the longest matching prefix; emit first target disagreement or bonus
token if budget remains. Restore exact target cache for the accepted prefix;
append only verified tokens. Compare against ordinary greedy decoding for
every episode. Include serial reference and actual native block verification
if available. Report prefix-survival curve P(A>=j), E[A], target calls,
emitted tokens per round, draft training/inference FLOPs, actual target
token-block visits (including discarded candidates), cache bytes/read/write,
and measured end-to-end time and memory. Time paired AR and speculative runs
at identical thread count, context, batch, and dtype; warm up before timing.
Separate cold-start cost. Never equate E[A+1] with throughput speedup.
Without a real batched verifier, return engineering parity only.

## Stage 3: power and evidence

Primary contrast: per-root mean normalized accepted prefix (k=8, 1M) ordered
fusion minus final-only. Average fit-seed replicates inside root, stratify
by frozen target; separately replicate on at least two trained checkpoint
seeds before claiming teacher generalization. Engineering floor 0.05 absolute
and desired effect 0.10; recalibrate measurement/sham variation before opening
confirmation. Use at least 64 new independently sampled development roots per
teacher for sham calibration and at least 3 paired fit seeds when feasible.
Use same-source final-control fits, matched rank-random bases and predeclared
shuffled intermediate features retaining the final feature, to estimate
variation and separate the contribution of correctly aligned loop features.
Report all actual comparisons; secondary screens are exploratory. Predeclare
a fixed primary comparison or adjust the actual confirmatory family.

Run the actual pinned EvalMath preflight on development root effects and
matched sham magnitudes, per target, before allocating additional compute.
Set flags honestly. Freeze new confirmation manifests and hashes only after
preflight (128 roots per teacher is a proposed capacity, not a power claim).
Use root-level interval and appropriate paired continuous/cluster inference;
apply the finite-sample bridge only to registered binary correctness. Keep
all receipts and root identities. If the sham floor cannot be estimated, use
ADD_FRESH_ROOTS; if seed uncertainty dominates, ADD_FIT_SEEDS; if effect falls
below the scientific or measured sham floor, REDESIGN_INTERVENTION. Treat
these as planning annotations until the repository's actual EvalMath
interface exposes them. Do not open confirmation on a failed official gate.

## Deliverables

Native adapter and parity tests, immutable checkpoint and split manifests,
root-level raw development outcomes, explicit cost receipts, strict EvalMath
reports, resource supervisor logs, and an honest blocked/complete status.
Commit to a research branch and provide a commit-pinned URI. Stop at the first
failed gate; preserve the failed receipt. No claim of DFlash2 reproduction or
speedup without a native performance test.
