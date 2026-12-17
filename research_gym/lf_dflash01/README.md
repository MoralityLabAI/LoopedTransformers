# LF-DFLASH-01 — loop-conditioned block drafting

The exposed engineering fixture is complete. The native GSF-10 development
pilot completed Stage 0–2, and Baby Goblin Direct A stopped at its Stage 0
resource gate. No confirmation data were generated or scored. See
[native results and receipts](NATIVE_RESULTS.md).

## Reproduce

From the repository root, using Node 20+:

    node --max-old-space-size=256 research_gym/lf_dflash01/pilot.cjs > /tmp/lf-dflash01.json

The executable is a dependency-free, CPU synthetic reference. It trains four
equal-shaped linear block heads on greedy on-policy traces of two frozen,
random, weight-tied nonlinear recurrent targets. This is not a transformer,
a trained language model, or a DFlash2 implementation. Each fit has 3,136
parameters (including bias); all heads predict eight future symbols and
truncation evaluates k=2/4/8. The final and first controls repeat a single
visit in four slots. Fusion concatenates all four visits; delta concatenates
the first visit and three consecutive differences. Identical train/dev
initial-context IDs and fit seeds are used for every arm.

The target step is called to obtain all four visits from the current prefix.
The serial verifier calls the frozen target again at each proposed position,
emits the target's token on the first mismatch, or emits a bonus token when
the whole proposal matches and generation budget remains. It never consumes
unverified proposals into target state. This charges the feature extraction
as extra target work and deliberately makes no latency claim. A hypothetical
batched verification-slot count is only a shape/work diagnostic, not an
implemented batch verifier.

- 2 target seeds (31,37); 2 paired fit seeds (101,103).
- 32 train and 16 exposed development initial contexts per target.
- 9 fixed prefix positions per initial context, 16 generated tokens per rollout.
- 4 basic assertions plus all 768 root/fit/arm/block greedy parity assertions.
- All 768 outcomes are retained in synthetic_receipt.json, which also records
  exact denominators, target calls, feature calls, and hypothetical verify slots.
- At k=8, final/fusion offline normalized accepted prefix is 90.4731%/89.6050%;
  emitted tokens per serial verification round 5.9883/5.8182. Both make 1024
  serial target calls across their 64 traces, plus 171/176 feature calls.
  Greedy parity is exact in the fixture. No measured speedup.

The small random teachers are highly predictable; no independent trained
checkpoint result, native cache transport, tensor compression, true block
verification, physical-layer comparison, sampling, or 1M+ parameter training
has been performed. Final-only tiling matches tensor shape/parameter count
but changes the input feature covariance; the comparison is predictive and
does not isolate a causal mechanism. The seed generator and conditional root
independence are not independently audited.

## EvalMath and allocation

Read [EvalMath's skill](https://github.com/MoralityLabAI/EvalMath/blob/3c9afc089d4e3ef57b876d19952a270fe44944dc/skills/evalmath-mechinterp-power/SKILL.md)
and the root AGENTS.md. The primary planning contrast is the within-root
difference in mean accepted-prefix fraction at k=8, fusion minus final,
averaged across fit seeds. The fit-seed difference within final-only is a
diagnostic sham proxy, not a validated causal intervention sham. A 0.05
absolute effect floor, 0.10 target, 1/144 per-root resolution and one primary
comparison are chosen engineering defaults. evalmath_pilot_inputs.json
contains separate official preflight inputs for each frozen synthetic target.
There are only 16 development contexts per target; a distribution-free 95/95
sham tolerance bound needs at least 59 independent units. The flags for
sealed holdout and independent-unit audit are deliberately false.

Expected strict gate: REDESIGN_OR_PILOT_ONLY. Allocation recommendation:
REDESIGN_INTERVENTION (replace the saturated random teacher with a trained
native one, build real cache/verification instrumentation); then ADD_FRESH_ROOTS
for the native sham calibration. These allocation labels are advisory and are
not claimed as output of the installed EvalMath implementation. Do not use
binary FSI-01 on this continuous endpoint or count repeated prefixes as
independent worlds. See NATIVE_PROTOCOL.md for the staged handoff.

## References

- [Blackfrost DFlash2](https://huggingface.co/Blackfrost-AI/Cyber-Frost-35B-DFlash2):
  on-policy draft fit, multi-layer teacher taps, block size 8.
- [Floodgates note and GSF-10/FG-05/FG-06](../../papers/floodgates/README.md).
- [GSF-10 gym](https://github.com/MoralityLabAI/HybridTRMLDT/tree/gym/gsf10-floodgates-20261128/research_gym/benchmarks/floodgates_gym).
