# LF-DFLASH-01 native development results

GSF-10 completed Stage 0–2 on one frozen trained target. Baby Goblin Direct A stopped at its Stage 0 resource gate. No confirmation manifests or outcomes were created, and existing protected cohorts were outside the run.

## GSF-10

The cached 11,179-parameter seed-137 target matched its training receipt and the pinned GSF-10 source. The CPU-only run used FP32 with two compute threads. The target has one shared physical layer and four logical visits. The first, final and both middle visits were captured at the same committed token. The physical-layer comparison requires a separate target with multiple distinct physical layers.

Native Stage 0 checked 38 batched verification cases, including every forced mismatch position at the registered lengths, full acceptance, bonus and correction, cache rollback, sequence cap, context boundary, and external EOS. The integer vocabulary has no padding or EOS token. The padding fixture trims by declared length before prefill, and the stop fixture declares an ordinary token as an external EOS. Greedy argmax uses the lowest token ID for a tie. The maximum serial-to-batched logit error was 2.86e-6 against the absolute tolerance of 2e-5. The target cache used one bank per visit with positions offset by committed prefix length and causal masking over the suffix. The drafter only read the same final-visit prefix KV in all arms. The verifier used the unchanged target with its full per-visit cache.

Fitting used 96 source worlds and scored 64 disjoint development worlds. The five generator families use short integer encodings of arithmetic, pointer chasing, Boolean repair, proof-like sequences and storyworld transitions. GSF-10 learned a small synthetic sequence policy. These prompts provide diversity for on-policy drafting and do not measure semantic task accuracy. Twenty fixed anchor cuts per root were scored. The fit and development samples contained 1,257 and 912 distinct 16-token target blocks, respectively. Their most common blocks made up 2.92% and 3.20% of cuts.

All 15 fits used 999,695 trainable parameters, rank-32 projected inputs, 128 updates, 32,768 labeled slots and the same three fit seeds. Normalization and projection used fitting roots only. The primary arms were first visit, final visit and ordered fusion of all four visits. Rank-matched random projection and shuffled intermediate visits with the final visit retained were diagnostic arms. The feature and cache paths, split identities and per-fit work are recorded in the raw receipts.

| Conditioning | Fixed-anchor accepted-prefix fraction at k=8 | Mean accepted tokens per native proposal at k=8 | Ordinary / speculative elapsed seconds at k=8 |
| --- | ---: | ---: | ---: |
| First visit | 10.92% | 0.557 | 5.27 / 9.15 |
| Final visit | 12.49% | 0.683 | 4.97 / 8.54 |
| Ordered fusion | 12.02% | 0.725 | 5.37 / 8.76 |

Fixed-anchor estimates pair the exact same committed prefixes across arms and average fit-seed replicates within root. The primary contrast of ordered fusion minus final visit was −0.47 percentage points. The descriptive, family-stratified paired root bootstrap interval was −1.14 to +0.19 points. The native rollout statistic is policy-dependent because accepting different proposals shifts subsequent anchor positions.

All 2,304 warmed, paired Stage 2 episodes reproduced ordinary greedy output exactly. Every cell at k=2, 4, 8 and 16 was slower than ordinary decoding. The fastest relative cell was ordered fusion at k=2, taking 1.45× ordinary elapsed time. At k=8, ordered fusion spent 106,424 target token-block visits versus 39,936 for ordinary decoding on the same episodes. The raw receipts include the prefix survival numerators and denominators, emitted tokens, target calls, discarded work, KV traffic, feature capture and retention, projection costs, estimated drafter matmul FLOPs, and wall times. Byte tallies describe logical tensor traffic. End-to-end paired timings include prefill, feature extraction, drafting, verification and rollback. Provenance hashing has its own timing and retained-cache measurement. Warm-up passes precede paired timings and are included in the overall process measurement.

The measured GSF-10 process took 231.24 s including capture, fitting, measurement and receipt writing. It peaked at 370.4 MiB resident and 403.0 MiB job commit. The separate parity process took 6.65 s. A first pilot attempt stopped on a drafter tensor-shape error during warm-up. The same registration was replayed after correcting the shape and deducting the failed attempt's 12.29 s from the 30-minute cap. Its partial receipts are retained.

## EvalMath decision

The actual pinned strict preflight returned exit 2 and `REDESIGN_OR_PILOT_ONLY`. It used 64 development-world effects and nine diagnostic sham magnitudes per world, including final-only seed contrasts and the two intermediate-feature controls. The 95/95 upper sham bound was 21.25 points, above both the registered 5-point engineering floor and the desired 10-point effect. The observed mean was below that bound. The input deliberately reports no new sealed holdout and treats 128 roots as a planning capacity. The result supports development only. This one checkpoint does not establish teacher generalization or causal mediation.

## Baby Goblin Direct A

The local FP32 export has 999,352,320 parameters and a native schedule of 14 physical layers across 24 visits. The audit verified the pinned runner source, tokenizer and token fixture. It stopped during the runner's checkpoint load with Windows exit `0xC0000005`. The supervisor recorded 7.67 GiB job commit and 214.9 MiB peak resident working set and rejected the run under the 6 GiB envelope. The worker never recorded completion of the checkpoint load. No Baby Goblin forward, greedy parity pass, fitting or physical-layer comparison is claimed. A separate pre-load attempt with a transcription error in the tokenizer pin is retained, along with the corrected resource failure.

## Reproduction and receipts

Use the local checkpoint and source with the hashes in [native_registration.json](native_registration.json) and [checkpoint provenance](native_receipts/gsf10-checkpoint-provenance.json). The source is the GSF-10 `gym.py` at the registered [HybridTRMLDT commit](https://github.com/MoralityLabAI/HybridTRMLDT/tree/6a50a934857bab41257acaf5741c09b97fc5f4d2/research_gym/benchmarks/floodgates_gym). The tests and measurement run require Windows, a direct 64-bit Python executable and the local CPU-only PyTorch installation. The supervisor starts one suspended worker, verifies limits, then resumes the worker on two logical CPUs. It uses a 6 GiB job commit limit and a hard working-set maximum 1 MiB below 6 GiB for its single active process.

```powershell
# Run from the repository root with $python, $source and $checkpoint set.
$base = 'research_gym/lf_dflash01'
$run = Join-Path $env:TEMP 'lf-dflash01-replay'
New-Item -ItemType Directory -Force $run | Out-Null
& $python "$base/native_limits.py" --phase smoke --receipt "$run/gsf10-parity-resources.json" --log "$run/parity.log" -- $python "$base/native_gsf.py" --source $source --checkpoint $checkpoint --receipt "$run/gsf10-parity.json"
if ($LASTEXITCODE -ne 0) { throw 'GSF-10 parity gate failed' }
& $python "$base/native_limits.py" --phase fit --receipt "$run/gsf10-pilot-resources.json" --log "$run/pilot.log" -- $python "$base/native_pilot.py" --source $source --checkpoint $checkpoint --out $run
if ($LASTEXITCODE -ne 0) { throw 'GSF-10 pilot failed' }
# $evalmath points to the pinned preflight.py file from EvalMath.
& $python "$base/audit_native_receipts.py" --receipts $run --evalmath $evalmath
```

- [Raw receipts and resource measurements](native_receipts)
- [GSF-10 parity tests](native_gsf.py)
- [Strict EvalMath report](native_receipts/gsf10-evalmath-strict.json)
- [Direct A resource gate](native_receipts/baby-goblin-parity-resources.json)
