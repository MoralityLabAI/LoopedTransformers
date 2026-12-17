# SLT-15 and SLT-15B reproduction record

## Status

The frozen main sweep and forced-radius study completed again on CPU. The primary main-sweep result and all capped/adaptive final accuracies match the published research README to its reported precision. Raw SGD and several forced-radius counts differ. The original receipt bytes were unavailable in this workspace and were absent from the recent artifact listing; the comparisons below use the pinned repository report. The cause of these differences remains unresolved.

This run is a reproduction of the public development protocol. It supplies new receipts and retains the original reported results as a separate record.

## Source and runtime

Repository: https://github.com/MoralityLabAI/LoopedTransformers/tree/972e4d4aea39b766b2f67ee2039c59d81e98b6f7/experiments/slt_pattern_engineering

All downloaded source bytes match the committed Git blobs:

| Source | Git blob |
| --- | --- |
| radius.py | 26a8a5f8f5848a43ed7c1aef13bd96c5f0b2ae9a |
| stability.py | ec7f17789d450efbe200b94a8b9f2a0b5655c42b |
| boundary_probe.py | 72a140ef6a3bdbba72e972424b19c7dd57da08ac |

The reproduction used Python 3.12.16, PyTorch 2.10.0+cpu and NumPy 2.3.5 on Linux x86_64, with one PyTorch thread per worker. CUDA was unavailable. Four workers executed the main sweep, each with three seeds. Maximum worker wall time was 40.35 seconds. Four two-seed workers executed the stress study, with a maximum wall time of 6.96 seconds. The setup used an isolated virtual environment and changed no experiment source.

## Main sweep

The run contains all seeds 221 through 232, eight arms and 24 continuation updates per arm. Exact paired correctness requires correct answers for both the original graph and its single-edge edit at loop depth 12.

| Arm | Published random-mapping accuracy | Reproduced accuracy | Reproduced permutation accuracy |
| --- | ---: | ---: | ---: |
| Cap .05 | 24.24769% | 24.24769% | 21.64352% |
| Cap .10 | 34.60648% | 34.60648% | 32.06019% |
| Cap .20 | 59.25926% | 59.25926% | 57.75463% |
| Cap .30 | 69.03935% | 69.03935% | 66.55093% |
| Cap .40 | 70.02315% | 70.02315% | 67.93981% |
| Cap .60 | 70.31250% | 70.31250% | 67.70833% |
| Raw SGD | 67.82407% | 68.75000% | 66.89815% |
| Adaptive | 69.21296% | 69.21296% | 67.24537% |

Adaptive minus cap .20 is +9.95370 percentage points, with eight positive seeds, three ties and one negative seed. Adaptive activates at 105 updates, reduces the available .60-capped step once and rejects zero steps. The larger fixed caps have higher final accuracy: .40 exceeds adaptive by .81019 points and .60 by 1.09954 points. This comparison provides little evidence that the guard itself adds benefit. It compares a policy with larger available steps against the smaller .20 baseline.

Reproduced raw-SGD transfer accuracy differs from the documented 66.08796%. Its mean maximum drawdown is 7.23380 percentage points, compared with the documented 10.30093. Both records show one collapse followed by recovery. Each capped/adaptive arm has zero collapses under the protocol's thresholds. The model has 1,342 parameters and learns synthetic pointer walks; these scores establish no result for Inkling or DataGoblin document training.

## Forced-radius study

All eight frozen seeds 234 through 241 completed. Each has seven checkpoints and two sampled directions. Probes apply absolute displacement radii through 2.0 without adopting those perturbed states. The following counts measure whether any tested radius loses more than five percentage points from the current checkpoint, among checkpoints initially at or above .75 accuracy.

| Evaluation and direction | Published unsafe checkpoints | Reproduced unsafe checkpoints |
| --- | ---: | ---: |
| Random mapping, descent | 6 / 37 | 8 / 37 |
| Random mapping, random direction | 2 / 37 | 1 / 37 |
| Permutation, descent | 8 / 38 | 10 / 38 |
| Permutation, random direction | 2 / 38 | 2 / 38 |

Both records report no sampled reentry. Reproduced median first-unsafe radius among uncensored descent rays remains 2.0 for random mappings and 1.5 for permutations. Most rays remain right-censored at the grid endpoint. The median raw optimizer-step norm is .110550813 in this run; the README reported .11064. Checkpoints share training trajectories, so these checkpoint counts cannot be treated as independent trials.

## Verification

Both study-provided receipt auditors passed on the new receipts. A separate standard-library checker validated the complete seed schedules, required families and arms, batch counts, graph domains, exact oracle labels and all recorded metrics. It also checked selected anchor predictions against the next checkpoint's zero-step predictions, recomputed the controller choice independently and bound each receipt to its pinned top-level source hash.

| Quantity | Main sweep | Forced-radius study |
| --- | ---: | ---: |
| Evaluation graph variants | 14,688 | 3,456 |
| Selected/initial training graphs | 30,720 | 22,784 |
| Recorded predicted labels | 5,424,192 | 354,816 |
| Optimizer decisions | 2,304 | 192 adopted updates |
| Candidate/probe states | 18,432 | 1,232 |

The independent checker performed 387,288 assertions for the main receipt and 86,659 for the stress receipt. Repeat runs of main seeds 222 and 230 and stress seeds 234, 235, 238 and 239 matched their first reproduction run objects exactly, including recorded floats and predictions. This supports repeatability on the current runtime. It does not explain the differences from the original aggregate report.

The standard-library checker can audit either complete frozen study without importing PyTorch:

```sh
python independent_integrity.py --radius radius-reproduction-receipt.json --stress boundary_probe-reproduction-receipt.json --out audit.json
```

It checks recorded evidence and completeness. Independent gradient recomputation, parameter replay and proof that a receipt came from execution remain outside its scope. Model execution was separately performed in this reproduction. Neither this run nor the earlier sweep provides a population guarantee or a critical-radius certificate.

## Receipt identity

| Artifact | SHA256 |
| --- | --- |
| Original main receipt, reported by README | e5a831bb1737fd916af90a8b251bebf66fe5ca2eec7d3cb1f2850857a18d60b6 |
| Reproduction main receipt | bd653eeecf494cdf44f7e21427e11b6e29fbdefa69e0baee00546715c979e3c6 |
| Original stress receipt, reported by README | 866ecd52eafecea4cd47a9a544a4312f5e6e10a1a8d819c7ca1f58d514b5c3c2 |
| Reproduction stress receipt | 508466853693ace8bcde6ebb8e1cdb6483144bd50764fce474f2ea2eab3b2502 |

Receipt hashes differ by design because the new artifacts include reproduction provenance and new timing records. The observed metric differences are stated above independently of those hash differences.


## Evidence contract

| Field | Recorded scope |
| --- | --- |
| Experimental unit | Independently seeded model training and generated graph draws; roots and checkpoints within one run share that model. |
| Number of units | Main sweep: 12 seeds. Forced-radius extension: 8 seeds. Same seeds reused in this reproduction. |
| Scored cases | Final main readout: 1,728 random-mapping pairs and 864 permutation pairs. Stress: 1,152 evaluation roots across eight seeds, repeatedly queried at seven checkpoints, two directions and eleven radii. |
| Primary contrast | Adaptive minus fixed cap .20 final random-mapping R12 paired accuracy. |
| Physical dose | Main displacement caps .05, .10, .20, .30, .40 and .60, truncated at raw SGD norm; raw SGD uses learning rate .5. Forced probes use absolute radii through 2. |
| Scientific variation floor | The research log used a provisional five-percentage-point floor. Its value has not been established by a matched-sham calibration for this contrast. |
| Matched-sham floor | Uncalibrated for the adaptive-versus-fixed contrast. A random probe direction is a secondary comparison; it does not calibrate a trajectory-level sham floor for the guard. |
| Comparison exposure | One named primary within eight arms, additional transfer and trajectory endpoints, and an eight-seed stress extension chosen after inspecting main-sweep truncation. A prospectively registered familywise error budget is absent. |
| Resolution and power | Development observations only. Twelve main seeds and eight stress seeds do not establish the planned resolution for a population effect or a mechanism threshold. |
| Readout exposure | Anchor sets are adaptively reused. Audit/final readouts do not control training; their public results have informed subsequent research. The reproduction introduces no sealed confirmation set. |
| Controls | Identical initialization and batches within a seed; fixed caps and raw SGD. All arms score selection candidates; cap .20 and adaptive incur additional audit scoring. Larger available steps confound the adaptive-versus-.20 interpretation. |
| Evidence class | Suggestive observational, with power-limited mechanism inference. Exact finite identities and the separately compiled quotient proof retain their own evidence scope. |
| What would change the inference | A frozen comparison with the strongest fixed-cap baselines, measured independent sham variation, enough fresh training units to resolve the declared floor, and a sealed readout reserved before selecting policies. |

This contract follows the repository's [EvalMath mechanistic-resolution skill](https://github.com/MoralityLabAI/EvalMath/blob/main/skills/evalmath-mechinterp-power/SKILL.md) and [FSI-01 evidence gate](https://github.com/MoralityLabAI/EvalMath/blob/main/paper/finite_sample_inference.md). No new p-value or causal confirmation is asserted from this reproduction.
