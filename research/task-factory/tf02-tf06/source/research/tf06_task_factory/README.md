# TF-06: label-efficient selection against averaged uniform replay

Synthetic public-development supervised active learning. No native LM or RL evidence. Base TF-05 commit becd820144e4e99eab3af5fdaef698ba80a7162f, hosted replay 47800295489 passed.

## Protocol

Exclude all exact configurations proposed in TF-04 and TF-05 and the TF-03 parameter subspace. Select one remaining configuration per transition-parameter tuple (goal parameters excluded), and require distinct SHA-256 signatures of transition outputs on a fixed finite diagnostic grid plus domain extent. All 288 tuples have distinct diagnostic signatures; this witnesses different tested transition behavior but does not prove statistical independence or absence of isomorphic dynamics. Earlier experiments may have exposed the same transition families. Form 72 four-world blocks with two training worlds and two readout worlds. Readout uses 64 balanced cases per world; five blocks fail the quota. The estimand is eligibility-conditioned balanced development accuracy. Candidate training states are sampled without replacement with their features only; labels are queried only when acquired. The raw receipt preserves choices, queried labels, readout correctness bits, rejection counts and deterministic input hashes.

All arms use the same averaged integer perceptron, 24-example warm start and 64 acquisition rounds from six unseen candidates per round. Margin chooses the minimum absolute score of averaged weights; uniform chooses a random slot. Reallocated uniform uses the same random acquisition sequence and spends 384 saved dot products on 128 extra passes through already acquired labels; the sham uses another replay order. All arms query exactly 88 labels. Margin performs 88 updates and 384 probes; reallocated arms perform 216 updates and zero probes; both consume 648 vector-work units (3 per averaged update, 1 per probe). Lower-cost uniform consumes 264 units. The fixed count proxy includes one prediction, one weight-update opportunity and one weight accumulation per update. It does not match actual FLOPs, cache effects, oracle runtime, feature generation or wall-clock by arm. The shared deterministic oracle cache is an implementation optimization, not separate runtime evidence. No speculative fitting or calibration label costs. The two oracle search routines share the transition implementation.

## Results

67/72 eligible blocks, 8,576 scored cases per arm and exact frontier-versus-recursive reachability agreement on all scored readout labels.

| Arm | Averaged correct | Raw final correct |
|---|---:|---:|
| Margin | 5606 | 5202 |
| Uniform | 5625 | 5336 |
| Reallocated uniform | 5749 | 5420 |
| Reallocated uniform sham | 5754 | 5355 |

Warm start 5034/8576. Margin minus reallocated = -143/8576 (-1.6674 pp), 27 wins, four ties, 36 losses. Margin minus cheaper uniform = -19/8576 (-0.2215 pp). All averaged readouts beat their respective raw final weights in aggregate. This comparison is descriptive; raw-vs-average outcomes are not a registered causal mechanism test. Five failed label-quota blocks remain in the receipt.

## Preflight

Unit is a complete four-configuration block, with independence unverified; readout is development, unsealed. Primary contrast margin vs reallocated; secondary margin vs cheaper uniform. Equal primary dose 88 label queries and 648 vector-work units, scientific floor 5 pp, hypothetical target 10 pp, resolution 1/128. 67 observed sham block differences give conditional 95/95 upper order statistic 7.03125 pp (maximum; independence assumptions unverified). Pinned EvalMath preflight returns REDESIGN_OR_PILOT_ONLY, strict exit 2, for unsealed readout, unverified independence and pilot effect below variation floor. Hypothetical normal-based 42-block requirement and 8.2321 pp resolution at 256 blocks are planning estimates conditional on those assumptions. No confirmation authorization. The existing diagnostic world universe supports only 72 disjoint four-world blocks under this grouping, so a larger independent world space is needed for a 256-block design.

## Reproduction

Local Python 3.13.5, three tests passed, full pilot 9.59 s wall and 109288 KiB peak RSS. From root:
```sh
PYTHONPATH=. python -m pytest -q tests/test_tf06_task_factory.py
PYTHONPATH=. python research/tf06_task_factory/pilot.py --output /tmp/tf06/receipt.json --preflight-input /tmp/tf06/preflight_input.json
python /path/to/pinned/EvalMath/skills/evalmath-mechinterp-power/scripts/preflight.py --pilot /tmp/tf06/preflight_input.json --out /tmp/tf06/preflight.json --strict
```
EvalMath pinned commit 8305f5128dd623db6cc0e5e89da03f5be390683a, preflight blob 0ff062f76f5534d9f18425f986ae3e750397f50c. Expected exit 2. Manifest includes all paired block counts and full replay hashes; hosted workflow regenerates, verifies and uploads the full receipt. Local raw archive retained separately. No model API calls, protected data access, or new GPU runs.

## Next work order: TF-07

The series has now tested difficulty ranking, speculative learning progress, and cheap uncertainty selection; none establishes useful improvement over a strong compute-reallocated baseline. Stop tuning these synthetic perceptron selectors on the same world family. Carry forward exact validation, leakage grouping, typed attempt costs and uniform replay as the baseline. Next bridge to a real DataGoblin or Inkling development task stream with a budgeted, frozen native checkpoint and independent task families. First perform CPU-only source and verifier replay, then obtain authorization for any necessary model training or paid inference. Compare a uniform label-balanced curriculum against one predeclared selection policy, at matched label acquisition and measured training-token/compute budgets, with multiple independent fit seeds and separate development roots. Record failures and calibration costs. Existing confirmation seals remain intact; no native results are asserted.
