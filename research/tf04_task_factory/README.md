# TF-04: learning-progress selection at matched update opportunities

Development-only synthetic supervised pilot; verdict REDESIGN_OR_PILOT_ONLY. Base: TF-03 commit d52af032014926a168e18328431dae153bf9ddc6, hosted replay 47795957697 passed.

## Design
The Storyworld transition family adds goal heat, final scene, wait recharge, and rival heat threshold to TF-03's six parameters. The Cartesian space contains 3,456 configurations. A fixed seed samples 96 configurations without replacement. For each configuration, distinct initial states are partitioned before label balancing: half for training, a quarter for calibration, a quarter for development readout. Horizons are sampled from 4..7. All 96 qualify for a balanced 16-example warm start, 96-example candidate pool, 32-example calibration panel and 64-example readout. A recursive exact reachability oracle and a frontier search agree on all 6,144 readout labels. The two algorithms share transition rules. These are distinct parameter tuples, not established independent mechanisms.

All four arms use the same integer perceptron and warm start within a configuration. Each of 12 rounds examines four disjoint balanced pairs. Progress forks four candidate updates from the same incumbent and retains the candidate minimizing hinge loss on the 32 calibration cases; ties select the first slot. Shadow uniform performs the same trial work and retains a random slot. Productive uniform commits all four pairs sequentially; it computes the same number of calibration predictions, which it discards. Productive sham repeats productive uniform with an independently shuffled pair order. Per world per arm: 112 update opportunities, 1,536 calibration predictions, and identical initial/final readout sizes. Progress and shadow commit 40 updates; productive arms commit 112. Counts match work proxies, not measured FLOPs or wall time. Uniform could skip unused calibration work and reallocate its budget; this is an important untested stronger comparator.

## Results
| Arm | Correct / 6144 | Accuracy |
|---|---:|---:|
| Warm start | 3814 | 62.08% |
| Progress | 4526 | 73.67% |
| Shadow uniform | 4038 | 65.72% |
| Productive uniform | 4424 | 72.01% |
| Productive sham | 4409 | 71.76% |

Progress minus shadow = 488/6144 (+7.943 pp), world wins/ties/losses 69/7/20. Progress minus productive uniform = 102/6144 (+1.660 pp), wins/ties/losses 53/9/34. These are exploratory point estimates; no significance, equivalence, efficiency, causal, or transfer claim. Per-world paired counts, source hashes and full raw-output hashes are in manifest.json. The deterministic raw receipt includes every readout state/horizon/label, paired correctness bits, trial losses, selection choices, and work counters. The calibration set is reused 48 times per arm/world; no readout-driven updates occur but the development readout is unsealed. Candidate ordering and fixed class balancing use exact gold labels. The experiment studies within-world supervised classification, not plan generation, RL, cross-world transfer or a native language model.

## Preflight
Unit: world configuration sampled without replacement; independence unverified. Primary contrast progress versus productive uniform at matched update/prediction counts. Secondary progress versus shadow uniform; two planned comparisons. Scientific minimum 5 pp, hypothetical target 10 pp, measurement resolution 1/64. Largest absolute productive-sham difference 25 pp. Conditional 95/95 order-statistic floor 21.875 pp (rank 95 of 96); its independence assumptions have not been validated. Pinned EvalMath planner returns REDESIGN_OR_PILOT_ONLY, strict exit 2: readout unsealed, independence unverified, target and observed effect below variation floor, confirmation underpowered. Hypothetical 256-world design does not resolve the target; normal planning resolvable effect 23.634 pp. No confirmation cohort authorized.

## Reproduce
Python 3.13.5, stdlib pilot, pytest for tests. Local: four tests passed; full pilot 12.60 s wall, 110864 KiB max RSS. No GPU, model API calls or protected data. From repository root:
```sh
PYTHONPATH=. python -m pytest -q tests/test_tf04_task_factory.py
PYTHONPATH=. python research/tf04_task_factory/pilot.py --output /tmp/tf04/receipt.json --preflight-input /tmp/tf04/preflight_input.json
python /path/to/pinned/EvalMath/skills/evalmath-mechinterp-power/scripts/preflight.py --pilot /tmp/tf04/preflight_input.json --out /tmp/tf04/preflight.json --strict
```
Planner source commit 8305f5128dd623db6cc0e5e89da03f5be390683a, Git blob 0ff062f76f5534d9f18425f986ae3e750397f50c. Strict exit 2 is expected. Hosted workflow verifies hashes and uploads the regenerated full raw receipt. The repository contains a compact manifest and regeneration code rather than the 1.9 MB pretty-printed receipt; full local archive is retained separately.

## TF-05 work order
Use fresh development configurations and larger readout panels. Add a compute-reallocated productive baseline that consumes the selector's calibration budget in actual training, a fresh or rotating calibration panel, and a cross-world selector/learner arm. Test whether calibration improvement predicts future readout improvement without repeated panel overfit. Predeclare cost metrics, scientific effect floor, and grouping by transition equivalence; retain all rejected cases. Avoid confirmation release until an independently calibrated variation floor and actual power planning pass. Preserve earlier seals. Native DataGoblin/Inkling training remains unrun.
