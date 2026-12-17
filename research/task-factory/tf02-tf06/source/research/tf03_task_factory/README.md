# TF-03: expanded Storyworld and matched CPU curriculum pilot

**Verdict: REDESIGN_OR_PILOT_ONLY.** Synthetic supervised learning on finite environments, not native LM/RL evidence.

Base: TF-02 draft PR #464, commit 414fffde26e14c69c77d4379cca343fcf769004c. Hosted run 47794705144 passed all 960 reachability crosschecks and 512 native reference controls; original Storyworld had 120 distinct tasks and 95 start groups from 128 roots, with blind NONE at 77/128. TF-03 is an original parameterized extension, not an alteration of those historical results.

## Design

A world configuration varies the rival evidence threshold, sabotage heat, delayed trust loss, goal trust/evidence, and energy cost. The 96 distinct parameter tuples each have 720 possible initial states. Parameter tuples are groups, not a certificate of distinct dynamics or independent draws. Both horizon-bounded DFS and frontier enumeration use the same explicit transition rules; their agreement audits search, not independent transition implementations. Plans must end at the target, and NONE requires an exact failed search. This pilot exposes only development synthetic data and performs no model API calls or protected-data access.

The exploratory comparison samples 64 configurations without replacement and 160 distinct initial states per configuration, with horizons uniformly drawn from 4 through 7. Each configuration has 96 candidate states and 64 development readout states. Both splits are class-balanced by oracle labels, with eight positive and eight negative examples selected for the readout and each training arm. Seventeen worlds cannot satisfy this requirement and remain in the rejection receipt; all their oracle results were checked. This is an eligibility-conditioned balanced development analysis, not an estimate of natural prevalence, and the readout labels were used for stratification.

Each qualifying world gets three independent fits of the same 13-coordinate perceptron, zero initialization, eight passes through 16 examples (128 update opportunities). The factory prioritizes candidates for which four deterministic approximate solver proxies have correctness nearest two of four. Uniform chooses random examples within each class; uniform-sham repeats that choice with a separate seed. All arms use the same readout. No claim of matched total compute: the factory additionally spends 18,048 proxy evaluations. The four proxies are not independent Bernoulli attempts; TF-01's exact Bernoulli screening law does not apply to this proxy ranker. The comparison tests within-world reachability classification, not cross-world transfer, plan generation, or policy learning with RL.

## Observations

- 10,240 sampled state-horizon search crosschecks, with every reference answer verified; 4 local pytest tests passed.
- 47/64 qualifying configurations, 17 rejected. All 64 configurations have recorded outcomes or rejection counts. Total per-arm scored readout cells: 752, grouped into 47 worlds.
- Factory 555/752 = 73.80%; uniform 557/752 = 74.07%; uniform-sham 567/752 = 75.40%. Difference factory minus uniform = -2/752 (-0.266 pp); 15 wins, 10 ties, 22 losses at world level. This is a negative point estimate, not equivalence.
- Factory/uniform overlap: 480/752 selected examples. Of the 4,512 qualified candidate states, 2,865 passed all four proxy solvers; 601 passed exactly two. Hardness ranking leaves substantial ties.
- The complete deterministic recipe reconstructs every sampled case and every chosen example from fixed seeds. Receipt contains all paired world counts and rejected-world label counts, not individual prediction bits.

## Resolution preflight

The primary contrast is paired accuracy difference at equal 16 labeled examples and 128 update opportunities per world. Proposed scientific minimum 5 pp, hypothetical target 10 pp; readout resolution 1/16 = 6.25 pp. There is one planned primary comparison. The 47 world-level uniform-vs-uniform-sham effects calibrate the exploratory null; largest absolute observed sham is 50 pp. The required 95/95 sham tolerance bound is unavailable. The proposed 128-world confirmation plan is hypothetical and would require a larger world space, which currently contains just 96 tuples. World independence has not been established; all data are development and the readout is unsealed.

The exact EvalMath preflight source at commit 8305f5128dd623db6cc0e5e89da03f5be390683a, Git blob 0ff062f76f5534d9f18425f986ae3e750397f50c, ran locally with strict exit 2. It reports REDESIGN_OR_PILOT_ONLY, five failing gates (unsealed readout, independence unverified, sham quantile uncalibrated, observed effect below variation floor, underpowered confirmation). The normal planning calculation of 143 worlds for 80% power is conditional on the hypothetical target and incomplete sham floor, not a valid allocation recommendation. No mechanism claim, p-value, or generalization claim.

## Reproduce

From repo root, Python 3.11+ and pytest:

    PYTHONPATH=. python -m pytest -q tests/test_tf03_task_factory.py
    PYTHONPATH=. python research/tf03_task_factory/pilot.py
    python /path/to/pinned/EvalMath/skills/evalmath-mechinterp-power/scripts/preflight.py --pilot research/tf03_task_factory/preflight_input.json --out /tmp/tf03-preflight.json --strict

Expected strict exit is 2. Local execution used Python 3.13, standard library only for pilot, 5.34 s wall time; direct git network access unavailable in the container, publication via GitHub connector. Hosted replay is separately checked.

## Next work order: TF-04

Use a much larger compositional family of world dynamics, ensure both labels exist within each world (or register stratified estimands with explicit rejection/coverage), and compare the proxy-disagreement ranker with a cheap stratified uniform policy plus a selection policy based on observed learning progress. Increase per-world readout size; record exact per-case outcomes and selector costs. Start with fresh development seeds, independently generated world groups, and matched training seeds/budgets. Fit selection only on development. Calibrate at least 59 independent sham worlds for the nonparametric 95/95 bound and run pinned EvalMath before authorizing any confirmation. The 5 pp floor is provisional and must be prospectively registered. Preserve all prior seals. DataGoblin and Inkling model execution remain unrun; no new training or paid inference authorized by this report.
