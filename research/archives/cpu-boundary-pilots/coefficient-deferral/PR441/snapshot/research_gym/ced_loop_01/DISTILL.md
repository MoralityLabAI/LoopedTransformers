# CED-LOOP-06: budget-conditioned selector distillation

CPU-only development pilot. Reproduce from repo root with NumPy (local version 2.3.5), assertions enabled, one BLAS thread:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python research_gym/ced_loop_01/distill.py --out runs/ced06
```

This uses the CED-LOOP-05 graph generator, disjoint train/validation/evaluation root ranges starting 600000/620000/640000, and four family-specific roots per seed. There are 128 training worlds, 32 validation worlds, and 128 evaluation worlds. Train/validation behavior trajectories use round, random, and uncertainty selectors at budgets 40, 80, 120. The teacher is full-width at budget 120. For each group, labels are the local reduction in a fixed equally weighted sum of truth-state MSE and teacher-terminal-state MSE, divided by four. This is a one-step supervised proxy, not end-to-end RL or a trained recurrent backbone.

The learner is a fitted quadratic ridge regressor over 11 normalized features (78 coefficients including intercept; penalty 10). It is deliberately smaller than the proposed MLP. A second fit zeros remaining budget, budget and width features. Age bonus 0.10 and the ridge penalty are provisional choices. Inference uses current and previously observed state features only, with no truth labels or teacher candidate evaluations. Same width schedule across all sparse arms; full-width has the same modeled cost. Controller time is measured separately, included in rollout CPU time, and not charged as a modeled expert call.

## Training receipt

| Split | Worlds | Candidate labels/probes | Teacher expert calls |
|---|---:|---:|---:|
| Train | 128 | 125952 | 12288 |
| Validation | 32 | 31488 | 3072 |

Train data generation 0.911 CPU seconds, validation generation 0.195 s. Two ridge fits 0.207 and 0.151 CPU seconds (excluding export; machine-specific).

Constant train-mean predictor validation MSE 0.003478335; budget-conditioned 0.001612978; budget-agnostic 0.001647131. Candidate examples are nested in roots, not independent evidence units.

## Evaluation

3456 arm/world/budget records. Exact solution counts, denominator 128.

| Arm | @40 | @80 | @120 |
|---|---:|---:|---:|
| full | 65 | 78 | 101 |
| rank | 9 | 38 | 46 |
| random | 47 | 66 | 84 |
| round | 64 | 78 | 105 |
| age | 65 | 76 | 102 |
| learned | 62 | 70 | 87 |
| learned_age | 65 | 78 | 105 |
| shuffled_age | 64 | 74 | 102 |
| agnostic_age | 65 | 78 | 103 |

Primary contrast learned_age vs age at budget 80: three wins, one loss, +1.5625 percentage points, below provisional five-point scientific floor. Round robin vs learned_age: three wins and three losses each. Learned_age vs shuffled_age: six wins, two losses. Learned_age vs agnostic_age: identical binary outcomes at budget 80. Budget conditioning improves the prediction fit modestly; the incremental task utility remains unresolved. At budget 80, all sparse arms spend 52 expert calls and 14 passes; full spends 64 calls and eight passes. Mean CPU time full 243.1 us, round 248.9 us, age 253.4 us, learned_age 798.8 us. Mean selector time learned_age 646.2 us versus round 114.0 us. This is measured rollout duration, not a matched-deadline experiment. Do not equate modeled call savings with actual speedup.

## Evidence gate and next steps

PILOT_ONLY. Independent unit family-specific graph root; 128 evaluation units and a single fit per model arm; 24 planned arm comparisons across budgets. No matched-sham variation floor, power or sealed confirmation, and no neural checkpoint evaluation. Results do not establish equivalence or a causal improvement. Do not pool with earlier development campaigns. Preserve simple fair scheduling as a strong baseline; reserve neural-policy training for a measurable target beyond coverage. Test a lower-overhead fused selector and profile on real packed expert execution once the single-visit checkpoint parity gate passes.

Export includes supervision.npz (feature matrices, targets, root IDs, train/val split), selector.npz (normalization and fitted coefficients), raw receipt.json, and summary. These are synthetic numerical supervision records, not pretraining text or native Inkling expert traces. Export in session archive and reproducible locally, not committed binary artifacts.

- distill.py blob 5571e51f12dbda1bf63377c61aa198c69a9fbceb; SHA256 6fa8b5f41ec2bc49bd614f2d1f430450aaec677689d63bb604842fad1f16a5ea
- value.py generator SHA256 923bb0c2378db444e4e6a8212133cdaa0dc3882ceef59dc9a4d36a61a6b73fd0
- supervision.npz SHA256 2c6db441be5eb2bb79075426ca22a5a109888c2bd037f2dc72c879b74be11d69
- selector.npz SHA256 de9f02f8f36df962d183caad47fa3f5836bb06c97146951cd720200df86e7533
- receipt.json SHA256 90f0c56a24f7866284493a4037726cc0e730854d830f99292fdd27d5f62382ca
- manifest SHA256 6c9abf97213363b352ce1bae356e8d4fad265273f5174884906265348e4d8cae

CI and live checkpoint qualification remain outstanding.
