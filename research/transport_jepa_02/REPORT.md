# TRANSPORT-JEPA-02: learned mixer, positive smoke signal below gate

**Development verdict:** `TARGET_BELOW_EFFECT_FLOOR`; pilot observation `PILOT_EFFECT_BELOW_FLOOR`; statistical gate `BLOCKED`. No confirmation authorized. The registered 800-step run was interrupted by the container timeout. The predeclared architecture and endpoints were retained in a uniformly shortened 200-step smoke (see DEVIATION.md). No scores from the aborted run entered this report.

## Design and provenance

Motivation: [360-JEPA](https://deepcybo-physai.github.io/360-JEPA/) and TRANSPORT-JEPA-01. Replace explicit routing with an 8,641-parameter recurrent learned mixer consuming incoming transition-table tokens, flattened latent state and learned receiver positions. Each of eight nodes has one or two outgoing edges; branching and merging can occur. Four transition steps, cut at two, exact Boolean reachable-set correctness after two further transitions. No explicit graph aggregation in the learned model; exact graph solver is a structural ceiling. Task loss is dense per-step binary supervision on both views. Auxiliary arms use EMA latent alignment or deranged correspondence, with equal architecture, batch, number of training updates and seed-matched samples. Exact compute cost is not measured.

Three fitted seeds (11, 23, 37), three arms, 64 independent development prefix roots (820001+), eight suffixes per root; 64 separate structural calibration roots (830001+). Independent evaluation unit is the prefix root conditional on these fixed fitted models. Root-level means average 24 seed-continuation observations. 32,256 binary exact-set outcomes and the corresponding bit accuracy diagnostics are archived. No confirmation data generated or opened. Runtime Python 3.13.5, PyTorch 2.10.0+cpu, deterministic algorithms, single thread.

## Outcomes

| Arm | Native | Correct | Wrong | Independent | Norm-matched wrong | Norm-matched independent | Zero |
|---|---:|---:|---:|---:|---:|---:|---:|
| Task | 10.87% | 10.81% | 11.20% | 11.26% | 11.20% | 11.39% | 5.53% |
| Aligned | 28.58% | 29.82% | 11.72% | 12.30% | 11.59% | 13.35% | 7.29% |
| Shuffled | 20.38% | 20.96% | 9.70% | 11.00% | 9.57% | 10.94% | 7.10% |
| Exact structural ceiling | 100% | 100% | 11.13% | 15.23% | NA | NA | 0% |

Registered primary aligned minus task correct-transplant: +19.01 pp. Shuffled minus task: +10.16 pp. Descriptive aligned minus shuffled: +8.85 pp. Native accuracy improvement aligned minus task: +17.71 pp; thus incremental improvement in correct transfer relative to native improvement is only +1.30 pp. The data do not identify a distinct improvement in transportability beyond ordinary learning. Correct minus wrong in the aligned arm is +18.10 pp; correct and wrong are the same donor state under different permutations, preserving its norm. Independent and norm-matched controls also reduce accuracy. Exact solver wrong/independent rates are nonzero because reachable sets can coincide or merge.

| Seed | Task correct | Aligned correct | Shuffled correct |
|---|---:|---:|---:|
| 11 | 9.77% | 60.55% | 39.26% |
| 23 | 13.48% | 17.97% | 15.04% |
| 37 | 9.18% | 10.94% | 8.59% |

The average benefit is dominated by seed 11. The aligned-minus-task direction is positive in each fit, but the other two have much smaller effects. Generalization over training seeds is unresolved.

| Arm | Alignment MSE | Node variance | MSE / variance | Effective rank |
|---|---:|---:|---:|---:|
| Task | .003898 | .183295 | .021267 | 1.2562 |
| Aligned | .008102 | .061563 | .131600 | 1.1321 |
| Shuffled | .007979 | .028845 | .276623 | 1.1562 |

The task-only arm achieves the smallest raw and normalized alignment error while performing poorly. Aligned has 2.13 times shuffled node variance and lower normalized error than shuffled. Neither metric serves as a standalone certificate of useful latent correspondence.

## Registered gates

- Scientific minimum +10 pp; planned target +15 pp; measurement granularity 1/24 = 4.17 pp.
- Matched training sham root-wise maximum absolute effect is 37.5 pp, the 64th order statistic for the 95% quantile tolerance bound at 95% confidence, conditional on independent root draws and fixed fits. Coverage under continuous iid sampling is 1-.95^64 = 96.25%. Primary +19.01 pp falls below this floor.
- Task native and correct headroom pass; task native minus zero is +5.34 pp, below the 10 pp competence gate. Aligned node variance passes the declared anti-collapse floor.
- One planned primary comparison; other comparisons descriptive. EvalMath preflight exact source blob `bc45006d675378ab963aae42dd3270939e25e150` verified locally before execution. `--strict --report` exit 2, `TARGET_BELOW_EFFECT_FLOOR`, 128-root planning resolvable effect 40.02 pp, no finite required sample at the specified target. Reasons: heldout_unsealed, target_below_mechanistic_variation_floor, pilot_effect_not_above_mechanistic_variation_floor, confirmation_underpowered. FSI-01 confirmation not executed. No population or mechanistic confirmation claimed.

## Reproduction and tests

From this directory:

```
python pilot.py --checks-only
python verify_receipt.py
python pilot.py --steps 200 --out replay.json
sha256sum replay.json
```

Seven assertion statements passed on sampled graph transport cases and the two 64-root oracle panels. All nine 200-step fits completed. Archive integrity and registered summary arithmetic pass `verify_receipt.py`. Full receipt SHA-256 `b94f3417a4cf8e8b266efde342b410e1f8ca3f3819e5e7f22541812f716ed08a`. Base64-gzip archive is lossless; decode with `base64 -d smoke.json.gz.b64 | gzip -dc > smoke.json`. Full training replay not performed in this runtime. A replay on another host may differ numerically. Use the EvalMath preflight script with the verified blob above and `--pilot smoke.preflight.json --out gate.json --strict --report` to reproduce the blocked gate (exit 2 expected).

## Next development decision

Preserve the smoke as a learning-speed signal. No GPU scaling or confirmation under this gate. First establish task competence using a fresh development panel and a compute-bounded full-budget learning curve, checkpoint each seed/arm, and separate seed variance from root variance. A prospective transport-specific endpoint should compare correct-minus-deranged or correct-minus-native across aligned and shuffled objectives at comparable native task accuracy. Freeze matching rules before scoring, keep exact solver ceiling, equal-norm and independent-donor controls, and calibrate the sham floor anew. Avoid selecting a seed or tuning on the 64 scored roots. The larger model, Basil/BPD, Fourier and Theta lanes remain untested.
