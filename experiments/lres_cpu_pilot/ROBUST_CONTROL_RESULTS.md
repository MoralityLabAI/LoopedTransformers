# LRES-06 / 06B: robust recurrent control and initialization factorial

2026-11-30. CPU-only synthetic graph-state proxy. This does not establish native transformer or Inkling repair. **Robustness gate failed.**

## Reproduction

From repository root:
```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiments/lres_cpu_pilot/robust_control.py --roots 8 --opt-steps 12 --out robust_control_receipts.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiments/lres_cpu_pilot/init_factorial.py --roots 4 --opt-steps 12 --out init_factorial_receipts.json
```

PyTorch 2.10.0+cpu, NumPy 2.3.5. Single-threaded deterministic algorithms. LRES-06 roots 1100000..1170000; LRES-06B roots 1300000..1330000. Each root: 1024 train, 256 fit, 128 validation, 512 test maps. All clean LRES-06 cores attain 100% at depth 4. Train 160 steps and freeze core. Fit 12 Adam updates, 24 maps per group, three groups per step, identical sampled indices across matched arms. Adaptive and random-basis arms start at the same effective identity update. Coefficients and adaptive effective coefficients clipped to +/-4 during optimization/application respectively. Loss per map = .35 mean + .45 endpoint + .20 worst-pass Brier; compare uniform mean, maximum group mean and empirical upper-quartile CVaR, with .002 coefficient-square regularization. Validation selection includes initialization and checkpoints at steps 6 and 12. Select by minimum group score (.4 late macro + .4 endpoint + .2 survival), then mean score, then negative aggregate Brier. Scalar grid chosen on same validation groups.

Calibration groups: LRES-05 interior mixtures, normalized squared uniform range shift, and independently drawn dominant-component corner mixtures. Persistent corner uses a constant dominant component per episode but varying mixture strengths; absent from calibration. Original nominal and rotated schedules also held out. All test regimes use separate mixture draws on shared held-out maps. The repair accesses graph edges, so exact symbolic pushforward is directly available and computationally cheaper than learned repair. Symbolic baseline uses no learned core, no target labels during inference.

## LRES-06 results

Entries: late-macro exact accuracy / endpoint accuracy / complete path survival (%), equal weight per root.

| Arm | Interior | Range shift | Corner | Nominal | Phase shift | Persistent corner |
|---|---|---|---|---|---|---|
| Damaged / fixed | 11.42/30.93/0 | 15.07/30.88/0 | 22.01/27.88/0 | 12.26/31.01/0 | 15.13/30.91/0 | 32.70/41.99/31.86 |
| Teacher ridge | 21.37/24.73/0 | 20.17/22.97/0 | 16.34/21.02/0 | 20.41/23.63/0 | 27.19/27.37/0 | 8.06/14.43/0 |
| Uniform adaptive / selected | 12.20/30.93/0 | 14.94/30.88/0 | 21.18/28.49/0 | 13.26/31.01/0 | 16.08/30.91/0 | 30.32/40.65/28.20 |
| Worst, CVaR, static worst, random worst | same as damaged | same | same | same | same | same |
| Symbolic | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 |

Fixed alpha=1 on eight roots; uniform selected in all eight (ties favor listed order). Seven roots retain identity even in uniform arm; one root drives all differences. Persistent corner selected endpoint -1.34 pp and survival -3.66 pp. Worst and CVaR keep initial coefficients on all roots. No gain over best fixed across every regime.

## Stability, recovery and actual CPU budget

For 24 test maps and passes 5,8,12,16, probe a feasible simplex direction toward random one-hot state, measure ||Jv||/||v|| via autograd JVP and one-sided finite secant at epsilon=.001. Report mean of root-wise percentiles, not operator norm, spectral radius or a contraction certificate; clipping kinks use framework derivative convention. On interior mixtures damaged JVP median/p95 .344/.529, selected .331/.523. Range shift .435/.849 vs .425/.817; persistent corner .293/.887 vs .332/.857. Symbolic JVP 1/1 on sampled directions. Small local amplification can coexist with incorrect states. Interior mean projected displacement alignment damaged -.028, selected -.025, teacher .107, symbolic 1.0.

At pass 8 force incorrect random one-hot; target used only by evaluation to ensure wrong state. Subsequent first correct state hit by pass 16: interior damaged 38.5%, selected 37.7%, symbolic 14.5%; selected censored mean steps to hit 8.086 (assign 9 to non-hit) vs damaged 8.026. Recovery from arbitrary state is different from clean trajectory correctness; symbolic follows wrong start unless paths merge.

Actual process-time budget 40 ms per arm per root: cycle through 64-map batches, count only complete in-budget batches; repeated maps measure throughput, not independent observations. Mean correct endpoints per budget: interior damaged 271.75, fixed 222.88, selected 109.88, symbolic 14432. Range shift 285.50,230.25,107.50,15224. Persistent corner 379.75,312.88,147.38,14432. Timing is machine-specific and includes Python orchestration; no latency guarantee. Identity-based adaptive arms still compute dictionary, explaining overhead. Training 2.549 CPU s, fit 26.433 s, full test rollout 11.544 s; excludes diagnostic probe and timed-budget overhead. Intermediate tool transport interruption occurred after six roots had checkpointed; remaining two resumed with same seed/configuration.

## LRES-06B (exploratory factorial on fresh roots)

To separate initialization and training mixture exposure, compare interior-only (three independent interior draws) vs broad three-group exposure with uniform objective, each with identity or same interior teacher-ridge initialization. Same broad validation groups and 12 optimizer updates. Additional broad ridge worst/CVaR arms. No randomized basis arm in this factorial. Distinct root range; post-hoc exploratory design, not locked confirmation.

| Arm | Interior | Range shift | Corner | Nominal | Phase shift | Persistent corner |
|---|---|---|---|---|---|---|
| Damaged | 12.06/32.03/0 | 16.17/32.37/0 | 21.67/27.44/0 | 18.98/32.03/0 | 23.04/31.98/0 | 34.46/45.12/33.50 |
| Interior identity | 16.85/32.03/0 | 16.25/32.13/0 | 16.26/31.01/0 | 25.10/32.03/0 | 28.45/32.03/0 | 30.11/44.24/24.80 |
| Interior ridge | 44.33/49.90/5.76 | 26.37/28.66/0 | 18.11/27.44/0 | 52.06/43.85/9.67 | 48.05/43.16/9.67 | 24.26/36.43/3.37 |
| Broad identity | same as damaged | same | same | same | same | same |
| Broad ridge | 38.97/37.01/1.03 | 29.00/31.30/.20 | 22.05/26.61/0 | 42.60/40.77/0 | 43.55/42.82/0 | 12.58/21.39/0 |
| Broad ridge worst | 28.96/32.18/.05 | 22.40/31.98/.05 | 18.97/28.61/0 | 29.96/32.03/0 | 29.46/32.03/0 | 14.93/24.56/0 |
| Broad ridge CVaR | 32.06/31.25/0 | 25.04/29.49/0 | 19.45/26.76/0 | 36.28/30.13/0 | 37.35/30.37/0 | 16.08/23.97/0 |
| Selected | 38.57/37.11/4.05 | 24.58/31.49/.15 | 19.12/30.62/0 | 53.40/49.37/9.67 | 54.93/49.46/9.67 | 18.20/26.86/3.37 |

Validation chooses interior identity once, broad ridge twice, interior ridge once. Selected vs damaged endpoint: +5.08 pp interior, -.88 range, +3.17 corner, +17.33 nominal, +17.48 phase, -18.26 persistent corner. No confidence claim from four roots. Training 1.163 CPU s, fitting 13.190 s, test rollout 5.031 s. With LRES-06, 12 total fits. Raw local receipt SHA256: 06 b88c93ee6db7906244a095c8864c4ccd9bd15878ddb03f3cffc11f93b54a27d7; 06B 3dd0c74d73159b116ea0e03ddbd990c0877d0edbdd6411b7bfe664de79ef86e4.

## Decision

End this explicit-graph fault-repair proxy as an architecture promotion gate. It is dominated by the available exact symbolic transition; learned repairs are fragile, slower and do not preserve path correctness. Next LRES-07 should move to a genuinely hidden-state representation: freeze a competent recurrent model, restrict repair to native intermediate block outputs, construct observable progress labels from verifier traces, and fit a calibration-only accept/abstain gate. Include clean-model damage controls, fixed/no-op and matched-budget baselines, independent locked roots, and a direct probe of whether the repair can distinguish aliased latent states. No deployment or native Inkling claim until a hidden-state gate succeeds. Full repository CI not run.
