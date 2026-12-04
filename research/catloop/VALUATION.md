# CATLOOP-17: amortized temporal valuation

[Pre-run protocol](VALUATION_PROTOCOL.md) frozen at 2119815c9d14252eb594a240a32eb9d5d24b6d28. Retrospective LOTO on the exposed CATLOOP-16 atlas. Reproduces all warmups, gradients, H1/H4 calibration metrics, and adds observed MI counts and one-step successor semantic accuracy on calibration words. Six teacher folds, separate pulse and sustained models; no held-out teacher H32 labels in fit or scaling. Group-centered standardized ridge penalty 10. Group-constant start/initial features cancel by construction in the centered linear model, so they cannot drive interactions. No tuned hyperparameters or confirmation claim.

Primary full H4 ridge minus H16 regret: 0.004902 nats; descriptive margin 0.005. Teacher differences: 0.017054, 0.001308, -0.016289, 0.002206, 0.000000, 0.025134.

| Mode | Policy | Regret (nats) | Selected gain (nats) | Accuracy | Concordance |
|---|---|---:|---:|---:|---:|
| pulse | fixed_clean | 0.002461 | 0.000875 | 86.85% | 49.07% |
| pulse | fixed_inverted | 0.002600 | 0.000736 | 86.91% | 47.45% |
| pulse | train_target_mean | 0.002977 | 0.000359 | 86.83% | 42.36% |
| pulse | mi_only | 0.002461 | 0.000875 | 86.85% | 47.41% |
| pulse | dot | 0.003161 | 0.000175 | 86.94% | 49.63% |
| pulse | adam | 0.003056 | 0.000280 | 86.94% | 46.30% |
| pulse | h1 | 0.003064 | 0.000271 | 86.94% | 43.80% |
| pulse | h4 | 0.003138 | 0.000198 | 86.91% | 46.71% |
| pulse | h16 | 0.001905 | 0.001430 | 86.94% | 64.95% |
| pulse | ridge_cheap | 0.003519 | -0.000184 | 86.78% | 43.66% |
| pulse | ridge_h4_no_mi | 0.002762 | 0.000574 | 86.83% | 52.04% |
| pulse | ridge_full | 0.003258 | 0.000078 | 86.83% | 47.45% |
| sustained | fixed_clean | 0.013227 | 0.020627 | 87.96% | 60.83% |
| sustained | fixed_inverted | 0.017126 | 0.016728 | 88.06% | 52.92% |
| sustained | train_target_mean | 0.017594 | 0.016260 | 87.87% | 66.67% |
| sustained | mi_only | 0.013227 | 0.020627 | 87.96% | 68.75% |
| sustained | dot | 0.019540 | 0.014314 | 87.59% | 56.46% |
| sustained | adam | 0.019669 | 0.014185 | 87.76% | 53.13% |
| sustained | h1 | 0.020262 | 0.013593 | 87.72% | 53.12% |
| sustained | h4 | 0.015500 | 0.018354 | 87.93% | 59.17% |
| sustained | h16 | 0.008089 | 0.025765 | 88.48% | 65.00% |
| sustained | ridge_cheap | 0.015427 | 0.018427 | 87.83% | 66.25% |
| sustained | ridge_h4_no_mi | 0.015072 | 0.018782 | 87.89% | 58.33% |
| sustained | ridge_full | 0.012991 | 0.020863 | 88.00% | 65.83% |

## Work ledger

Per-decision sustained online counterfactual estimates count all candidate probes and terminal calibration branch, then continue selected cached state to H32. The full ridge implementation charges extra gradient checks and six successor probes per calibration word. Teacher labels shared across targets. Fixed and prior target controls cost a single 32-update continuation. Common end-of-run evaluation is excluded from online costs but included in the historical atlas. These are operation counts, not benchmarked wall time.

| Method | Updates | Gradient batches | Train forward visits | Goal-gradient forward visits | Teacher forward visits | Calibration forward visits |
|---|---:|---:|---:|---:|---:|---:|
| fixed | 32.0 | 32.0 | 3462.3 | 0.0 | 1918.0 | 0.0 |
| mi | 32.0 | 32.0 | 3462.3 | 0.0 | 1918.0 | 0.0 |
| dot | 32.0 | 52.0 | 5082.9 | 19281.3 | 1918.0 | 0.0 |
| cheap | 32.0 | 52.0 | 5082.9 | 19281.3 | 1918.0 | 3952.3 |
| h4 | 52.0 | 52.0 | 5629.3 | 0.0 | 1918.0 | 23713.5 |
| h16 | 112.0 | 112.0 | 12146.2 | 0.0 | 1918.0 | 23713.5 |
| ridge | 52.0 | 72.0 | 7250.0 | 19281.3 | 1918.0 | 58291.3 |

Actual measurement replay: `{"updates":1824,"gradientBatches":2304,"trainForward":236421,"trainReverse":236421,"goalGradientForward":462750,"goalGradientReverse":462750,"teacherForward":68972,"calibrationForward":2485770,"testForward":0,"adamProposals":2064}`. Historical CATLOOP-16 full atlas: `{"updates":9216,"gradientBatches":9696,"trainForward":1036033,"trainReverse":1036033,"goalGradientForward":462750,"goalGradientReverse":462750,"teacherForward":68972,"calibrationForward":4268430,"testForward":8499150,"adamProposals":9456}`. Ridge fit arithmetic upper bound across all 36 fits: 1921920 scalar operations (coarse, excludes parsing and score arithmetic). Generated candidate words including prior regeneration: 282245. Native timing, memory and transfer unmeasured. Full atlas acquisition cost is not a free resource. No break-even is established if cheaper forecasts are inferior or their extra gradient/calibration cost is not convertible to update cost.

Reproduce: `node research/catloop/valuation.mjs research/catloop/quotient_summary.json /path/to/BPD/mechinterp/bpd/experiments/catloop_invariant/direct_readout_summary.json research/catloop/horizon_summary.json > valuation.json`. Source pins: teachers faeaec306c05a2fd5bd9cbb1abc5daab86c50bf4; BPD 40ddac122c44e782351a624908219bce198d0f71; CATLOOP-16 c82c7dae13ffc9efb272c5a56fa0f0c7c64282ee.
