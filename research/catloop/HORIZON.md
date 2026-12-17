# CATLOOP-16: temporal value of auxiliary supervision

[Pre-run protocol](HORIZON_PROTOCOL.md) frozen at 25afe24012ffc35e1e5ee34a3e4134aaa50e555e. Twelve student units within six fixed teacher clusters, two terminal-only fork states, 264 continuation fits. Exact same weights, Adam moments, optimizer time and batches at each fork; the first pulse and sustained update are checked identical. No model calls. Public development only.

Primary mean paired gain (start24, sustained clean vs sustained flip50, H32): 1.389 pp. Cluster means (pp): 1.302, 0.521, 4.427, 0.260, 1.562, 0.260. The descriptive 5pp threshold is not a statistical confirmation gate.

| Start | Mode | Target | H | Long accuracy | Accuracy gain vs terminal | Goal CE decrease vs terminal |
|---:|---|---|---:|---:|---:|---:|
| 24 | baseline | terminal | 1 | 76.26% | 0.00 pp | 0.000000 |
| 24 | baseline | terminal | 4 | 77.00% | 0.00 pp | 0.000000 |
| 24 | baseline | terminal | 16 | 80.56% | 0.00 pp | 0.000000 |
| 24 | baseline | terminal | 32 | 83.90% | 0.00 pp | 0.000000 |
| 24 | pulse | clean | 1 | 76.22% | -0.04 pp | -0.000001 |
| 24 | pulse | clean | 4 | 77.08% | 0.09 pp | -0.000021 |
| 24 | pulse | clean | 16 | 80.47% | -0.09 pp | -0.000074 |
| 24 | pulse | clean | 32 | 83.85% | -0.04 pp | 0.001285 |
| 24 | pulse | flip50 | 1 | 76.22% | -0.04 pp | -0.000094 |
| 24 | pulse | flip50 | 4 | 77.00% | 0.00 pp | -0.000337 |
| 24 | pulse | flip50 | 16 | 80.34% | -0.22 pp | -0.000466 |
| 24 | pulse | flip50 | 32 | 83.98% | 0.09 pp | 0.001316 |
| 24 | sustained | clean | 1 | 76.22% | -0.04 pp | -0.000001 |
| 24 | sustained | clean | 4 | 77.21% | 0.22 pp | -0.000058 |
| 24 | sustained | clean | 16 | 80.34% | -0.22 pp | 0.001206 |
| 24 | sustained | clean | 32 | 85.29% | 1.39 pp | 0.014973 |
| 24 | sustained | flip50 | 1 | 76.22% | -0.04 pp | -0.000094 |
| 24 | sustained | flip50 | 4 | 77.00% | 0.00 pp | -0.000396 |
| 24 | sustained | flip50 | 16 | 80.16% | -0.39 pp | -0.002269 |
| 24 | sustained | flip50 | 32 | 83.90% | 0.00 pp | 0.002800 |
| 64 | baseline | terminal | 1 | 86.02% | 0.00 pp | 0.000000 |
| 64 | baseline | terminal | 4 | 85.33% | 0.00 pp | 0.000000 |
| 64 | baseline | terminal | 16 | 87.93% | 0.00 pp | 0.000000 |
| 64 | baseline | terminal | 32 | 89.71% | 0.00 pp | 0.000000 |
| 64 | pulse | clean | 1 | 85.98% | -0.04 pp | -0.000003 |
| 64 | pulse | clean | 4 | 85.50% | 0.17 pp | 0.000006 |
| 64 | pulse | clean | 16 | 87.93% | 0.00 pp | 0.000210 |
| 64 | pulse | clean | 32 | 89.84% | 0.13 pp | 0.000464 |
| 64 | pulse | flip50 | 1 | 85.98% | -0.04 pp | -0.000042 |
| 64 | pulse | flip50 | 4 | 85.33% | 0.00 pp | -0.000175 |
| 64 | pulse | flip50 | 16 | 87.89% | -0.04 pp | 0.000575 |
| 64 | pulse | flip50 | 32 | 89.67% | -0.04 pp | 0.000248 |
| 64 | sustained | clean | 1 | 85.98% | -0.04 pp | -0.000003 |
| 64 | sustained | clean | 4 | 85.55% | 0.22 pp | 0.000216 |
| 64 | sustained | clean | 16 | 87.93% | 0.00 pp | 0.003213 |
| 64 | sustained | clean | 32 | 90.63% | 0.91 pp | 0.026282 |
| 64 | sustained | flip50 | 1 | 85.98% | -0.04 pp | -0.000042 |
| 64 | sustained | flip50 | 4 | 85.33% | 0.00 pp | -0.000331 |
| 64 | sustained | flip50 | 16 | 87.98% | 0.04 pp | -0.000732 |
| 64 | sustained | flip50 | 32 | 89.58% | -0.13 pp | -0.002666 |

## Forecast diagnostics

Pairwise concordance compares a candidate's initial gradient dot, incremental Adam displacement, or short calibration rollout with its realized H32 independent readout CE gain. Prediction ties count half; actual ties omitted. Mean regret is CE of the calibration-selected candidate minus hindsight best among the same five candidates. Neither is a sealed evaluation. Short rollout forecasts incur actual branch-training cost. Results separate pulse and sustained; at H32 they consume 12 and 384 auxiliary labels respectively.

| Start | Mode | Forecast | Concordance | Regret (nats) | Selected gain (nats) |
|---:|---|---|---:|---:|---:|
| 24 | pulse | dot | 43.33% | 0.005525 | -0.001183 |
| 24 | pulse | adam | 37.50% | 0.004879 | -0.000537 |
| 24 | pulse | h1 | 36.67% | 0.004879 | -0.000537 |
| 24 | pulse | h4 | 42.50% | 0.005137 | -0.000794 |
| 24 | pulse | h16 | 55.83% | 0.003306 | 0.001036 |
| 24 | sustained | dot | 58.33% | 0.024419 | 0.005961 |
| 24 | sustained | adam | 52.50% | 0.024769 | 0.005612 |
| 24 | sustained | h1 | 51.67% | 0.024769 | 0.005612 |
| 24 | sustained | h4 | 57.50% | 0.018211 | 0.012170 |
| 24 | sustained | h16 | 63.33% | 0.009849 | 0.020531 |
| 64 | pulse | dot | 55.93% | 0.000797 | 0.001532 |
| 64 | pulse | adam | 55.09% | 0.001233 | 0.001096 |
| 64 | pulse | h1 | 50.93% | 0.001249 | 0.001080 |
| 64 | pulse | h4 | 50.93% | 0.001139 | 0.001189 |
| 64 | pulse | h16 | 74.07% | 0.000505 | 0.001824 |
| 64 | sustained | dot | 54.58% | 0.014661 | 0.022667 |
| 64 | sustained | adam | 53.75% | 0.014570 | 0.022758 |
| 64 | sustained | h1 | 54.58% | 0.015755 | 0.021573 |
| 64 | sustained | h4 | 60.83% | 0.012790 | 0.024538 |
| 64 | sustained | h16 | 66.67% | 0.006329 | 0.030999 |

Pinned teachers faeaec306c05a2fd5bd9cbb1abc5daab86c50bf4; BPD probes 40ddac122c44e782351a624908219bce198d0f71. Reproduce `node research/catloop/horizon.mjs research/catloop/quotient_summary.json /path/to/BPD/mechinterp/bpd/experiments/catloop_invariant/direct_readout_summary.json > horizon.json`. Compact receipt keeps all test bits, calibration metrics, candidate forecasts, training budgets, paired and clustered results. CI full output retains calibration bits too. All target variants and negative results preserved.
