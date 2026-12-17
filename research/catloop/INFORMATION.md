# CATLOOP-15: information dose and sample efficiency

See [pre-run protocol](INFORMATION_PROTOCOL.md), frozen in 1ee9de20ec074645ab8555af6283b376e4ef140a. Six fixed teachers, two fresh paired student seeds per teacher, 120 CPU fits. All active arms use 1,152 terminal labels and 1,152 strict-prefix auxiliary labels, weight 0.5. The primary readout is length 32–48 terminal accuracy at 96 updates. Full-word custody excludes all previous teacher and transfer banks within teacher, plus the other student corpus. Calibration is independent of training and readout words. Shared grammar and six teacher clusters keep this developmental.

| Target | Empirical I(Z;B given A), bits | Hidden agreement | Long accuracy | Long semantic | Mean marginal goal decrease |
|---|---:|---:|---:|---:|---:|
| terminal | — | — | 89.89% | 67.97% | 0.0000e+0 |
| visible | 0.0000 | 56.70% | 89.50% | 70.23% | -1.6944e-4 |
| clean | 0.8981 | 99.99% | 98.91% | 97.22% | -1.6114e-4 |
| flip10 | 0.4727 | 90.22% | 97.31% | 92.97% | 1.6098e-4 |
| flip25 | 0.1640 | 74.95% | 94.36% | 83.46% | -9.4513e-5 |
| flip40 | 0.0271 | 60.00% | 91.54% | 74.70% | -2.7344e-4 |
| flip50 | 0.0015 | 50.42% | 89.63% | 69.36% | -1.9713e-4 |
| inverted | 0.8981 | 0.01% | 99.65% | 99.13% | -1.1506e-4 |
| random_null | 0.4625 | 63.96% | 91.88% | 76.48% | -7.2864e-5 |
| shuffled | 0.0010 | 56.38% | 90.02% | 68.79% | -2.0623e-4 |

Primary mean paired contrast: 9.288 pp. Teacher-cluster means (pp): 8.333, 8.073, 9.375, 8.333, 13.021, 8.594. No prospective power or calibrated sham floor. The clean and inverted channels have exactly equal empirical MI by construction. Flipped labels are nested with independent per-prefix uniform draws; realized flip rates and full contingency tables retained. Plug-in conditional MI is descriptive over the training rows, not a population estimate or intrinsic mechanism proof.

At five prespecified steps compare the actual Adam update against a terminal-only counterfactual from the same moment state. Record auxiliary/goal gradient cosine and norm on recurrent parameters, the predicted marginal decrease and independently measured calibration loss decrease. Calibration observations do not influence the fitted model. The auxiliary head is not used in the primary or head+swap semantic score. Report all arms and negative effects. No compute parity claim for diagnostics versus ordinary training; instrumentation is applied to all arms.

Input pins: LoopedTransformers faeaec306c05a2fd5bd9cbb1abc5daab86c50bf4; BPD 40ddac122c44e782351a624908219bce198d0f71. Reproduce with `node research/catloop/information.mjs research/catloop/quotient_summary.json /path/to/BPD/mechinterp/bpd/experiments/catloop_invariant/direct_readout_summary.json > information.json`. Compact receipt preserves target contingency tables, paired outcomes and gradient diagnostics; full replay includes weights. Zero API calls, no native models.
