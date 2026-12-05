# CATLOOP-11: counterexample-guided prefix acquisition

This development study extends CATLOOP-10's ten-logit affine recurrent model and exact finite-word reachability method. The restricted grammar has five operations (neutral add, neutral multiply, transpose, opaque add, opaque multiply); its exact bit tracks whether the outermost normalized operator is transpose. Model inference uses quantized affine transitions. The architecture encodes a known two-state sufficient statistic and does not establish transfer to a transformer.

Eight independently seeded training/readout bank and initialization pairs share 64 warmup updates. During the following 192 updates, every arm uses eight identical background examples and eight challenge words. Each word contributes one terminal label. The counterexample arm examines its own quantized model by exact rational reachability through length 32; it takes the two extremal words (one per oracle bit) at the first failing depth and the next three depths, shifting the window back if needed at the upper boundary. If no failure exists the final four depths supply worst-margin words. The yoked random control receives the same lengths and target bits but samples its own words. Hard mining scores eight matched random candidates per slot using its own floating loss; fixed balanced acquisition cycles through lengths without using the certificate. All arms use identical SGD and learning rate. Exact acquisition sweeps, random rejection draws, selected token counts, and distinct challenge words are recorded; oracle/candidate effort differs, so compute equality is not claimed. The two yoked comparisons consume exactly the same selected training tokens as the witness arm.

The primary endpoint is final certified contiguous depth through 64, counterexample versus yoked random. This finite public domain is used adaptively; the certificate is exact arithmetic evidence for the quantized fitted transitions, not an independent statistical confirmation. Separately generated balanced uniform words of lengths 8–16, 18–28 and 48–64 give descriptive readouts, unopened by the acquisition policies. The eight seed/corpus pairs are developmental, without a prospective power study or calibrated sham envelope. The reachability implementation checks every fitted certificate against enumeration through depth four and replays first-failure witnesses.

## Executed result

| Policy | Mean certified depth | Per-seed depths | Ordinary | Longer | Stress |
|---|---:|---|---:|---:|---:|
| fixed_balanced | 2.125 | 3, 3, 3, 1, 2, 1, 3, 1 | 96.58% | 97.27% | 96.73% |
| yoked_random | 1.625 | 2, 3, 1, 1, 1, 1, 3, 1 | 95.61% | 96.44% | 96.04% |
| yoked_hard_mining | 37.375 | 39, 35, 37, 36, 40, 36, 38, 38 | 100.00% | 100.00% | 100.00% |
| counterexample | 64.000 | 64, 64, 64, 64, 64, 64, 64, 64 | 100.00% | 100.00% | 100.00% |

Primary paired depth deltas: 62, 61, 63, 63, 63, 63, 61, 63. All arms consume 4,096 selected labels (including warmup); no teacher preceding-state inputs. Warmup mean certified depth 1.000. Gradient finite-difference max discrepancy 7.6802e-12. Every result includes quantized parameters, exact first-failure witness, sampled outcomes and depth trace. The experiment is CPU-only, no dependencies beyond Node and no model calls. Run `node research/catloop/counterexample.mjs > counterexample.json` for the complete receipt. No promotion claim.

## Post-hoc extension beyond the original cap

After the frozen CATLOOP-11 run reached depth 64 for all eight witness models, the exact integer extrema algorithm was run without further training through a cap of 512. The first failing word (if any) is retained and independently replayed against the exact oracle. This is an additional finite-domain audit, not part of the original acquisition comparison and not an infinite-depth claim.

| Seed | Certified depth | First failure |
|---:|---:|---:|
| 211 | 98 | 99 |
| 223 | 159 | 160 |
| 239 | 81 | 82 |
| 251 | 113 | 114 |
| 263 | 96 | 97 |
| 277 | 73 | 74 |
| 293 | 86 | 87 |
| 307 | 105 | 106 |

Reproduce: `node research/catloop/counterexample_extended.mjs`. The audit does not modify weights, sample a new training set, or use a model API.
