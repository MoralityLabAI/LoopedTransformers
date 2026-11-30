# LRES-07: hidden-state residual repair
2026-11-30. Positive matched-pass synthetic latent-state qualification; equal-CPU and authorization gates remain incomplete. No transformer, Inkling or actual BPD attribution claim.

## Reproduce
```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiments/lres_cpu_pilot/hidden.py --roots 8 --steps 400 --seed-base 1800000 --out hidden_receipts.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiments/lres_cpu_pilot/audit.py --source hidden_receipts.json --out audit_receipts.json
```
PyTorch 2.10.0+cpu, deterministic single thread. The smoke seed 1700000 is excluded; eight primary seeds 1800000..1870000. Each root gets disjoint full initial-state/16-operation tapes (4096 train, 512 fit, 256 validation, 1024 test); prefixes and individual transitions may repeat. Task: two binary registers, eight operations (toggle either register, swap, set either register to 0 or 1, identity). Exact verifier generates labels. Core receives an operation embedding at each pass, but has no symbolic transition feature. Train a 24-dimensional GRU plus two-layer residual MLP with supervised readout at passes 0..8 for 400 AdamW steps, batch 96, lr .008. All roots attain 100% clean accuracy at pass 8 and pass 16 and 100% complete path survival on validation and test. This is a small learned recurrent transducer, not a transformer or a native reasoning benchmark. A symbolic interpreter of the task is trivial, though the repair cannot access it at inference.

Faults injected only at passes 9..16, into both observed block outputs, never expose unfaulted proposal to repair. For clean proposal x and current state h: z=(1-lag)x+lag*h; z=(1-r)z+r*zR with a root-specific random orthogonal R; attenuate every third channel by (1-erasure). Per episode/pass independent strengths. Fit regimes clean; lag U(.4,.8); rotation U(.35,.85); mixed lag U(.15,.5), rotation U(.15,.65). Held-out severe lag U(.75,.95) overlaps the upper .75-.8 segment of calibration, extends far beyond it; unseen erase U(.5,.95). Fit and test share a root-specific rotation matrix except in the audit.

Fit signed coefficients by ridge (.002 normalized Gram), clip +/-3. Dictionary columns are q-h, g-h, previous g-h, previous q-h, q-g, g-previous g, q-previous q, h. Width eight, algebraic rank <=5, and at most four independent columns on the unmodified fit trajectory (h=previous q). Fit targets use clean teacher latent states at the correct time on fit tapes. Control: same width with q-h and seven fixed orthonormal random directions (width matched, actual rank not matched); scalar q-h; shuffled fit target rows. Gate is a ridge regression on 17 standardized features (two readout probability vectors, activation norms, cosine similarities, candidate displacement norm and confidence maxima), with intercept and .05 regularization. Target is local exact correctness of repair minus baseline on always-repaired calibration trajectories. Evaluation labels used only to score interventions, never to select test actions. Validation chooses a threshold from [-.2,-.1,-.05,0,.025,.05,.1,.2,1e6], requiring <=1 pp clean late and endpoint degradation and maximizing sum of late and endpoint accuracy across three damaging regimes; ties favor higher threshold. Fixed scalar grid 0,.5,.75,1,1.25,1.5,2,2.5,3 under same validation criterion. All arms use 16 core calls. Core frozen; no neural optimization for repair.

## Primary results (equal-weight root means)
Endpoint exact accuracy %, plus separate complete path survival below.
| Arm | Clean | Lag | Rotation | Mixed | Severe lag | Unseen erase |
|---|---:|---:|---:|---:|---:|---:|
| damaged | 100 | 51.37 | 52.64 | 73.28 | 28.44 | 99.55 |
| best fixed | 99.94 | 57.06 | 48.74 | 73.06 | 30.90 | 98.91 |
| scalar gated | 100 | 51.46 | 52.66 | 73.47 | 28.45 | 99.56 |
| random gated | 100 | 51.64 | 53.42 | 74.16 | 28.54 | 99.60 |
| shuffled gated | 100 | 51.14 | 52.64 | 73.41 | 28.38 | 99.54 |
| native always | 99.89 | 71.01 | 57.43 | 79.31 | 47.75 | 99.83 |
| native gated | 99.96 | 70.94 | 57.42 | 79.35 | 47.53 | 99.83 |

Native gated vs damaged endpoint differences, pp: lag +19.57, root-bootstrap percentile CI [18.35,20.48]; rotation +4.79 [3.32,6.41]; mixed +6.07 [3.65,8.68]; severe lag +19.09 [16.44,21.48]. 10000 root resamples seed 7, unadjusted exploratory intervals. Positive endpoint difference vs damaged AND best fixed on all 8 roots in all four damaging regimes. Late macro damaged -> gated: lag 47.07 -> 65.57, rotation 58.87 -> 63.59, mixed 77.54 -> 82.87, severe lag 30.46 -> 42.28. Full path survival over passes 9..16: lag 1.92 -> 16.71, rotation 10.18 -> 14.59, mixed 32.64 -> 44.89, severe lag .20 -> 1.05, clean 100 -> 99.96. This is meaningful but far from reliable full-path execution. Severe lag gate accepts 98.54% of proposals, and locally helps 9.33% of all pass states while harming 6.60%. Other accept rates: clean 89.80%, lag 95.70%, rotation 94.38%, mixed 93.12%, erase 87.33%. The gate adds little vs always applying the learned coefficients, and its thresholds are mostly negative, so this is not strong authorization. Clean held-out damage <1 pp at endpoint on every root; clean full path damage also <1 pp. Erasure weak positive control because baseline is already near ceiling.

Alias proxy: nearest opposite (strictly helpful versus strictly harmful) gate-feature distance on always-repaired test trajectories; standardized by fit scale, at most first 512 of each class. Mean root-wise median distances: lag 1.528, rotation 1.156, mixed 1.139, severe lag .950. Mean fraction of sampled points with nearest opposite distance <1: 17.18%, 37.58%, 42.38%, 55.35% respectively. These are feature-collision diagnostics, not exact latent indistinguishability proofs or classifier Bayes-error bounds. Gate feature selection is compressed and may itself discard relevant information. Training 10.855 CPU s, fit 14.749 s, full evaluation rollout 7.986 s excluding alias probes; evaluation includes diagnostic scoring overhead, not latency.

## Post-hoc ablations and timing (same eight roots, reconstructed weights)
Rerun fits with smaller dictionaries: rescale [q-h,h]; current adds g-h; history adds previous g-h and previous q-h; minimal includes both. Same ridge and threshold criteria; reduced dictionaries have different coefficient regularization geometry, so width alone does not explain differences. Add independently generated unseen rotation matrix on test tapes. No new independent model roots in audit.

| Arm | Lag | Rotation | Mixed | Severe lag | New rotation |
|---|---:|---:|---:|---:|---:|
| damaged | 51.37 | 52.64 | 73.28 | 28.44 | 49.93 |
| rescale gated | 57.95 | 52.21 | 73.56 | 32.85 | 49.37 |
| current gated | 68.42 | 55.63 | 78.27 | 45.80 | 52.84 |
| history gated | 62.82 | 54.24 | 75.16 | 46.63 | 50.89 |
| minimal gated | 70.06 | 56.73 | 78.76 | 51.31 | 53.09 |
| native gated | 70.94 | 57.42 | 79.35 | 47.53 | 54.05 |

All reduced gates achieve 100% clean endpoint and full survival. The new rotation matrix is wholly absent from fitting; native gated +4.13 pp vs damaged, all eight roots positive. Current intermediate block provides much of gain; history adds some. Minimal repair better severe-lag endpoint but post-hoc, do not promote based on test selection.

Equal process-time budget 40 ms, cyclic batches of 128, only completed batches within budget counted, repeated examples measure throughput not independent sample count. Inference-only path excludes diagnostic readouts and clean teacher; gate still computes its required features. Timing includes batch construction, fault simulator and final scoring; fixed arm order and one measurement per cell, machine-specific exploratory comparison.

| Arm | Lag | Rotation | Mixed | Severe lag | New rotation |
|---|---:|---:|---:|---:|---:|
| damaged | 944.88 | 950.00 | 1256.62 | 495.75 | 870.00 |
| best fixed | 959.25 | 839.38 | 1219.50 | 516.50 | 811.12 |
| native always | 1007.50 | 803.38 | 1087.50 | 636.00 | 748.00 |
| native gated | 644.12 | 501.50 | 699.00 | 408.75 | 499.88 |
| current gated | 689.75 | 548.50 | 775.88 | 424.62 | 522.25 |

Ungated intervention increases correct endpoints per CPU budget in both lag regimes; no broad equal-budget improvement. Audit training 10.639 CPU s, fit 12.777 s, test rollouts 7.799 s, excluding timed probes. Total 8 primary and 8 reconstructed fits plus excluded smoke. Local receipt SHA256 hidden e9dca0ae68e29d722032932ccacd3feedac60b3a190b6c83f2700cdb44b5c0c8; audit d5ba791bc5726459c291372c9f030dd895ce8f765d518516b3e41de7dab5054c.

## Decision / LRES-08
Partial success: evidence that frozen native recurrent block directions repair artificial latent faults with modest supervision and near-zero clean damage. Stop treating the always-accepting gate as established safety. Next, preregister a tied two-block transformer core on procedural tasks, use actual loop-depth extrapolation failures rather than injected faults as primary endpoint. Start with five independent directions and fused ungated linear mixing, matched actual rank and CPU budget, clean-depth preservation, and independent locked task families and roots. Include verification of action-conditional progress, gate trained on genuinely deployed mixed-policy trajectories and a no-op fallback; require demonstrated gain over always-repair in damage/benefit tradeoff. Compare task-level readout improvement and full path survival, activation Jacobians, calibration score reliability and inference-time savings. Test native weights only after that gate. Full repository CI and real Inkling checkpoint validation not performed.
