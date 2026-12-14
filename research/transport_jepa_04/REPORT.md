# TRANSPORT-JEPA-04: objective tournament

**Development verdict: large shared auxiliary-training signal; geometric correspondence offers little incremental fixed-budget gain in this tournament.** The registered primary B minus A is +52.64 pp. The cross-root EMA comparison E minus A is +51.32 pp. Four paired fit seeds cannot calibrate the competing-control variation floor. EvalMath `CALIBRATE_SHAMS`, `BLOCKED`, strict exit 2. No confirmation or GPU allocation authorized.

## Fixed design and results

Protocol frozen before run. TJ02 learned recurrent Mixer, 8,641 parameters; 300 updates x batch 64; paired fit seeds 201-204; two independent development panels, each 64 roots x eight continuations. Every arm receives supervised task losses on both original and relabeled views. The model emits latent states directly; there is no separate learned JEPA predictor. The exact-set endpoint requires all eight Boolean node outputs to agree with the oracle. One primary comparison; the rest descriptive. All 32 fits completed, 192 checkpoint records, 196,608 binary exact-set outcomes across both panels. The scoring panel is shared across fits; independent unit for this optimizer/learning contrast is paired fit seed conditional on the panel, not the individual examples.

| Arm | Objective and optimizer | Native @100 | @200 | @300 | 50% threshold hits | Capped grid updates | Train seconds/fit |
|---|---|---:|---:|---:|---:|---:|---:|
| A | Task AdamW | 6.64% | 7.23% | 38.18% | 2/4 | 300.0 | 2.370 |
| B | Same-view EMA AdamW | 8.89% | 47.80% | 90.82% | 4/4 | 237.5 | 2.927 |
| C | Aligned cross-view EMA AdamW | 8.74% | 42.87% | 91.02% | 4/4 | 237.5 | 2.853 |
| D | Deranged same-root EMA AdamW | 8.25% | 44.63% | 85.35% | 4/4 | 237.5 | 2.915 |
| E | Cross-root EMA AdamW | 8.30% | 41.26% | 89.50% | 4/4 | 237.5 | 2.957 |
| F | Initial gradient-matched activation L2 AdamW | 7.18% | 23.68% | 80.52% | 3/4 | 262.5 | 2.477 |
| G | Task Muon hybrid | 0.00% | 6.59% | 10.74% | 0/4 | 300.0 | 2.692 |
| H | Same-view EMA Muon hybrid | 0.00% | 8.30% | 12.11% | 0/4 | 300.0 | 3.146 |

Threshold uses calibration panel and first 50-update checkpoint with >=50% accuracy, with misses capped at 300 and event flags retained. Native learning curves use separate development scoring panel. All four EMA AdamW arms share identical first threshold checkpoint sequence [200,300,250,200]. The baseline two misses make its mean capped updates 300; do not interpret this as fully observed time to competence. Reported training seconds are single-thread CPU measured forward/backward/optimizer times excluding evaluation, diagnostic extra gradient passes and initial L2 calibration; includes data sampling. B costs 23.5% more per 300 updates than A; actual FLOPs unmatched. Total measured training time 89.35 seconds. Timings are descriptive and order/platform dependent.

## Primary and competing mechanisms

| Fit seed | A | B | E | B-A | E-A |
|---|---:|---:|---:|---:|---:|
| 201 | 8.79% | 98.05% | 96.09% | +89.26 pp | +87.30 pp |
| 202 | 0.00% | 71.68% | 73.63% | +71.68 pp | +73.63 pp |
| 203 | 83.79% | 95.12% | 90.63% | +11.33 pp | +6.84 pp |
| 204 | 60.16% | 98.44% | 97.66% | +38.28 pp | +37.50 pp |

B-A mean +52.6367 pp; E-A mean +51.3184 pp; C-B +0.1953 pp; B-E +1.3184 pp; F-A +42.3340 pp. B exceeds A in all four fits. Conditional exact two-sided paired sign-flip p=.125 (exchangeability required). Cross-root EMA deliberately rolls targets across independently sampled batch examples after alignment; it still carries batch/distribution information and constitutes a competing auxiliary mechanism, not a zero-effect intervention. These results undermine the need for correct correspondence for this learning-speed effect. Neither a unique EMA mechanism nor equivalence among auxiliary objectives is established. L2 coefficient calibrated once by matching initial aligned-EMA gradient norm, 0.0302-0.0849 across seeds; no subsequent norm or compute matching.

Same-view auxiliary gradient starts at exactly zero in every seed because EMA teacher is initialized identically to student; subsequent lag produces the training signal. At update 300, mean auxiliary/task gradient norm ratio B 1.557, C 1.486, D .795, E 1.260, F .538, H .492; mean task-aux cosine B +.120, C +.156, D -.508, E -.667, F -.456, H -.226. Final scoring-panel node variance A .1822, B .1854, C .1812, D .0841, E .0872, F .2796, G .0723, H .0423. Mean effective rank B 1.087, E 1.052; high accuracy can coexist with low node rank and large negative gradient cosine. All diagnostics are observational and cannot identify a causal mediator. No state-transplant endpoint in this learning-only study.

Muon applies only to the two mixing weight matrices, `match_rms_adamw`, lr .003, wd .01; other parameters use AdamW. H-G +1.367 pp; descriptive optimizer interaction (H-G)-(B-A) -51.270 pp. This single fixed recipe is poor at 300 updates, and the comparison cannot establish general Muon incompatibility. No LR tuning, optimizer-state audit or numerical-update matching was done.

## Statistical gate

Primary floor +10 pp, target +20 pp, four paired fit units, one comparison, resolution 1/512 per fit. Mean effect .52637, sample sigma .34719, largest observed absolute competing-control effect .87305. The 95th-percentile sham tolerance bound at 95% confidence is undefined at n=4 (max coverage 18.55%). The planner reports `PILOT_SIGNAL_ABOVE_FLOOR` relative to the declared scientific floor, not a calibrated competing-control bound; `CALIBRATE_SHAMS`, `BLOCKED`. Reasons: heldout_unsealed, sham_quantile_uncalibrated, too_few_pilot_worlds, confirmation_underpowered. Conditional normal planning gives 95 fits for target .20 vs .10 floor; this is provisional, since the sham floor is unknown. No FSI binary bridge applied: the primary unit is a paired fit-level aggregate, not independent case-level Bernoulli trials. No external confirmatory result claimed.

## Reproduction and next gate

Python 3.13.5, PyTorch 2.10.0+cpu, one CPU thread, deterministic algorithms. From this directory with TJ02 adjacent:

```
python pilot.py --checks-only
python pilot.py
python verify_receipt.py
python replay_selected.py
# Fetch EvalMath preflight.py at verified blob bc45006d675378ab963aae42dd3270939e25e150.
python preflight.py --pilot preflight.json --out gate.json --report --strict
```

13 assertion statements passed. Independent verifier reconstructs all exact binary accuracies, threshold events, primary and competing effects; 3 selected seed-201 fits B/F/H replayed exactly across all six checkpoints excluding timing. Full training replay outstanding. Source oracle and prior Mixer unchanged, verified blob 692f6694233b1de1f20eda1475c210bc83bc436f. Archived receipt SHA-256 `3cb9fb42b68a7fbaa4a9c42ac41f5a4e073a899a23509fe9baa869b62238da0f`; reconstruct with `base64 -d receipt.json.gz.b64 | gzip -dc > receipt.json`. Keep preflight input and gate alongside the original receipts; no GPU use and no confirmation panel opened. Model weights not retained.

TJ05: isolate the common optimization effect. On new development fit seeds, compare same-view EMA lag schedules against stop-gradient current self (zero gradient control), frozen initial teacher, cross-root EMA and initial-gradient-matched activation L2; preserve A and B reference arms. Preregister the temporal-lag contrast, independent fit unit and 50-update censoring rule; add separate per-fit panel sampling or explicitly condition on a new shared panel. Use at least 59 independent sham-fit units if seeking a distribution-free 95/95 maximum tolerance bound. First run a bounded LR/update-norm diagnosis for Muon with same paired examples on separate development seeds; freeze any selected recipe before a new comparison. Do not scale the previous correspondence-specific transport contrast or open confirmation data until the redesigned instrument and calibrated effect pass review.
