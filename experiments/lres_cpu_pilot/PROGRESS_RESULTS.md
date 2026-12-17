# LRES-03B/C: exact progress and signed update qualification
2026-11-30. Exploratory CPU-only proxy, following the failed competence gate in LRES-01–03. Neither experiment is a native transformer, FP-Solve or LoopRes replication.

## Reproduce
```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiments/lres_cpu_pilot/progress.py --seeds 8 --steps 160 --out progress_receipts.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiments/lres_cpu_pilot/overrelax.py --seeds 8 --steps 160 --out overrelax_receipts.json
```
PyTorch 2.10.0+cpu; NumPy. Eight roots, each with 1024 train, 384 calibration and 512 test maps, balanced across random chains and trees with distractor branches. Distinct edge maps across partitions and 17 distinct visited nodes per sample asserted. Graph adjacency pushforward is provided explicitly to the same learned pointwise MLP; this strong inductive bias differs substantially from the earlier dense recurrent MLP. Exact intermediate labels train four passes. All test arms are frozen-core, equal 16 core calls (stop computes and discards). CPU timing is logged, not strictly time-matched. At each depth the target is the exact state after that many transitions. Exact graph traversal would achieve 100%; one-hop and return-start heuristics score zero at depth four and beyond by construction. Root is statistical unit. No independent locked replication, native weight run, Jacobian probe or full repository CI yet.

## LRES-03B
Calibration-only regression against exact next-state labels from passes 5–8: scalar alpha in [0,1], pooled simplex fit and four phase-specific simplex fits, plus within-family shuffled targets. Test uses open-loop trajectories, with phase weights repeated after eight. Baseline trained-depth and depth16 accuracy 100% on all eight roots, so competence passes but headroom is zero. Strongest fixed arm selected on calibration is plain on every root. Total core training CPU 2.468 s, excluding calibration/evaluation.

| Arm | d16 accuracy (%) | mean Brier loss d5–16 |
|---|---:|---:|
| plain | 100 | 0.0000001 |
| stop4 | 0 | 1.9993874 |
| damp025 | 0 | 1.1217221 |
| damp05 | 100 | 0.4042816 |
| damp075 | 100 | 0.1032243 |
| near_identity | 100 | 0.0012174 |
| progress_alpha | 100 | 0.0000001 |
| progress_pool | 100 | 0.0000001 |
| progress_phase | 100 | 0.0000001 |
| shuffled_phase | 0 | 1.2114490 |

All true-label fits choose alpha=1 and simplex [1,0,0,0]. Shuffled phase weights approach uniform. Late-pass shuffled accuracy 5.2083%. A 35% lag injected from the first pass retains 100% accuracy but raises Brier to 0.1854704; simplex fitting again chooses identity and cannot undo the lag.

## LRES-03C (post-hoc extension)
The following profiles are injected after pass four; profile pairs are (old-state weight, extra-edge weight). The remaining weight is on the model proposal. Fit signed alpha in [0,4] against exact one-step calibration states; apply to free-running test states, clip negative mass and renormalize. Compare pooled/phase fits, fixed grid selected solely on calibration, shuffled labels, stop and convex clipping. Fixed grid includes 4.0 and selects lexicographically by late accuracy then lower Brier. This is a known artificial fault, not an observed native model failure. Reruns same roots and training; additional training CPU 2.334 s.

| Fault | Damaged | Signed phase | Best fixed | Shuffled phase |
|---|---:|---:|---:|---:|
| lag60 | 2.155% | 100% | 100% | 97.439% |
| phase_lag | 10.577% | 100% | 100% | 97.439% |
| mixed_direction | 14.268% | 10.984% | 14.895% | 17.832% |

Metric: exact accuracy macro over passes 5–16 and equally sized roots. Pure lag signed coefficients approximate analytical inverse: constant 2.500365; phase [1.333528,2.857560,4,1.666910]. Fixed alpha 4 on every pure-lag root also solves the fault via projection. Signed phase vs damaged root-bootstrap percentile intervals (10,000 draws, seed 174): lag60 +97.85 pp [97.71,97.99]; phase lag +89.42 pp [89.13,89.77]; mixed direction -3.28 pp [-6.72,-0.89]. Mixed-direction signed phase underperforms best fixed on all eight roots, -3.91 pp [-7.16,-1.68]. No evidence of a gain beyond strongest fixed comparator. Shuffled signed calibration is itself a strong control under pure lag because extrapolation can be useful irrespective of target pairing.

## Algebra and next gate
For a desired displacement d and faulty displacement u, an unconstrained scalar minimizes squared error at alpha=(u dot d)/(u dot u) for nonzero u. Residual squared error is ||d||^2-(u dot d)^2/||u||^2. The result concerns the unprojected update; clipping and renormalization can change the reachable set. When u=(1-lag)d, the analytical inverse is 1/(1-lag). In a multidirectional defect a scalar cannot in general reconstruct d before projection. LRES-04 should measure rank-r displacement dictionaries on actual recurrent block features, with held-out exact progress or verifier signals; compare scalar, fixed, shuffled, rank-matched random and ridge directions, and verify damage/benefit on unseen maps or native roots with matched compute. A useful control is a vector repair that is known to span the injected two-direction defect. Use independent new roots before interpreting exploratory findings as confirmation. Do not promote to Baby Goblin training from these ceiling-limited results.
