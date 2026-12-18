# RFW-05: protected recurrent writes and address localization

**Status:** development grid complete; known-key retention demonstrated; engineering collateral gate FAIL; EvalMath BLOCKED. Parent RFW-04H: 5e2d3d7119a712697781a6cb24a91d4a07535ab3. All experiments CPU only, Python 3.13.5, PyTorch 2.10.0+cpu. No sealed data, GPU or NPU, actual Theta, or production Muon.

## Exact capacity result

For protected columns P of rank r in d dimensions, Q=I-PP^+, active keys K and A=QK. A legal increment D satisfies DP=0 iff D=DQ, so (W+D)P=WP. Legal increments have dimension m(d-r); their achievable active responses have dimension m rank(A). A requested residual E is attainable iff E=EA^+A. The unregularized least-squares floor is ||E(I-A^+A)||_F^2. For independent isotropic Gaussian E with b columns, expected relative squared error is 1-rank(A)/b by rotational symmetry. For positive lambda, regularized solution is E(A^T A+lambda I)^(-1)A^T. It annihilates P. The implementation uses lambda=.1 plus a radial cap (not generally the exact constrained optimum), and a projected finite Newton-Schulz polar diagnostic. Full rank explicitly yields a zero projector. These are analytical results, not Lean verification.

448 FP64 synthetic records, 64 independent matrix worlds, d=12, m=16, b=4:

| Protected rank | Free | Uncapped minimum relative error | Capped ridge | Projected polar |
|---:|---:|---:|---:|---:|
|0|12|0|.0297|.1393|
|1|11|0|.0426|.1431|
|3|9|0|.0923|.1700|
|6|6|0|.2227|.2722|
|9|3|.2503|.4511|.4789|
|11|1|.7407|.7714|.7783|
|12|0|1|1|1|

## Main pilot

Nine ~10k writers, three fixed fits 19/29/39, 192 AdamW steps, batch 16. Delta, ridge, retention ridge. 64 fresh exposed dictionary roots (83000..83063), 16 episodes per fit/root, 291,840 main rows and 12,288 release rows. Four reserved addresses excluded from ordinary suffix packets; the target is one of those four. Initial decoder-margin edit uses true target, protected rho=10 geometry, and common per-fit dose calibrated on separate control-writer roots. Same initial edit per arm. Plain, postprojection, constrained ridge, half projection, projected polar, norm-matched plain, wrong-key and two random rank-one shams. The matched arms use each hard-ridge trajectory's per-loop norm, separately for edited and unedited paths; this can exceed their natural cap and is a diagnostic, not a deployment policy. Generator differs from RFW-04; comparisons to prior percentages are not matched.

Strict flip = same-policy original prediction correct and edited prediction desired, unconditional denominator. Within-policy gross edit loss counts previously correct unrelated bindings lost; policy-only loss compares protected unedited against ordinary unedited; total gross loss compares protected edited against ordinary unedited. Denominator all unrelated written bindings.

| Retention writer | H1 flip | H3 | H6 | H12 | H24 | H3 edit loss | H3 total loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| Plain ridge |67.71|39.91|21.52|9.86|3.74|3.14|3.14|
| Norm-matched plain |66.15|37.73|20.31|9.08|3.09|3.01|3.34|
| Half projection |82.45|70.38|54.46|36.00|19.04|3.46|4.31|
| Constrained ridge |86.72|86.72|86.72|86.72|86.72|3.95|6.98|
| Postprojected ridge |86.72|86.72|86.72|86.72|86.72|4.11|7.36|
| Projected polar |86.72|86.72|86.72|86.72|86.72|4.17|9.61|

Percentages. All hard projection arms preserve the initial strict-flip count through 24 packets; maximum edited target-read drift 2.003e-5. They preserve errors too. H3 constrained ridge +44.0755 pp over strongest per-root matched rank-one sham, positive in 64/64 roots; +48.9909 pp over norm-matched plain. Joint no-loss 49.93% versus plain 25.91%. Within-policy losses 3.85/3.96/4.06%; total losses 7.05/6.79/7.09% across fits, both over 2%. Policy-only loss 5.45% aggregate. Other-key accuracy 67.51% versus plain 69.66%. Control writer hard ridge H3 flip 85.32%, edit loss 2.88%, total loss 6.20%. Delta H3 38.87% flip, 1.99% loss. No fit-population inference.

Release: issue identical overwrite at packet 13, external flag lifts projection for one packet then re-locks. Retention writer new-class hit 85.32% released vs 0.85% locked; control 98.11% vs 1.46%. Rates unchanged at H24. Locked-read drift during overwrite <=1.43e-6; after relock <=2.87e-6. Unconditional new-class hits; locked hits may preexist. This is external control, not cryptographic authorization. Suffix does not require semantic use of the protected target; evidence concerns storage, not computation transport.

## Statistical gate

Unit: dictionary root averaged over three fixed fits, 48 paired cases per root. Scientific floor .10, target .30, 4 comparisons planning, 128 prospective roots. Engineering gate hard-ridge vs norm-matched plain >=.05 and within-policy AND total loss <=.02 each fit. Thresholds written before inspection of full summaries, exposed development only. Strict EvalMath preflight exits 2: TARGET_BELOW_EFFECT_FLOOR, PILOT_SIGNAL_ABOVE_FLOOR, BLOCKED. 95/95 sham envelope .333333 > target .30. Pilot .440755, SD .118039, estimated resolvable effect .368173 at 128. Engineering FAIL and no confirmation authorized. Root counts and exact gates under receipts/.

## Secondary localization and soft strength

Separate exposed roots 84000..84063, 24,576 audited rows, frozen retention writers. Explicit noisy designation t+Gaussian noise (sigma .12 first six coordinates, .55 last six) among four candidate addresses sorted by address ID. Learn diagonal precision on separate training roots (128 steps); compare cosine and known-variance oracle. Learn one soft strength per fit on separate roots (128 steps), original+desired CE plus 8x KL to ordinary unedited unrelated logits. Alphas .809/.779/.794. Initial edit still uses the oracle key, hence localization addresses protection only. No autonomous priority selection or Theta integration.

| H3 arm | Correct localization | Flip | Total loss |
|---|---:|---:|---:|
| Plain | oracle |40.89%|2.99%|
| True-key hard postprojection |oracle|86.95%|7.16%|
| Fixed half |oracle|71.78%|4.25%|
| Learned soft true key |oracle|85.12%|5.76%|
| Cosine hard |88.57%|82.29%|7.08%|
| Learned precision hard |99.28%|86.91%|7.16%|
| Known precision hard |99.41%|86.85%|7.16%|
| Learned precision + soft |99.28%|85.09%|5.75%|

Sorted candidate order replaces an initial unsorted exploratory run before aggregate inspection, avoiding positional leakage. 22,912 completed superseded rows have zero endpoint mismatches on corresponding canonical prefixes; preserved separately. Soft protection does not clear the loss ceiling.

## Replay

From experiments/rfw05, siblings rfw04/gym.py and rfw02/gym.py required. CPU, one Torch thread per process.

    python gym.py --test-only
    python gym.py --smoke --out smoke
    python report.py --run smoke
    python gym.py --out combined
    python report.py --run combined
    python /path/to/EvalMath/skills/evalmath-mechinterp-power/scripts/preflight.py --pilot combined/pilot.json --strict --report --out combined/evalmath_gate.json
    python adaptive.py --parent combined --out adaptive19 --fit 19
    python adaptive.py --parent combined --out adaptive29 --fit 29
    python adaptive.py --parent combined --out adaptive39 --fit 39
    python adaptive_report.py --run .

EvalMath pinned source blob bc45006d675378ab963aae42dd3270939e25e150. Local fit19 process stopped after its complete fit; 29/39 ran separately. Duplicate fit29 prefix 29,520 main and 1,312 release rows matched byte-for-byte; canonical merge counts each fit once. Invariant tests, smoke audit (760 main +32 release), full paired audit and secondary audit PASS. No cross-host byte parity or full repository CI claim. See ARCHIVE.md for raw archive provenance.

## Next experiment

Projection-aware training, address-aware sidecar and learned key geometry at equal byte budgets; maintain hard protection as storage ceiling. Train on downstream programs that consume the protected binding. Compare matched wrong-key shams and all-address gross damage. Calibrate new shams and keep confirmation closed until collateral and scientific gates pass. CPU first.
