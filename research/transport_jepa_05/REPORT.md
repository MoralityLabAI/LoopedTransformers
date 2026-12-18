# TRANSPORT-JEPA-05: frozen targets and calibrated Muon

Development-only, primary B-F = -1.171875 pp; EvalMath NO_POSITIVE_PILOT_SIGNAL, BLOCKED, strict exit 2. Frozen initial teacher obtains 97.20% versus 96.03% for EMA .02. The calibrated Muon hybrid reaches 99.80% task-only and 99.93% with EMA.

## Design and results

Frozen PROTOCOL.md; unchanged TJ02 8,641-parameter mixer. Six fresh paired fit seeds, ten arms, 300 updates, 60 completed fits, 360 checkpoints. Independent calibration/scoring panels for each fit, 64 prefix roots x eight continuations per panel. Same data and initialization within each paired seed. Fit is the independent unit (n=6); 368,640 scored binary exact-set outcomes are not independent fit repetitions.

| Objective | @100 | @150 | @200 | @300 | 50% threshold hits | Capped grid updates |
|---|---:|---:|---:|---:|---:|---:|
| Task AdamW A | 4.20% | 5.70% | 6.93% | 43.88% | 3/6 | 291.7 |
| Detached current self Z | 4.20% | 5.70% | 6.93% | 43.88% | 3/6 | 291.7 |
| EMA .02 B | 6.93% | 9.47% | 49.71% | 96.03% | 6/6 | 225.0 |
| Frozen initial teacher F | 6.77% | 7.49% | 58.69% | 97.20% | 6/6 | 225.0 |
| Fast EMA .2 R | 6.80% | 9.21% | 20.93% | 93.33% | 6/6 | 266.7 |
| Slow EMA .002 S | 6.90% | 8.04% | 56.93% | 96.88% | 6/6 | 225.0 |
| Cross-root EMA E | 6.51% | 7.00% | 39.52% | 91.99% | 6/6 | 225.0 |
| Initial-gradient-matched L2 L | 6.80% | 9.47% | 34.31% | 95.38% | 6/6 | 241.7 |
| Calibrated Muon task M | 9.99% | 46.32% | 91.93% | 99.80% | 6/6 | 175.0 |
| Calibrated Muon + EMA H | 15.36% | 82.88% | 95.31% | 99.93% | 6/6 | 150.0 |

B-A +52.15 pp; F-A +53.32 pp. A and Z model hashes, calibration/scoring panels match exactly at all 36 paired checkpoints. All logged Z auxiliary gradients are zero. Frozen teacher sees current inputs and is not a static per-coordinate target. L2 matches only initial gradient norm. Mean final student/teacher parameter RMS B .01270, F .09242, R .00139, S .06948. F final mean task/aux cosine -.727. These are descriptive geometry diagnostics, not causal mediators.

Muon proposal calibration uses four fresh seeds, 50 AdamW updates, shadow optimizer states fed identical current weights and gradients, with 40 observations across two matrices and five timepoints. AdamW shadow equals actual AdamW matrix weights exactly at every observed checkpoint. Median decay-subtracted Muon/AdamW update RMS .23207146, range .0960-6.8422, mean cosine .265707. Frozen LR multiplier 4.30901755 gives .0129270526621 for the two Muon matrices. Local matching on AdamW trajectories does not guarantee realized matching on live Muon trajectories. H-M at 150 updates +36.56 pp; final +.13 pp. Grid threshold time is 150 vs 175 updates. Mean measured training seconds at capped threshold H 1.425 vs M 1.421, essentially the same in this CPU setup. Step-count improvement does not establish wall-clock savings. Prior TJ04 used different seeds/panels, and this run has no paired uncalibrated Muon arm, so the LR-only attribution is untested.

## Statistical gate

B-F by fit: +.9766,+3.1250,-1.3672,-6.2500,-.7813,-2.7344 pp. Competing E-F and L-F means -5.2083 and -1.8229 pp; largest absolute competing effect 15.0391 pp. Six iid fit units give only 26.49% coverage of the population 95th percentile by the maximum. The 95/95 sham bound is unavailable. Scientific floor 10 pp, one primary comparison. EvalMath preflight at verified blob bc45006d675378ab963aae42dd3270939e25e150: NO_POSITIVE_PILOT_SIGNAL, BLOCKED, strict exit 2. Reasons heldout_unsealed, sham_quantile_uncalibrated, too_few_pilot_worlds, pilot_effect_not_above_mechanistic_variation_floor. No confirmation authorized, no equivalence claim.

## Reproduce and verify

Python 3.13.5, torch 2.10.0+cpu, deterministic algorithms and one thread. From this directory with TJ02 adjacent:

    python pilot.py --checks-only
    python pilot.py --calibrate-only
    python pilot.py
    # --resume if interrupted

13 structural assertions passed; independent stdlib audit reconstructs all scores, threshold events, calibration and contrasts. Exact shadow calibration replay and seed 301 F/M/H replay passed all 18 selected checkpoints excluding timing. Full replay outstanding. Five container RPC interruptions required resume; completed fits were reused and incomplete fits restarted from original seeds. Abandoned intermediate partial checkpoints were overwritten, a retention deviation. All frozen parameters and seeds retained. 60 completed fits total 154.89 measured training seconds excluding abandoned partial fits, calibration, evaluations, diagnostic gradient passes and replays. No GPU access.

Remote compact_receipt.json contains all 360 checkpoint count pairs, ordered seed-major/arm-major/step-minor; final_dev_masks.bin.gz.b64 contains every individual final scoring outcome, 30,720 bits, ordered seed then arm AZBFRSELMH, 64 bytes per fit, bit i = continuation i. Decode with base64 -d ... | gzip -dc; raw SHA-256 ac180458fc409a85760a88d2b5aec2b7fe7d3e462a52622cab9d7592f3e7f77a. The complete full receipt, calibration records, verifier, replay code and logs are in the separately delivered local reproducibility ZIP. Full raw JSON was not transferred to GitHub; remote count/mask bundle plus exact source is the compact reproducibility record. Full original receipt SHA-256 d95bd30b5fdb23fff11af7e3420f01b8abf06be4414edc3863d2dce3ecfbfe52. Do not compare full receipt hashes across replays including time fields.

## TJ06

Retire unique teacher-updating benefit as a scaling target on this instrument. Preregister a paired Muon LR-dose factorial on fresh development seeds, uncalibrated versus calibrated Muon crossed with task-only and frozen/EMA objective, plus AdamW anchors. Measure actual cumulative training cost and first crossing of a prespecified competence threshold. Use a mid-competence fixed-budget endpoint, record live matrix-specific proposal RMS/directions, and retain all arms. Separate calibration/selection from fresh scoring. For a 95/95 nonparametric tolerance bound use at least 59 independent fit units. Test representative DataGoblin tasks under matched token/compute budgets before generalizing. No confirmation data, larger model or GPU training.
