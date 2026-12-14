# TRANSPORT-JEPA-03: learning acceleration, matched transport interaction below floor

Development-only: native task competence at 300 updates improves by 68.68 pp for aligned EMA and 66.67 pp for deranged EMA over task-only. The registered competence-matched transport interaction is +0.3418 pp, equal to the mean sham interaction and below the 10 pp scientific floor. EvalMath `PILOT_EFFECT_BELOW_FLOOR`, `BLOCKED`, strict exit 2. No confirmation authorized.

## Design

Unchanged 8,641-parameter learned mixer from TRANSPORT-JEPA-02, predecessor pilot blob `692f6694233b1de1f20eda1475c210bc83bc436f`; six new paired fit seeds 101-106, 300 AdamW updates, checkpoint evaluation at 100/200/300. Source training stream, architecture and number of updates identical within each seed across arms. Task-only computes the auxiliary graph with zero weight; equal actual FLOPs and wall-clock were not measured. Dense task supervision on both views is common to all arms. Two fresh development panels each have 64 prefix roots and 8 receiver suffixes. Selection uses only native accuracy on matching panel 840001+, scoring uses panel 850001+. No external benchmark or confirmation set accessed. Unit for transport is independently sampled prefix root conditional on fitted models; fit seeds separately counted. Six fits per arm, 18 fits and 54 checkpoint records. Each record includes six interventions on both panels: 331,776 exact binary outcomes, bit-accuracy summaries, node variance, norm, effective rank and depth MSE. Exact oracle native and correct scores are 100% on both panels.

## Fixed-update learning curves

Scoring panel native accuracy (equal fit/root weights):

| Updates | Task | Aligned | Deranged |
|---:|---:|---:|---:|
| 100 | 3.58% | 7.26% | 5.50% |
| 200 | 6.48% | 49.90% | 36.78% |
| 300 | 19.53% | 88.22% | 86.20% |

At 200 updates both auxiliary arms reach the matching-panel 30% threshold in 4/6 seeds, task in 0/6. At 300 both reach it in 6/6, task in 1/6. Native improvement over task at 300 is positive for all six paired seeds for both auxiliary arms. Aligned minus deranged native advantage is +13.12 pp at 200 and +2.02 pp at 300. These fixed-update effects are descriptive: no independent-fit population confirmation and no asymptotic learning-speed claim. A common EMA auxiliary signal could stabilize learning; the deranged control still sees the same prefix and its teacher features, so it is not an information-free random target.

## Registered matched transport contrast

Four of six seeds meet the frozen matching rule, all at 300/300 steps; two fail eligibility and remain in the learning curve. Matching-panel native difference is +0.244 pp and scoring-panel difference +1.221 pp. Selection is toward high native accuracy (84% mean); high competence may compress available headroom. Same donor is permuted correctly or in two derangements, preserving dose and norm. Scoring means across four eligible seeds:

| Intervention | Aligned | Deranged training |
|---|---:|---:|
| Native | 85.4004% | 84.1797% |
| Correct | 84.4238% | 83.3984% |
| Wrong | 10.0586% | 9.3750% |
| Wrong2 | 8.5449% | 8.2031% |
| Independent donor | 10.0098% | 10.0586% |
| Zero | 10.7422% | 12.4023% |

Correct-minus-wrong aligned = 74.3652 pp; deranged = 74.0234 pp. Interaction +0.3418 pp (individual seed interactions +0.5859, +0.9766, 0, -0.1953 pp). Correct-minus-native interaction -0.1953 pp. Mean sham interaction +0.3418 pp. Primary scientific floor 10 pp, raw root granularity 3.125 pp, 95% sham tolerance bound 9.375 pp (maximum of 64 independent root-mean magnitudes, nominal 96.25% coverage conditional on fit selection and independent sampling). Divide raw interactions by two for EvalMath's [-1,1] input. Gate output is in half-scale units; raw 128-root planning resolution is 11.8658 pp. The planner's five-root normal-power calculation is conditional on a hypothetical +20 pp target; it cannot justify confirmation of the observed +0.34 pp. `heldout_unsealed` and `pilot_effect_not_above_mechanistic_variation_floor` both block. No FSI binary gate used for this difference-of-differences endpoint. No equivalence claim.

At 300 updates, aligned has 2.28x the node variance of deranged; cut-2 aggregate normalized MSE is .03474 vs .07469; effective rank ~1.07 vs ~1.06. These are descriptive geometry diagnostics and do not establish a distinct transport mechanism. Shuffled EMA already supports strong causal transport at matched competence.

## Reproduction

From this directory with predecessor directory adjacent, Python 3.13.5 and PyTorch 2.10.0+cpu:

```
python pilot.py --checks-only
python verify_receipt.py
python pilot.py
```

11 assertion statements passed (seven predecessor oracle/transport assertions and four new norm/derangement/split assertions); all 18 fits completed, 54 checkpoint records retained. The initiating container RPC timed out while its process continued within this response; the complete final receipt superseded an intermediate partial summary. No protocol changes or data-dependent fit selection. Exact replay of seed 101 aligned for all three checkpoints passed; full 18-fit training replay outstanding. Receipt SHA-256 `987c92afb2e7b1cf0b08cd1d6c149adfa98403773a9c9aa2d9c5c48dbe6ce5a6`. Decode archive using `base64 -d receipt.json.gz.b64 | gzip -dc`. The independent stdlib verifier reconstructs learning scores, eligible matches, all three interaction numerators and outcome counts. EvalMath preflight source blob `bc45006d675378ab963aae42dd3270939e25e150` verified; `python preflight.py --pilot preflight.json --out gate.json --report --strict` returns 2. No GPU access, GPU jobs, or confirmation data. Checkpoint scores archived, model weights not retained.

## Next development decision: isolate the shared learning benefit

Retire the current matched correspondence-specific causal claim from scaling. A distinct prospective learning-dynamics study should compare task-only with same-view EMA, aligned cross-view EMA, deranged same-root EMA, cross-root EMA and matched-strength variance/activation regularization. Equalize supervised examples and updates, measure wall-clock and actual cost, use fresh paired training seeds, and freeze a competence threshold and time-to-threshold censoring rule. Separate independently trained fit units from evaluation roots. Record auxiliary and task gradient norms/cosines, state variance and effective rank during training. The primary should be fit-level restricted mean updates to competence or a fixed-budget native accuracy difference, with sham, target effect and power plan before a confirmation study. Include every fit and distinguish development calibration from new confirmation roots. Revisit matched causal transport only with a new mechanism and a mid-competence instrument that has meaningful headroom. Do not use the current results to claim a 5-20M parameter, Basil/BPD, Theta or Muon transfer. The large common auxiliary learning signal merits a bounded optimization study on its own terms.
