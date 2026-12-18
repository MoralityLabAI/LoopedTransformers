# RFW-02: Random-key overloaded fast-weight programmer

Status: CPU development complete. **PILOT_SIGNAL_ABOVE_FLOOR; SEAL_FRESH_CONFIRMATION; statistical gate BLOCKED.** The original protected edit exceeds the 2 pp collateral ceiling. A posthoc leakage tradeoff merits a fresh matched-control protocol.

## Protocol and scope

Continuation of RFW-01, branched at 3666ee32c59aae4a3ac8e6955c9253711f0c7b27.
All five arms have 10,393 parameters, one fit seed (19), AdamW, 192 steps, batch 32, six packets with four writes each. Each training episode has a newly generated dictionary of 20 continuous address keys in 12 dimensions (four alias clusters), eight value symbols, noisy write keys and exact last-write labels at canonical queries. The readout sees only the final fast matrix and query; no address-ID embeddings. Unwritten keys are masked. Same initialization and batch stream per arm; different loop counts and operators spend different compute. This is a tiny source-inspired feasibility pilot, not a comparison to a full transformer or production Muon. Seeds 100000..100191 train; exposed dev seeds 70001,70002; causal dictionary roots 80000..80063 with 16 episodes per root. Roots are shared across arms; fit variation unmeasured. No ARG test data opened. No sealed confirmation set.

## Performance (CPU)

| Arm | Loops | Six-packet binding accuracy | Twelve-packet binding accuracy | Six-packet strict episode accuracy |
|---|---:|---:|---:|---:|
| delta | 1 | 78.35% | 66.90% | 5.08% |
| delta | 2 | 79.57% | 67.82% | 4.30% |
| polar | 2 | 77.81% | 64.56% | 3.91% |
| ridge | 2 | 77.81% | 63.98% | 3.13% |
| adaptive ridge | 2 | 79.65% | 65.88% | 4.30% |

Each dev set has 256 episodes; 3,750 and 4,783 scored bindings. All twelve-packet strict episode accuracies are zero. Adaptive ridge leads on short binding accuracy by 0.08 pp over delta-2, and delta-2 leads on long binding accuracy. This is descriptive, no architecture advantage established.

## Causal edit

Construct natural donor and wrong-donor counterfactuals by changing exactly one value in the final packet. The target canonical key is t. Let P contain the other three canonical packet keys, Q=I-PP^+, and u=Qt/||Qt||. For donor difference H=W_d-W, form the rank-one update (Ht)u^T/(t^Tu), capped at ||H||_F. Compare wrong-donor projection and two random output directions at equal Frobenius dose, rank and input direction. Identity and full natural donor difference are diagnostic references, not dose-matched controls.

The strict endpoint requires original target correctness AND the edited target to predict the donor value; the denominator includes every episode. Collateral measures formerly correct unrelated bindings that become incorrect divided by ALL written unrelated bindings. It is a gross loss rate, not net accuracy change or loss conditional on original correctness.

| Arm | Target flip | Wrong donor | Random 1 | Random 2 | Full difference | Target collateral |
|---|---:|---:|---:|---:|---:|---:|
| delta-1 | 78.03% | 2.25% | 2.05% | 2.54% | 87.01% | 3.54% |
| delta-2 | 82.81% | 2.73% | 2.64% | 2.83% | 90.63% | 3.63% |
| polar-2 | 88.18% | 3.03% | 3.03% | 1.86% | 91.89% | 3.65% |
| ridge-2 | 88.57% | 2.25% | 3.42% | 2.54% | 91.02% | 4.07% |
| adaptive-2 | 88.28% | 2.83% | 2.93% | 2.25% | 92.77% | 3.67% |

Each row represents 1,024 paired cases (64 independent dictionary roots conditional on the fit). The 30,720 raw causal records cover five arms times six controls. Identity flips zero. Equal-dose errors <= 2e-6 approximately (FP32), and maximum protected response < 1e-5 approximately. No zero target doses. Final-state edit uses oracle target, protected keys and paired donor execution, and the output is a linear read of W. This supports narrow causal addressable storage in the constructed architecture, not learned autonomous edit localization, discovery of an algorithm, cross-dictionary routine transport, or Theta decoding.

For the fixed ridge-2 primary, the per-root targeted flip rate minus the largest of the three sham flip rates averages +83.0078125 pp (SD 8.8015 pp); all 64 root differences are positive. Scientific floor 10 pp; 16-case root resolution 6.25 pp; worst-sham pairwise spread 95/95 upper tolerance bound 12.5 pp (rank 64). Hypothetical target 30 pp, planned comparisons 3, planned fresh roots 128. Exact upstream EvalMath preflight blob bc45006d675378ab963aae42dd3270939e25e150, strict exit 2: SEAL_FRESH_CONFIRMATION, PILOT_SIGNAL_ABOVE_FLOOR, BLOCKED, heldout_unsealed. Conditional normal planning estimate: 6 roots at 80% power, 15.02 pp resolvable at 128; this is not confirmation or fit-seed power. FSI-01 confirmation not run. Original collateral ceiling 2 pp fails in all arms.

## Posthoc protected leakage minimization

Use the exposed ridge-2 checkpoint and all same 64 roots. Let U contain the written unrelated canonical row keys (including protected keys). For rho>=0 and Qt nonzero, minimize ||x||^2+rho||Ux||^2 subject to x in range(Q) and t^T x=1. Positive definiteness gives the unique solution x=y/(t^T y), where y=(I+rho Q U^T U Q)^(-1)Qt. The inverse maps range(Q) to itself. The proposed rank-one edit (Ht)x^T preserves protected responses exactly in exact arithmetic; cap the Frobenius norm at ||H||_F, which can attenuate target delivery. This optimization minimizes linear leakage energy, not classification damage.

| rho | Strict donor flip | Gross collateral | Mean target-vector delivery |
|---:|---:|---:|---:|
| 0 | 88.57% | 4.07% | 96.43% |
| 1 | 88.18% | 2.58% | 91.60% |
| 10 | 71.48% | 1.51% | 72.81% |
| 100 | 49.80% | 1.05% | 56.94% |

4,096 posthoc rows. Maximum protected response <= 2.6e-6. rho=10 crosses the exploratory 2 pp collateral threshold at reduced target delivery. No dose-matched sham family was run at these rho values; do not compare rho=10 to rho=0 shams as a confirmed effect. This is an oracle tradeoff, selected on exposed data. No significance or equivalence claims.

## Replay

From this directory (Python 3.13.5, torch 2.10.0+cpu):
    
    python gym.py --test-only
    python gym.py --steps 192 --roots 64 --seed 19 --out run
    python leakage.py run
    python make_pilot.py --out pilot.json
    python /path/to/EvalMath/skills/evalmath-mechinterp-power/scripts/preflight.py --pilot pilot.json --strict --report --out gate.json

The local run passed shared-root/overwrite oracle, deterministic episode reset, all-arm gradient and protection tests; no full repo test or remote CI. Remote receipts include aggregate train accuracy, primary root counts and planning report; full raw records and checkpoints live in the downloadable local archive. Local SHA256 hashes for raw causal.jsonl 2c735451537824ae9d48b476867a47398492158bba94bc8a026777371ca083d6, leakage.jsonl d7a54b6e0e117abbb8b31f79558765aa2ff2aeb4ecf2a9c734b05013427151c2, pilot.json 04b87ce2a91a9874099ed92b54b7c066ff31d7c520bfc93aac309a1e77662e6b, gate.json 103961df41f61b603a1507965d1360e6d788c0e564370082c2d0bf89aab69427. No claim of cross-platform byte parity.

## Next gym RFW-03

Freeze a new protocol with separate development and confirmation dictionaries, >=3 independent fits and paired roots per fit; vary load/key dimension and alias overlap. First rerun rho=10 and matched wrong/random shams at the exact same dose/direction, retain collateral, target delivery, and root-level joint outcome. Fix the scientific floor and unrelated-key damage gate prospectively, rerun EvalMath planning on fresh development roots, and seal the confirmation readout before any selection. Report all failures. Add a query-conditioned frozen weight-space decoder plus key-free and coordinate-rotation controls. Export W and delta trajectories with checkpoint hashes for an actual Theta adapter only after the model API is pinned. Move the intervention upstream of the last packet and continue a common suffix; use donor worlds with different key dictionaries via explicit aligned maps. Test whether transfer persists through future updates. Compare outer Muon separately, with a pinned implementation and compute-matched delta controls. No GPU run authorized by this pilot. 
