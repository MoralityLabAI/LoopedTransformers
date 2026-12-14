# TRANSPORT-JEPA-01: CPU development receipt

**Verdict: NO_POSITIVE_PILOT_SIGNAL on the registered primary endpoint.** The synthetic task is at ceiling. Do not allocate GPU compute to this contrast.

Source motivation: [360-JEPA](https://deepcybo-physai.github.io/360-JEPA/), known ray correspondence for dense latent supervision. This study tests an analogous exact node correspondence; it does not reproduce the vision paper.

## Execution and evidence

The pre-run protocol is in PROTOCOL.md. The CPU-only 2,753-parameter recurrent model was chosen for cheap instrument qualification before the proposed 5–20M model experiment. The slot-specific parameters break architectural permutation equivariance, but the message-passing operator transports node state along the known edges explicitly. This is a strong structural bias, and the oracle is elementary. Training uses 400 steps per arm/seed and two task-supervised views in each batch; the auxiliary teacher forward is present in all arms. Equal wall-clock/FLOP cost was not measured.

Python 3.13.5, PyTorch 2.10.0+cpu, single thread, deterministic algorithms enabled. Three fits per arm on paired training streams. Independent evaluation unit: synthetic prefix/root, 64 development roots; 8 suffixes per root, 512 cases per fit, 1,536 cases per arm. All four intervention outcomes total 18,432 scored binary rows across nine fits. Fit repetitions are not independent evaluation roots. No confirmation set was generated or opened.

| Arm | Native | Correct transplant | Deranged transplant | Zero state | Alignment MSE | Node variance |
|---|---:|---:|---:|---:|---:|---:|
| Task only | 1 | 1 | 0 | .111979 | .120297513 | .235509836 |
| Aligned EMA | 1 | 1 | 0 | .122396 | .002881106 | .071616737 |
| Shuffled EMA | 1 | 1 | 0 | .127604 | .002884823 | .004949606 |

The complete-state cut-2 replacement discriminates correct and deranged correspondence on every scored continuation in all arms. This supports delivery of the synthetic causal instrument. It supplies no incremental JEPA advantage: aligned minus task-only correct-transfer rate is 0.00 pp in every root. Primary scientific floor +10 pp; matched training sham minus task-only is 0 at every root, with a zero observed maximum absolute root effect (conditional 95th-percentile coverage 96.25% under independent/exchangeable roots for fixed fits). This degenerate sham distribution is a ceiling artifact, and does not establish instrument sensitivity for an unsaturated task. Conditional root-rate granularity is 1/24. One registered primary comparison; remaining endpoints descriptive. No valid positive power projection from the zero-variance pilot; confirmation is blocked. EvalMath preflight and FSI-01 were consulted; the external CLIs were not executed, and no formal statistical gate pass is claimed.

Raw MSE decreases 97.605% relative to task only for aligned training, while shuffled training reaches almost the same MSE. The post-hoc diagnostic ratio of aggregate alignment MSE to aggregate node variance is .51080 (task), .04023 (aligned), .58284 (shuffled). Aligned retains 14.47 times the node variance of shuffled. These results motivate scale-sensitive collapse diagnostics; they do not establish a transferable semantic representation or prove causal benefit of latent alignment.

## Reproduction

Run from this directory using the stated Python/Torch versions:

    python pilot.py --checks-only
    python pilot.py --out receipt.json
    python pilot.py --out replay.json
    sha256sum receipt.json replay.json
    cmp receipt.json replay.json

Eight vectorized assertions passed (128 sampled exact oracle/transport cases; not an exhaustive enumeration). Two complete CPU runs emitted byte-identical full receipts, SHA-256 688a05f362c3d3e7433add526d4bfbf653fb30b28365a53232187221be071d76. The complete binary outcomes are stored losslessly in paired_outcomes.json. Full per-root continuous diagnostics can be regenerated from the script; the full JSON receipt is not committed in this compact bundle. Git blob for pilot.py from local tested bytes: 3be67d6af3562de64e4dff39d12a756a0765f071. Local pre-run protocol blob: d0935ad56bb4c580d9d748ade90f84985e8573b0.

## Continuation gate: TRANSPORT-JEPA-02

Redesign before increasing size: remove the explicit permutation-routing message operator, replace it with learned mixing of tokenized transition tables, and use non-bijective relations with branching, merging and Boolean reachability. Score the complete set of reachable nodes on held-out continuations. Include a non-equivariant learned mixer, an explicitly equivariant structural ceiling, and the three training arms used here. Use true and deranged transport, equal-dose matched sham and independent-root donor controls. Track representation norm, variance, effective rank and normalized alignment error as diagnostics. Calibrate development difficulty and anti-collapse thresholds before choosing a single frozen architecture. Require task-only accuracy and correct-transfer accuracy to have at least 10 pp headroom, target a positive causal delta beyond the scientific and calibrated sham floors, and retain all negative runs. Generate independent confirmation roots only after EvalMath preflight passes and the protocol is reviewed. Use the RTX 3050 for a bounded pilot only after the CPU instrument has usable headroom; scale to 5–20M parameters only on evidence. No GPU jobs were launched here.

The 360-JEPA adaptation, Theta weight-space transport, Fourier/phase transfer and application to Basil/BPD remain separate untested research lanes.
