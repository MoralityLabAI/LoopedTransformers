# RFW-03: donor-free edits under continued writing

Development only. Parent: RFW-02 `e781f86ce9c44cc415d6c4d8321e34f35598c147`. The primary matrix adapter is below the mechanistic floor. A decoder-margin direction is a promising secondary control; it has imperfect persistence and misses the 2% gross collateral ceiling in two of three fits. No held-out confirmation was opened or authorized.

## Protocol

Three fixed ridge-2 writer fits (19, 29, 39), 192 AdamW updates each, identical training batch stream. Freeze each writer and fit two small MLP response estimators on 64 separate dictionary roots (16 episodes each). The full matrix adapter receives vec(W), canonical query t, Wt and desired class; the read adapter receives Wt and desired class. Both regress the donor response Ht, where H is a counterfactual prefix state difference, during training only. Neither estimator needs a donor run to propose its response at evaluation. The evaluator still computes H for oracle and natural references. Geometry uses known target, protected and unrelated canonical addresses and known written-address masks. It does not perform autonomous localization.

On 64 new, exposed development roots (81000..81063), edit after packet three, then run three identical suffix packets whose addresses exclude the target. The protected direction x is the RFW-02 rho=10 solution. Every matched rank-one edit has Frobenius norm equal to the per-fit median capped oracle dose on adapter training roots; no per-episode donor budget is used in evaluation. This fixed dose can exceed a particular episode's natural donor norm. Identity and full natural difference are unmatched references. The decoder direction is the desired decoder weight row minus the current predicted row, with a deterministic fallback for zero direction. It maximizes the local desired-versus-current affine logit margin for a fixed response norm; it does not optimize all-class margins or the suffix. The independent unit is dictionary root conditional on three fixed fits; the same roots occur across fits and the writers share a training stream. No inference over a population of trained checkpoints is claimed. The suffix RNG restarts from the dictionary seed, a deterministic generator design rather than proof of within-world independence.

## Results

Strict flip requires the unedited model to predict the original value and the edited model to predict the requested value at the corresponding readout, with all cases in the denominator. Gross collateral counts previously correct unrelated written bindings lost, divided by all unrelated written bindings. Joint means strict flip with zero such loss. Across 3,072 paired cases per arm/stage, 55,296 raw main records:

| arm | immediate strict flip | suffix strict flip | suffix gross collateral | suffix joint |
|---|---:|---:|---:|---:|
| matrix | 35.29% | 14.19% | 1.805% | 11.17% |
| read | 63.12% | 19.86% | 1.756% | 15.89% |
| decoder margin | 85.35% | 37.86% | 1.987% | 28.22% |
| donor response, fixed dose | 83.17% | 36.95% | 1.779% | 29.07% |
| matrix wrong value | 7.75% | 5.60% | 1.856% | 4.33% |
| random 1 | 1.86% | 1.89% | 1.987% | 1.50% |
| random 2 | 2.38% | 1.40% | 2.080% | 1.14% |
| identity | 0 | 0 | 0 | 0 |
| full natural difference | 97.01% | 44.24% | 2.463% | 31.58% |

The matrix primary gains 8.0404 pp root-macro over the maximum of three matched sham rates per root. The EvalMath 95/95 upper sham tolerance bound is 16.667 pp, above the pilot effect and the 10 pp scientific floor. Strict gate exits 2 (`PILOT_EFFECT_BELOW_FLOOR`, `BLOCKED`, unsealed holdout). 57/64 root differences are positive. The 6-root planning estimate at hypothetical 30 pp does not license scaling the below-floor observed effect. The read and decoder comparisons are secondary.

Posthoc on the same exposed roots, add 12,288 rows for read-specific and decoder-specific wrong-value controls at the same norm and geometry. Decoder-margin suffix gain is +34.7005 pp over the per-root maximum of its own wrong-value and the two original random controls, positive on 64/64 roots. Its wrong-value suffix rate is 1.758%. Read gain is +13.8021 pp, positive on 63/64. Decoder collateral is 1.8702%, 2.0447%, 2.0447% in the three fits, respectively. It is therefore not a robust pass of the 2% ceiling. The strict decoder edit succeeds at both immediate and suffix readouts on 35.742% of all cases. Full natural difference degrades to 44.24% suffix strict flips, indicating that continuation itself limits retention. The measured endpoints do not establish a mechanism for this decay.

The input-coordinate rotation audit transforms W to W R^T and t to R t. The read feature Wt is algebraically invariant. Maximum read-adapter response difference is 4.30e-6 and aligned edit difference 4.06e-6. Mean cosine of full-matrix adapter response under this recharting is 0.7655, 0.7950, 0.7797 by fit. This is an adapter-input gauge test, not a reparameterized whole-writer replay. More invariant features appear useful in this setup; the architectures differ in input size and parameter count, so the comparison does not isolate invariance as a cause.

## Replay

From this directory (Python 3.13.5, torch 2.10.0+cpu, one CPU thread):

    python transport.py --test-only
    python transport.py --out replay
    python report.py --run replay
    python posthoc.py --run replay
    python ../rfw02/evalmath_preflight.py --pilot replay/pilot.json --strict --report --out replay/gate.json

For the last command in a Git checkout use the EvalMath script from `MoralityLabAI/EvalMath`, `skills/evalmath-mechinterp-power/scripts/preflight.py` (blob `bc45006d675378ab963aae42dd3270939e25e150`); the local archive includes the same script as `rfw02/evalmath_preflight.py`. Expect exit 2. Local source invariants, paired-grid/dose/protection/identity/endpoint audit, and posthoc unique-row audit passed. Maximum matched norm error 2.87e-6 and protected response 2.22e-6. No full repository tests or CI. No cross-host byte-identical training claim. No pretrained Theta, JEPA or outer Muon implementation is used.

## Next action (RFW-04)

Use the decoder-margin baseline as a mandatory comparator. Train the writer to preserve a designated binding through unrelated writes and train a query-conditioned editor on common suffix loss, with known-key collateral penalty, fixed per-fit dose, and a gauge-invariant read representation. Compare suffix-aware gradient directions to immediate gradients, wrong-class gradients, random matched controls and natural donor references. Keep a fresh development partition and seal a separate confirmation protocol only after resolving the effect and collateral floors. Test multiple suffix lengths, address pressure and unseen writer fits. Prioritize retention and learned localization before scaling or adapting Theta. No GPU run is authorized by this development result.
