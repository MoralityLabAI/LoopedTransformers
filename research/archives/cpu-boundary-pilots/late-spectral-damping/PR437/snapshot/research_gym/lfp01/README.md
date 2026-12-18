# LFP-01: late spectral damping, affine development pilot

2026-11-30. CPU-only; NumPy 2.3.5. No checkpoint loaded, no remote requests, no training or parameter edits. Extends [INK-FP-AUDIT-01](../ink_fp_audit_01) and [INK-FP-AUDIT-02](../ink_fp_audit_02), which already cover upstream acceptance and soft/exact preservation. Upstream source: [fpsolve.py](https://github.com/eelbaz/Recursive-Self-Improving-Loopers/blob/main/rse_looper/fpsolve.py), [looping.py](https://github.com/eelbaz/Recursive-Self-Improving-Loopers/blob/main/rse_looper/looping.py). The public solver uses a soft ridge keep penalty, then a Frobenius cap; the implementation calls linalg.solve. The wrapper resets the hidden stack to its pre-loop state and constructs messages from the previous pass. L17 alone is not the entire state.

## Mechanism and exact affine identity

For F(h)=Wh+b and a commuting spectral projector P onto a real eigenvalue lambda < -1, define, only after the native R=3 prefix,

    F_new(h) = F(h) + (alpha - 1) P (F(h) - h)
    alpha = (1 - mu)/(1 - lambda),  mu = 0.2

The new linear operator is W + (alpha-1)P(W-I). On the selected eigenspace the eigenvalue becomes 1+alpha(lambda-1)=mu; on ker(P) it stays unchanged. Since I+(alpha-1)P has eigenvalues alpha and 1, for alpha nonzero the fixed-point sets coincide exactly. This fixed-point argument holds for nonlinear F with a fixed P as well, while the spectral statement for nonlinear F is local to a differentiable fixed point with a commuting projector. Non-normal matrices require left and right eigenvectors; an orthogonal projector onto the right vector generally does not commute. Spectral radius below one does not rule out transient amplification. The unchanged prefix is a consequence of the runtime schedule, independent of the spectral estimate.

The stationary affine fixture permits label-free identification from secants: d_(r+1)=W d_r, with d_r=h_r-h_(r-1). Fit W by least squares from 128 roots. A nonnormal fixture uses a sheared eigenbasis and the same spectrum. Both fixtures intentionally couple initial alternating error to the task's label direction; this is a positive control, not a realistic task distribution. The known fixed point and readout are available for scoring only; the fit consumes trajectories. The ridge is an analogy to the upstream soft FP solve, not the upstream multi-layer edit.

## Run

    cd research_gym/lfp01
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest -v test_pilot.py
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python pilot.py --out results.json

Local execution: 3 tests passed (spectral identity, prefix and fixed-point invariants, receipt and matched sham checks); both six-arm fixtures completed. Pilot source SHA256 92ce479a12dae950830f14cfd5853f1f28e7de2aa09027d70e219688d3e810ee. Local JSON receipt SHA256 6684891dcda47f6db7ea90506042c271474f8bc7fc1b02caf723d3bfa0019877 (floating-point last digits can vary by BLAS). The CLI emits all root-aligned binary outcomes as bit strings and per-depth mean/max state errors.

| Fixture/arm | rho | early drift | R4 correct/256 | R8 correct/256 | R32 correct/256 | R8 mean error |
|---|---:|---:|---:|---:|---:|---:|
| normal base | 1.24 | 0 | 0 | 0 | 0 | 5.9368 |
| normal soft ridge | .7900 | .2997 | 207 | 256 | 256 | .0996 |
| normal late scalar | .9000 | 0 | 256 | 256 | 256 | .2355 |
| normal late spectral | .7200 | 0 | 256 | 256 | 256 | .0652 |
| normal sham norm | 1.2118 | 0 | 0 | 0 | 0 | 5.3124 |
| normal sham dose | 2.9814 | 0 | 0 | 256 | 256 | 171.6753 |
| nonnormal base | 1.24 | 0 | 0 | 0 | 0 | 5.9148 |
| nonnormal soft ridge | .7250 | .2381 | 256 | 256 | 256 | .2265 |
| nonnormal late scalar | .9000 | 0 | 256 | 256 | 256 | .5593 |
| nonnormal late spectral | .7200 | 0 | 256 | 256 | 256 | .1688 |
| nonnormal sham norm | 1.1069 | 0 | 256 | 241 | 0 | 10.2965 |
| nonnormal sham dose | 1.0030 | 0 | 255 | 231 | 165 | 4.3605 |

All arms scored 256/256 at R3 in this deliberately engineered fixture. The normal dose-matched sham scores 256 at R8 while exploding in state error; task accuracy alone can conceal unstable dynamics. Directional damping improves state error over scalar damping at equal numbers of map calls, with a small additional projection operation. Wall-clock parity was not benchmarked.

## Evidence gate and native follow-up

Unit: independently drawn latent root conditional on one fixed synthetic operator per fixture; same 256 latent draws across fixtures, so no pooling as 512 independent samples. 128 calibration and 256 development roots per fixture, seeds 21001 and 31001. Six arms, eight measured depths, two fixtures; five baseline contrasts per depth/fixture (80 possible baseline contrasts), plus sham and scalar comparisons. All exploratory, unsealed. No p-values, prospective mechanism claim or formal Lean proof. No powered sham envelope; single seeded random rank-one sham, norm-matched and calibration-residual-RMS-matched versions. Verdict: synthetic engineering positive control; native test power unresolved.

Native protocol (proposed, unexecuted):
1. Use local packed base and independently hashed repaired checkpoint, one at a time. Establish native R3 versus wrapper R3 parity, cache-free and prefill/decode parity; stop on failure. Do not use Tinker effort as a proxy for actual loop count.
2. Trace complete recurrent message bundle (previous block summaries and exit hidden, plus any relevant cache state), with masks, position, prompt and pass IDs. Preserve prefix and verify frozen tensor hashes. Fit a low-dimensional residual basis and secant map on development roots only; require singular-value/conditioning diagnostics, out-of-sample secant residual, per-root projection fidelity and perturbation agreement. Abort if mode identification is poor. Start on InkyNano for instrumentation, then actual local model. A partial-state spectrum is only observational.
3. Native interventions: base R3/R4/R6/R8; FP-Solve checkpoint; late scalar damping; late directional damping; rank-matched norm/dose sham; clean-reader rescue. Intervene on the complete compatible message state (cache-free first). Compare equal map calls, then wall-clock-matched. Require exact R3 trace parity for late arms; preserve native decoding semantics.
4. Proposed primary causal contrast at R4: verified correctness of frozen directional intervention minus matched-dose sham, minimum meaningful root-macro gain 0.10; secondary state distance, repeat loops, time, routing changes and prefix parity. Calibrate sham on >=59 independent development roots for the nonparametric tail rule, register actual comparisons and dose (realized writer RMS), use EvalMath mechanistic-power preflight before unlocking a separately generated confirmation partition, then run FSI-01 bridge. No confirmation roots sampled here. Use bounded resource receipts and stop on nonfinite state, memory headroom violation or prefix mismatch.
5. DataGoblin port: replace the message bundle with its actual loop carry state, use checkpoint-specific calibration and fresh verification. No claim of cross-architecture transfer.

No GPU or local checkpoint access in the execution environment. No native forward hooks, model patches or full repository CI were run.
