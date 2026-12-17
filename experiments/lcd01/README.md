# LCD-01: signed spectral terminal LoopCD

Status: synthetic CPU proxy, exploratory pilot followed by fresh-seed confirmation. No native model weights evaluated.

## Method

For three consecutive states a,b,c, let u=b-a, v=c-b, q=v-u. Estimate the scalar mode lambda=(u dot v)/(u dot u). The least-squares coefficient w=-(v dot q)/(q dot q) minimizes the lagged residual proxy ||v+wq||. The candidate readout is c+w v. In a scalar affine mode e_{t+1}=lambda e_t with lambda != 1, w=lambda/(1-lambda) exactly cancels the error. Signed extrapolation permits negative coefficients for oscillating modes.

The conservative signed gate requires |lambda|<0.95, |cos(u,v)|>=0.85, ||v||<||u||, q dot q>1e-20 and w*lambda>0. Clip w to [-0.5,2]. Otherwise return c. This is a heuristic and not a general convergence certificate. No target or additional model pass is used. A terminal readout must not mutate the recurrent state or KV cache.

## Reproduce

Requires NumPy. From repository root:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiments/lcd01/gym.py --seed-start 8 > confirmation.json

The script runs scalar and degenerate-state assertions first. Development seeds 0-7 motivated the signed variant; seeds 8-15 were subsequently evaluated without tuning the signed thresholds. Each split contains 7 families * 8 seeds * 128 tasks = 7168 tasks, dimension 24, 3 passes. The families are positive real, mixed real, negative real, complex rotation, nonnormal triangular, nonlinear tanh and unstable real. Target sign bits are synthetic decisions. Family/seed macro weights are equal. Oracle searches 51 target-aware coefficients in [-0.5,2]; no extra recurrence.

## Confirmation (seeds 8-15)

| Arm | Relative error | Bit accuracy | All 24 bits correct | Norm harm (>1% increase) |
|---|---:|---:|---:|---:|
| Base | 1.00000 | 77.813% | 3.167% | 0% |
| Fixed +0.15 | 1.08578 | 76.525% | 2.414% | 67.592% |
| Scalar clipped | 0.82770 | 81.243% | 20.605% | 20.633% |
| Positive guarded | 0.95152 | 78.728% | 5.008% | 0.126% |
| Signed guarded | 0.80646 | 81.071% | 19.880% | 0.237% |
| Extra pass | 0.91376 | 79.794% | 7.199% | 28.153% |
| Oracle | 0.72250 | 82.510% | 21.610% | 0% |

Signed relative error by family: positive .7385, mixed .8879, negative .0967, rotation 1.0000, nonnormal 1.0000, nonlinear .9219, unstable 1.0003. Signed harm by family respectively 0%, .78%, 0%, 0%, 0%, .20%, .68%.

Descriptive 20,000-resample paired seed-block bootstrap (seed 20261130, averaging families within each seed): signed-minus-base relative error -0.19354, 95% interval [-0.19500,-0.19218]; bit accuracy +3.258 percentage points [3.192,3.325]; exact state +16.713 pp [16.309,17.118]. Only eight seed blocks and fixed synthetic generators; these intervals do not describe native generalization. Norm harm is distinct from decision regressions. The signed controller was selected after development results; this is not an externally preregistered study.

## Native follow-up (LCD-02)

Use matched prompts, seeds and quantization on Inkling-2-Mini. Instrument three consecutive post-block states at the same token position and coordinate system, retain them without cache edits, then apply terminal extrapolation before the suffix. Verify omega=0 is identical to baseline. Do not assume RMS matching is harmless: separately compare raw and RMS-matched readouts with fixed positive, signed guarded, negative-only, shuffled coefficients, ordinary depth 3/4, and FP-Solve repair when available. Hold out prompt families before calibrating; use exact verifiers, paired wins/losses, abstention/gate rates, KL divergence, repeated-token failures, wall time, token count, and peak memory. Record recurrent evaluations and suffix calls; true final-pass caches remain intact. Keep a frozen control checkpoint and evaluate pass-four and pass-five only after baseline parity. No automatic replacement of deployed inference.

Background: https://github.com/jasontitus/loopedqwen and https://arxiv.org/abs/2610.02185. The synthetic implementation is a terminal-state proxy without RMS matching, attention, logits, or a learned adapter.
