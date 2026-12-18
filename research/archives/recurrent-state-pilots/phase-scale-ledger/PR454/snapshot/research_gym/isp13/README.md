# ISP-13: physical-unit-preserving scale ledger for transformer operators

Stacks on ISP-12B (#451). Uses the native postnorm TRMBlock definition
in mechinterp/loopscope02/scripts/trm_sudoku.py. The scalar reference is
intended to qualify future vectorized kernels, not to serve as an efficient
inference engine.

## Contract

Each value is a normalized binary64 mantissa and signed integer exponent:
x=m*2^e, with |e|<=16384. Zero has a unique scale. Physical conversion is
explicit and fails on overflow or nonzero-to-zero underflow. Exact Fraction
dot products and sums evaluate the represented dyadic operands and round
once to a binary64 mantissa. Individual stored results still have finite
mantissa precision; a tiny term rounded away in one residual cannot be
reconstructed after a later cancellation. This is exponent-range extension,
not exact real neural computation.

For a token h=2^e z, RMSNorm with epsilon is
z/sqrt(mean(z^2)+epsilon*2^(-2e)). The ledger instead carries the exact
represented physical values through the sum of squares and epsilon addition.
Ignoring the epsilon rescale would change the transition near zero.
SwiGLU preserves physical sigmoid arguments: silu(a*g)*(b*u) =
a*b*g*u*sigmoid(a*g). Attention preserves physical QK scores, including
the RoPE rotations and sqrt(head width) divisor, before max subtraction.
A scaled softmax numerator can retain exp(-1000) and multiply it by
2^1500 without materializing the tiny probability as binary64.
The code supports exponential arguments in [-10000,10000] and saturation
of large positive sigmoid arguments. Other cases outside the declared
range raise RangeError. Intermediate square/product results must also
fit the exponent cap. No promise of universal dynamic range or correct
rounding of transcendental functions is made.

## Evidence

The fixed arithmetic suite uses exact dyadic cancellation and underflow
controls plus independent mpmath physical evaluation at 2200-bit precision.
It evaluates nine public root/profile pairs across four repeated block
steps, comparing one-step outputs to an independently coded oracle at
each represented incoming state. The high precision is a numerical
reference, not an interval proof. The fixtures include tiny tokens and
weak coordinates; arbitrary huge attention logits can exceed the explicit
exponential contract and are rejected.

The native pilot uses the repository's actual TRMBlock (attention,
RoPE, RMSNorm and SwiGLU), with width 8, two heads, four tokens and three
recurrent passes. Two freshly trained synthetic fits run 48 CPU AdamW
updates each. Every fit is frozen before ledger replay. Four public
evaluation roots supply two cases each per fit. The fixed parity threshold
is 1e-5 on each physical recurrent state and terminal logit. This compares
FP32 native arithmetic to a wider-exponent binary64-mantissa reference,
not bitwise FP32 emulation. Native q/k and rotary weight arrays are copied
from the actual weights, and the original readout is unchanged.

This is an implementation qualification, not a learning gain or mechanistic
confirmation. The independent source is a synthetic root and the two fit
seeds reuse roots. EvalMath's mechanistic-power skill (blob
c1c60a502e0e512b77387056da4e1036c68b09dc) and FSI-01 (blob
1e5d5c6ce961ed2cc54f6f65818db6e5e1715501) govern interpretation. No sealed
ARG-03-N roster, external pretrained checkpoint, InkyNano weights, or LLM
rollout is used. The operator's full-size checkpoint adapter and a
vectorized runtime remain prospective.

## Replay

    python -m pip install mpmath pytest
    python -m pytest tests/test_isp13_ledger.py -q
    timeout 25s python -m research_gym.isp13.run --output /tmp/isp13.json

For native replay, use the CPU torch environment and single BLAS threads:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 timeout 30s python -m research_gym.isp13.native --output /tmp/isp13-native

Both run in Linux. The CLI caps address space at 1 GiB and CPU time at
20 or 25 seconds, after imports; launchers should also enforce an external
process-tree memory limit on their host. Generated weights-only NPZ,
raw per-case logits, losses, source hashes and receipts stay outside git.
