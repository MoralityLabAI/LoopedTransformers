# ISP-14: guarded vectorized scale-ledger execution

Stacks on ISP-13 (#454). The NumPy CPU implementation keeps a canonical
binary64 mantissa and int32 exponent per scalar. For a reduction it aligns
products to a common maximum active product exponent E and evaluates the
scaled products in a vectorized array. Output normalization restores E.
The per-output guard uses both exponent spread and cancellation. The exact
fallback is the original ISP-13 rational represented-product accumulator.
Bias is included in the reduction, so an affine output does not round before
a cancelling bias.

## Local numerical contract

For normal binary64 operations and n<=4096, standard product and sum error
bounds give an absolute scaled error of at most gamma_(n+1) times the exact
sum of absolute scaled products, with unit roundoff 2^-53. The implementation
uses the deliberately looser 8(n+2)*2^-52 times the computed absolute sum.
The latter sum is itself rounded; at this n its relative error is less
than 1/2 and the extra slack covers that difference. Power-of-two alignment
is exact when the aligned product is normal. Active terms with shift less
than -900 are conservatively rejected from the fast path; otherwise nonzero
normalized operand mantissas have magnitude >=1/2 and the product stays
normal. A computed subnormal or zero under active cancellation also forces
fallback. If the error bound is at most rtol*|computed|/(1+rtol), then the
relative error to the exact represented dot is at most rtol. The comparison
and error-bound arithmetic have ample slack in this guard; this is a written
ordinary IEEE arithmetic argument, not an interval or machine-code proof.
Exact fallback rounds once to a binary64 mantissa as in ISP-13. The guard
cannot restore terms lost in earlier operations or certify whole trajectories.

Elementwise products/divisions and roots use normalized operands. Attention,
RoPE, residual sums, SwiGLU and epsilon-aware RMSNorm operate on physical
represented values. Normal exp arguments use NumPy; extreme supported tails
use the ISP-13 scalar exp. LayerNorm and ordinary-range GELU allow the existing
pretrained mixer replay. Unsupported physical GELU range or exponent capacity
raises. Broadcasted reductions are bounded to 2^21 terms and 4096 per output.
No claim of all IEEE modes or optimized GPU execution is made.

## Precision arms

The BF16-mantissa arm rounds to eight significant bits with wide exponents,
not hardware BF16 (which has bounded exponents). INT8 group16 emulates a
signed eight-bit grid and shared exponent per contiguous 16-coordinate
block, then decodes to the wide tensor. It reports dropped nonzero entries,
clipping and the nominal compressed payload. The kernel stores float64/int32
arrays during execution, not packed INT8 arrays; no INT8 matrix multiply,
accelerator speedup or deployment compression is claimed.

## Experiments

The arithmetic benchmark compares guarded and scalar dot outputs at 128
terms for ordinary, moderate exponent spread, severe cancellation and
wide-spread profiles. It retains exact scalar replay comparisons and fallback
counts. A native-size projection is compared with NumPy; small recurrent
attention blocks are run for four steps using the same represented weights
and inputs in both ISP-13 and ISP-14. Timings include computation but exclude
fixture generation, and are single CPU development measurements.

The second job loads an existing independently trained 44,001-parameter
TRM-inspired Sudoku mixer from NagaSatyaPhanindraVallabhaneni/tiny-recursive-model,
commit f0406195fece4d0db29ced28f3a69d1993d95b1e. The file and source blob
are hash-checked before weights-only deserialization. This model is the
previously source-locked LSV-05 model in Compactification-Theory, not an
attention TRM. Its native module is executed without rewriting its source.
The ledger replays token and channel mixing, GELU, affine LayerNorm, and
the original readout at four depths on four public canonical-grid inputs.
Native FP64 and FP32 use exactly the same weights. Wide64 must agree with
native FP64 within 1e-9 and preserve all final argmaxes. The quantization arms
change state storage at the initial and each recurrent boundary; weights
and reduction arithmetic remain full precision. Every arm and raw per-case
logit is archived. This is development parity and sensitivity on one checkpoint,
not a claim of task improvement, calibrated causality or population power.
The EvalMath mechanistic-power skill and FSI-01 contract apply; no sealed
ARG-03-N data is used. InkyNano remains outside the experiment.

Run from repo root with numpy and pytest:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest tests/test_isp14_tensor.py -q
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 timeout 25s python -m research_gym.isp14.run --output /tmp/isp14.json

For the checkpoint job, use a separately pinned upstream checkout and CPU torch:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 timeout 30s python -m research_gym.isp14.checkpoint --upstream /path/to/upstream --output /tmp/isp14-checkpoint

Runners impose 1 GiB address space and 20/25 CPU seconds after imports.
No training, LLM calls, GPU use or generated outputs enter git.
