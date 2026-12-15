# ISP-02: local Krylov atlas

This CPU diagnostic measures which directions a local recurrent transition can
transport and what polynomial coefficients a candidate readout requires. It
extends the full-state JVP pattern in
`experiments/spectral_state_cost_v0/jacobian_monitorability.py` through a callable
interface. Native checkpoint execution remains under the caller's resource cap.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 timeout 25s python -m research_gym.isp02.run --output /tmp/isp02
python -m pytest tests/test_isp02.py
```

The CLI sets a 1 GiB address-space cap and 20 CPU-second limit on Linux. Its five
fixtures belong to four algebraic roots. Both precisions and eight random bases
are repeated observations within a root. The complete family is public and is
used for development diagnostics. The run writes NPZ captures and `summary.json`
to a new directory. No checkpoint is loaded and no weights are trained.

## Products and numerical units

For a fixed Jacobian, the columns are `v, Jv, J²v, ...`. Along a nonlinear
trajectory they are `v, J₀v, J₁J₀v, ...`. Select `frozen_jacobian` or
`trajectory_tangent` explicitly. A nonlinear trajectory generally needs the
second product. Neither local construction proves global controllability.

Raw products use the requested FP32 or FP64 arithmetic. A second transport
normalizes after every transition and retains the removed magnitudes in log2
units. Each singular spectrum states its units; normalizing columns changes
singular values. The numerical-rank threshold is
`max(shape) * eps(precision) * largest_singular_value`. Input rounding persists
after normalization.

For a task readout `C` and target `y`, the code solves in normalized columns and
restores coefficient magnitudes. It reports the candidate's residual, coefficient
infinity-norm cost, budget, and replay against raw columns. This solver chooses a
minimum L2 coefficient vector in normalized coordinates. An over-budget candidate
does not prove that every representation exceeds the budget. Random subspace
controls match rank and report geometry; their coefficient units differ from
transported columns.

## Capturing existing recurrence JVPs

```python
from research_gym.isp02.atlas import from_jvp, save_products, analyze

# Adapt the existing SPC jvp_at(state, direction) closure to a flat NumPy vector.
# Include the complete recurrent state, with the same flatten order on each call.
products = from_jvp(
    lambda k, vector: captured_jvp(states[k], vector),
    intervention_vector, steps=len(states), kind="trajectory_tangent",
    precision="float64",
)
save_products("capture.npz", products, provenance={
    "root_id": source_puzzle_id,
    "source": checkpoint_sha256,
    "evidence_class": "development checkpoint capture",
})
report = analyze(products, readout=task_head, target=target_delta)
```

The callback receives both raw and normalized vectors at each step and must be
deterministic. For a frozen calculation, its state argument must be fixed. Dense
captures accept at most 256 coordinates; the JVP path permits 4096 and 128 steps.
`load_products` disables pickle and bounds both compressed and expanded input.
It enforces declared array dtypes and the scale-direction invariant: finite
scales accompany unit directions, while a zero column has scale negative
infinity and a zero direction. JVP outputs must be real before any dtype cast,
and conversion overflow is rejected. Raw and normalized transport can round
independently; the archive does not authenticate them against a checkpoint.
The receipt stores provenance supplied by the operator; it cannot authenticate a
checkpoint from a label. Bind external captures to the source/checkpoint and
input hashes in the surrounding run ledger.

`python -m research_gym.isp02.run --capture capture.npz --output /tmp/isp02-import`
replays the spectral diagnostic of an external capture. The program's NPZ schema
contains `raw`, `unit`, `log2_scales`, and a scalar JSON `metadata` field.

## Evidence requirements

The repository's EvalMath mechanistic-power skill and FSI-01 gate were consulted.
These fixtures establish arithmetic behavior on their declared cases. Neural
effect sizes require a frozen endpoint, independent puzzle/checkpoint roots,
matched intervention dose, and a separate prospective readout. No ARG-03-N heldout
data enters this diagnostic. `summary.json` records the skill's reporting fields
and gives the verdict `development_only`.

The initiating source is [the pinned ISP manuscript](https://github.com/anthropics/formal-math/blob/6bb031d7ecd6f25331359cd20e5d4333f389da9b/isp-hilbert-spaces/paper.tex).
The present finite local diagnostic does not transfer its infinite-dimensional
invariant-subspace conclusion to a trained recurrent network.
