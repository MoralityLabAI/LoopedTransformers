# CATLOOP Lean certificates

Run with Lean **4.34.1**:

```bash
python research/catloop/lean/verify_proofs.py \
  --output research/catloop/lean/verification.json
```

`--lean /absolute/path/to/lean` selects an installed compiler. The checker fails
when the compiler is missing, its version differs, compilation fails, or the
axiom audit contains an unexpected dependency. It also requires every expected
theorem to appear in the compiler's audit output. This directory needs only the
Lean standard library.

## Certified scope

`Catloop.lean` contains 20 checked theorems:

| Area | Theorems | Meaning |
|---|---:|---|
| Forward/reverse lenses | 4 | Composition has identities and is associative; reverse composition follows its declared formula |
| Integer and index rewrites | 9 | Zero and unit arithmetic, transpose involution, finite-sum selection, and right matrix identity |
| Shared parameters | 4 | Cotangent addition, propagation, sum of visit contributions, tangent/adjoint duality |
| Checkpoint replay | 3 | Segmented deterministic execution agrees with uninterrupted execution |

The matrix statements use exact `Int` entries. The shared-parameter statement
uses scalar integer coefficients for local tangent rules. It proves the reverse
recurrence and its accumulated gradient after the coefficients have been
supplied. Analytic derivatives of nonlinear real primitives, floating-point
rounding, Python execution, and the gym's pattern matcher have their own
verification obligations.

The `Lens` record holds a forward function and a reverse function. Its type
expresses how the functions compose. Validity as an analytic derivative is an
additional property of a particular lens.

## Axiom audit

The source introduces no custom axioms or admitted proofs. Its current proof
closure uses Lean's standard `propext` and `Quot.sound` foundations for some
theorems. The receipt lists the dependencies of every theorem individually.
Nine theorems currently have an empty axiom closure. The receipt is the source
of truth if proof details change.

`verification.json` records the compiler version, source SHA-256, and the
per-theorem closure returned by `#print axioms`. The runner emits a temporary
compiled module while Lean checks the declarations, then removes it.

## Rewrite tags

| Gym rule | Theorem |
|---|---|
| `add_zero_right` | `Catloop.matrix_add_zero_right` |
| `transpose_involution` | `Catloop.transpose_twice` |
| `compose_identity_right` | `Catloop.matrix_identity_right` |
| `tied_parameter_sum` | `Catloop.shared_gradient_sum` |

The gym records these tags for terms that meet its exact integer and shape
contracts. The tags cite the relevant algebraic law. A proof of the entire
Python implementation would require a further refinement argument.
