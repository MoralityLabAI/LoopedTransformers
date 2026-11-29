# EVALSA-12: Lean kernel certificate layer for recurrent tree compilation

Stacked on [EVALSA-11 #427](https://github.com/MoralityLabAI/LoopedTransformers/pull/427), source 6485562f620e9d4897a0ee87d39c453a2421d96b. The symbolic reference remains unchanged. Lean v4.34.1 and Mathlib commit d13f23b723b8a846827a245b89c10fc7d3f11612 match the existing EvalMath environment. CI performs compilation and axiom auditing; no kernel-pass claim until both jobs finish successfully.

## Abstract mathematics

- `transfer_on_columns`: column-wise basis transfer agreement implies agreement for every coefficient vector.
- `accumulate_transfer` and `basis_transfer`: transport and addition commute with decoding, and the coordinate equivalence of a basis realizes exact transfer through a linear inclusion.
- `tree_correct`, `root_correct`: a typed finite aggregation plan with a local decoding certificate at each leaf, disjoint input ownership at every attachment and transport compatibility sums exactly the declared contributions. Complete ownership gives the full syndrome.
- `cut_cardinality`, `cut_width`: injection of the independent contribution coordinates into fixed-length binary messages is necessary even for nonlinear encoders. Cardinality gives 2^r <= 2^m, hence r <= m.
- `basis_optimal`, `basis_achievable`: for a contribution space with a finite basis, basis-coordinate transmission attains the width lower bound. Rank is the size of the supplied independent basis; this does not certify that the JS basis search correctly computes arbitrary ranks.

The theorem conditions explicitly include local certificates, disjointness, linear transport, an independent coordinate map and decoder correctness as applicable. The abstract Plan is a finite tree of attachments, not the JS scheduler, and no theorem here proves the JS parser, its graph enumeration completeness, or learned-model convergence. No axiom other than standard foundational Lean axioms permitted; no sorry, native reduction axiom or new axiom.

## Concrete independent kernel checks

The generator imports the pinned EVALSA-11 compiler, rebuilds every feasible EVALSA-10 gym witness and checks its resource tuple/cost against the key. It emits 156 closed Lean theorems, grouped in 13 files. Each theorem reduces an independent Std-only Lean interpreter's resource/dependency Boolean and complete truth-table comparison to true using `by decide`, not `native_decide`. The root target is computed directly from input target rows, not from the compiler's output. The interpreter uses the explicit synchronous snapshot/send schedule and coordinate lists, with resource counters. Expected coverage: 17,440 complete assignments and 1,150 upstream basis tests. The generation manifest binds each emitted program and generated file by SHA-256. The concrete proof does not universally formalize the JS compiler or optimality of its enumeration; it checks the generated fixed programs. Actual proof success and axiom inventory are reported by CI, not inferred from the earlier JS receipt.

## Run

From research/evalsa12 with Node >=20 and elan:
    node generate.mjs
    lean --version
    for f in generated/Concrete*.lean; do lean "$f"; done
    lake update
    lake exe cache get
    lake env lean EvalsaFormal.lean

CI runs `audit.py` on each log and requires exact theorem inventory (10 abstract, 156 concrete), disallowing sorryAx and native_decide axioms. Generated files are ephemeral CI artifacts. No neural checkpoint, paid teacher or GPU experiment.

Next: generalize the certified compiler from binary trees to typed scheduled DAGs, and formalize independent-basis construction and round scheduling with a verified bridge from serialized compiler witnesses.
