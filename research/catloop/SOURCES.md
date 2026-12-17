# CATLOOP source audit

Audit date: 2026-12-04. Repository revisions and inspected blobs are recorded in
[`upstream.lock.json`](upstream.lock.json). The user supplied the December 3 post
and its diagrams. The findings below come from the cited primary papers and the
public implementation at the pinned revisions.

## What upstream already implements

The current `pyncd` revision is
[`55244cbfc801e78774534f8aa6d615af1965635b`](https://github.com/mit-zardini-lab/pyncd/tree/55244cbfc801e78774534f8aa6d615af1965635b).
Its `forward_backward` function constructs a forward pass and a reverse pass
from a mathematical expression. Each primitive declares a reverse rule and the
residual values it needs. Composition reverses the order of the reverse rules;
the transpose of a copy adds incoming cotangents. Parameters read more than once
share a gradient slot. The implementation also carries loop information through
the transform. These details are present in the
[backpropagation module](https://github.com/mit-zardini-lab/pyncd/blob/55244cbfc801e78774534f8aa6d615af1965635b/para/processing/backprop.py)
and the
[rule registry](https://github.com/mit-zardini-lab/pyncd/blob/55244cbfc801e78774534f8aa6d615af1965635b/para/registries/derivative.py).

The current tree also contains
[gradient comparisons with PyTorch](https://github.com/mit-zardini-lab/pyncd/blob/55244cbfc801e78774534f8aa6d615af1965635b/para/validate_backward.py).
The harness covers matrix multiplication, softmax, attention, and parametrized
feed-forward examples, including rewritten backward passes. It compiles those
passes with upstream's PyTorch backend. Reading the harness establishes the
presence and intended scope of the checks; its results require executing it in
the pinned environment. The harness exits successfully when PyTorch is absent,
so a zero exit code alone supplies insufficient evidence that gradients ran.

The August paper and the December code describe different stages of the work.
Section 4.2 of *Weaves, Wires, and Morphisms*, version 3, treats native
differentiation as future work. The public December revision contains the
transform and its tests. The earlier chat's uncertainty about the existence of
the implementation is resolved by these inspected files. [S1]

## The attention rewrite and its remaining policy choice

[`recompute_contraction_slots.py`](https://github.com/mit-zardini-lab/pyncd/blob/55244cbfc801e78774534f8aa6d615af1965635b/para/algebra/recompute_contraction_slots.py)
replaces a saved contraction result, optionally followed by pointwise maps,
with a reconstruction from saved operands. Attention can therefore discard
the large exponent array and reconstruct it from queries, keys, and small row
statistics. The shifted softmax form carries its maximum through the rewrite.
Dropout is excluded from this chain finder.

The accompanying
[design note](https://github.com/mit-zardini-lab/pyncd/blob/55244cbfc801e78774534f8aa6d615af1965635b/obsidian/07-para/Recomputing%20the%20Exponent%20in%20the%20Backward%20Pass.md)
states that the caller chooses the slots to reconstruct. It lists an automatic
cost-based policy as an outstanding feature. CATLOOP's budgeted schedule search
addresses that choice on a restricted, measurable workload. A separate CPU
tiled-attention experiment checks the effect of limiting temporary arrays.
Saving fewer residuals and limiting peak workspace are separate accounting
questions.

The stored row statistic matters. With scores `S`, row maximum `m`, and shifted
sum `l`, the pair `(m, l)` or the log-normalizer `L = m + log(l)` permits stable
probability reconstruction. Rebuilding a dense attention matrix still creates
a quadratic temporary array. Tiled reconstruction is the mechanism that bounds
that temporary storage. FlashAttention supplies the primary precedent for
tiling and IO-aware exact attention. [S5]

## Terminology and provenance

CATLOOP uses **source transformation for reverse-mode automatic
differentiation**. A compiler receives a typed forward expression and constructs
its reverse expression from local rules. This follows the compositional view
in Elliott's work and the reverse-derivative literature. It can execute through
a backend that has no dynamic gradient tape. The mathematical derivative rules
and the implementation's execution backend remain distinct pieces. [S2, S3]

The lens representation supplies a compositional language for forward maps,
reverse maps, parameter updates, and optimizer state. The existence of that
language establishes how such systems compose. Learning progress and capability
retention require additional hypotheses and measurements. [S4]

Segment checkpointing predates CATLOOP. Chen and colleagues describe a
square-root activation-memory construction with an additional forward pass
under their model. Our receipts name the exact state-storage model, compare
the computed gradients, and count the replay work. Hardware performance and
full-model memory remain measured quantities. [S6]

## Scope of the CATLOOP extension

| Component | Evidence carried by this project |
|---|---|
| Typed forward and reverse expressions | Local implementation with shape checks and numerical reference comparisons |
| Shared parameters | Accumulation at every visit; exact scalar tangent/adjoint certificate in Lean |
| Tape scheduling | Budget search over the implemented schedule family and replay checks |
| Rewrite gym | Shape-checked candidate terms, exact integer evaluation, and a registry of restricted Lean laws |
| Training trajectories | Verifier receipts and disjoint structural splits retained with each accepted record |
| Inkling and distillation | Execution receipts distinguish generated proposals, accepted examples, and completed fits |
| Evaluation-guided learning | Explicit state transition, goal metric, and independent readout contract |

CATLOOP is a small research implementation built from these ideas. Its source
format and proof registry have their own contracts. Compatibility with the full
`pyncd` expression schema is a separate integration task. The pinned upstream
README requires Python 3.13 and describes PyTorch compilation; its diagram
renderer is the separate `tsncd` repository at
[`cd73ba23edcfd425fcde832b0a825806eef87d77`](https://github.com/mit-zardini-lab/tsncd/tree/cd73ba23edcfd425fcde832b0a825806eef87d77).

## Primary references

| ID | Source and exact version | Use here |
|---|---|---|
| S1 | Abbott and Zardini, [*Weaves, Wires, and Morphisms*, arXiv:2604.07242v3](https://arxiv.org/abs/2604.07242v3), 2026-08-12 | Typed, broadcast-aware expressions and the paper's stated scope |
| S2 | Elliott, [*The simple essence of automatic differentiation*, arXiv:1804.00746v4](https://arxiv.org/abs/1804.00746v4), 2018-10-02 | Compositional AD and variation in derivative representations |
| S3 | Cockett et al., [*Reverse derivative categories*, arXiv:1910.07065v1](https://arxiv.org/abs/1910.07065v1), 2019-10-15 | Reverse derivative axioms |
| S4 | Cruttwell et al., [*Deep Learning with Parametric Lenses*, arXiv:2404.00408v1](https://arxiv.org/abs/2404.00408v1), 2024-03-30 | Categorical semantics of learning, losses, and optimizers |
| S5 | Dao et al., [*FlashAttention*, arXiv:2205.14135v2](https://arxiv.org/abs/2205.14135v2), 2022-06-23 | Tiled exact attention and IO complexity |
| S6 | Chen et al., [*Training Deep Nets with Sublinear Memory Cost*, arXiv:1604.06174v2](https://arxiv.org/abs/1604.06174v2), 2016-04-22 | Activation checkpointing |
| S7 | Abbott and Zardini, [*FlashAttention on a Napkin*, arXiv:2412.03317v2](https://arxiv.org/abs/2412.03317v2), 2025-01-19 | Diagrammatic derivation of hardware-aware algorithms |
| S8 | Abbott, [*Neural Circuit Diagrams*, arXiv:2402.05424](https://arxiv.org/abs/2402.05424) | Architecture diagrams and their correspondence with computation |
