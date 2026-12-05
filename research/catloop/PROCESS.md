# CATLOOP-10: process supervision and finite transition certification

CATLOOP-09's 121-parameter unstructured recurrent model remained near chance. This separate pilot uses a deliberately interpretable two-state architecture for the same restricted symbolic normal form. The state is a scalar probability of an outermost transpose. Each of the five operators learns two independent logits. Given the probability p, its next state is a+(b-a)p, with a,b in (0,1). The symbolic oracle supplies labels during training; no oracle enters inference.

Four matched-root arms use terminal-only, one uniformly sampled prefix label, dense prefix labels, or a sampled local transition with the exact preceding state supplied by the teacher. All use the same initial weights, generated training roots, selected prefix indices, and update count within each seed. Dense prefixes use more target labels and teacher transitions use additional state labels. Compute equivalence across arms is not claimed. The fixed synthetic grammar and chosen architecture embody the known two-state sufficient statistic; transfer to an unstructured model remains an open experiment.

## Exact certificate

Quantize each learned sigmoid endpoint to an integer over M=1,000,000. The deployed recurrence is evaluated as exact rational arithmetic, not floating point. Partition reachable probabilities by the exact symbolic state bit. At depth t each partition has a minimum and maximum numerator with denominator M^t. Each operator maps an interval by an affine function, so its image extrema occur at its endpoints. Taking extrema over every predecessor bit and operator yields the exact extrema of the finite reachable sets by induction, even though the sets need not be intervals. The classifier rounds to bit 1 at p>=1/2. A depth is universally correct if every bit-0 maximum is strictly below 1/2 and every bit-1 minimum is at least 1/2. Extremal words are tracked; any first failure emits a replayable counterexample. No floating rounding claim is made for the original trained model.

The implementation checks interval decisions against exhaustive enumeration through depth four for every fitted model, and certifies the exact known transition oracle through depth 64. The learned models are evaluated and certified using quantized endpoint integers. This is an exact finite computation over all words of each declared depth, with a mathematical induction argument; it is not a Lean kernel theorem.

## Executed result

| Policy | Ordinary accuracy | Longer-word accuracy | Mean target labels | Mean teacher state inputs | Certified depths (five seeds) |
|---|---:|---:|---:|---:|---|
| terminal | 69.06% | 64.69% | 2560.0 | 0.0 | 1, 1, 1, 1, 2 |
| random_prefix | 81.09% | 77.73% | 2560.0 | 0.0 | 3, 2, 3, 4, 4 |
| dense_prefix | 80.86% | 78.36% | 30647.6 | 0.0 | 3, 3, 3, 3, 3 |
| teacher_transition | 97.73% | 90.70% | 2560.0 | 2340.6 | 7, 5, 7, 7, 7 |

All five seeds have independent generated corpora and each policy gets 160 updates, 2,560 training roots and 256 readout roots per distribution. The public synthetic readout is exploratory, and the finite certificate is separately scoped to the quantized model and grammar. All arms passed the explicit derivative finite-difference check. The complete result including per-seed transition endpoints, first-failure witnesses, readout outcomes and full loss traces is emitted by `node research/catloop/process.mjs > process.json`. The checked-in summary preserves outcomes and certificate decisions. No live model calls, Baby Goblin fit, or promotion gate.
