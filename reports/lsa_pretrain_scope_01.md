# LSA-PRETRAIN-SCOPE-01: notation and bounded pretraining exploration

Source snapshot: `68eb6f1c2cca99809e83142f6802c429decb6d3a`. Read-only architecture audit plus independent finite enumeration; no model training, held-out access, or new capability claim.

## Existing notation

The seven-coordinate algebra A=(S,Phi,w,rho,g,sigma,pi) separates typed registers, physical parameter objects, ordered visit word, residual coefficients, gradient visibility, supervision, and carry. See [LSA v0](looped_transformer_algebra_v0.md) and [typed calculus](../docs/lsa_typed_architecture_calculus_v0.md). The latter distinguishes sharing partitions, ordered composition, and certified candidate lattices. The partition order is not a capability order. A visit-specific adapter requires a parameter-incidence representation beyond simple partitions.

The implementation also distinguishes parameter-live visits from retained state edges, canonical algebra/model/run hashes, explicit normalization mutation records, context-specific resource estimates, and a 5M/12M/30M/72M/170M/400M scale ladder. See `lsa/{canonical,mutations,cost,scale,topology}.py`. The decoder cost estimator is an estimate for its stated attention and block shape, not a measured total training FLOP or peak-memory bound.

## Finite scope

For the existing LSAD v1 grammar, count canonical words with K physical modules and L visits. Require all labels in first-appearance order, balanced visit counts (difference <=1), and full minimal prefix period L (including removal of periodic controls). Independent exhaustive enumeration gives:

| K | L | all canonical | balanced | eligible |
|---:|---:|---:|---:|---:|
| 2 | 6 | 31 | 10 | 4 |
| 3 | 6 | 90 | 15 | 10 |
| 4 | 6 | 65 | 45 | 38 |
| 2 | 8 | 127 | 35 | 11 |
| 3 | 8 | 966 | 280 | 184 |
| 4 | 8 | 1701 | 105 | 85 |
| total | | 2980 | 490 | 332 |

Reproduction (stdlib; independently executed for this audit):
```python
from collections import Counter
from itertools import product
for L in (6, 8):
    for K in (2, 3, 4):
        raw = balanced = eligible = 0
        for w in product(range(K), repeat=L):
            if tuple(dict.fromkeys(w)) != tuple(range(K)):
                continue
            raw += 1
            c = Counter(w)
            if max(c.values()) - min(c.values()) > 1:
                continue
            balanced += 1
            if any(all(w[i] == w[i % p] for i in range(L))
                   for p in range(1, L)):
                continue
            eligible += 1
        print(K, L, raw, balanced, eligible)
```

The registered campaign selects 12 primary and 12 reserve candidates, not all 332. Its five synthetic task families and existing S0-S2 execution gates remain unchanged. Larger scales were costed but not authorized by v1. Chance-level LSAD cells and failed stability-boundary transfer prohibit claiming general pretraining advantage from this grammar.

## Usage scope and evidence

* Architecture identity: flat, periodic and nonperiodic dispatch, HRM/TRM multi-clock state, typed graph blocks, prior-pass memory, and symbolic membranes have documented mappings. Dynamic halt, KV policies, input-dependent routing, parameter incidence for adapters, optimizer identity, quantization, data manifest, hardware and distributed-run provenance need explicit run contracts or versioned extensions; a mathematical description is not executable support.
* Resource accounting: distinguish unique parameters, applied parameters, gradient-visible visits, real sequence-dependent FLOPs, state/activation bytes, and verifier cost. Match unique count, forward work, and train work separately where they cannot all be held fixed.
* Recinterp: visit IDs must distinguish repeated uses of one physical block; readouts at a fixed cut and future-stack observer are distinct from training gradient visibility. The MOLT-06 protocol supplies local first-order observability geometry and matched shams, not a global monitorability guarantee.
* Certified interfaces: candidate-lattice refinement requires independently checked authority. Typed membership and local stability are insufficient to certify arbitrary behavior.

Recommended first use is a small, bounded reproducibility and monitorability campaign: exercise canonical identity/alias counting and instrumentation parity on existing reference schedules, retain the matched periodic and untied controls, assess independent-root sham resolution before interventions, and report task competence and monitorability separately. Treat the unmerged work and larger scale plans as unaudited in this report. Consult AGENTS.md and the EvalMath FSI-01/preflight requirements before any causal claim or GPU allocation; preserve sealed ARG-03-N data.

The supplied conversation's fleet throughput, 27B equivalence and compact RSI scenarios are assumptions, not results from this repository. No repository test suite, GPU, distributed worker or model benchmark was executed in this audit. The sole executed check is the independent finite enumeration above.
