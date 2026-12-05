# TG-01 offline student qualification

The native Inkling capture remains operator-configured. This CPU-only qualification uses the
same 64 alias-witness train roots that passed TG-01 verification. It trains a nine-coefficient
ridge value heuristic using exact distances on every unordered distinct pair of states in
those training graphs. The pair labels are independently cross-checked by reverse BFS.
No development or test labels enter the fit; no held-out tuning.

The learner has access to two-hop, grammar-aware bit-flow features derived from transition
table probes on basis states. It orders equal-depth BFS nodes by predicted distance. FIFO
and a fixed local-flow heuristic are controls. The actual task output is a shortest
distinguishing word or an exhaustive-search equivalence result; all completed proposals
must pass TG-01's exact verifier. Budget exhaustion abstains rather than claiming equivalence.
This qualification covers one of six families, not a language-model SFT or a general
mechanistic discovery claim.

Fixed budgets: 128, 512, 2,048 transition-table reads. One paired operator application
costs two reads; initial bit-flow probes are charged. Observation-table reads, expansion
counts and rank calls are reported separately. Fit work and exact verifier computations
are offline and not charged to inference; no wall-clock or FLOP advantage is claimed.
The public development and test panels contain 64 distinct roots at widths 5 and 6.
Pair-state labels share roots, so label counts are not independent replication counts.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m research.catloop.tail_student --out runs/tail-student
```

No API calls or checkpoint downloads. The full JSON receipt stores every result and the
unbounded reference. Negative budget and heuristic results are retained. This is a bounded
gym qualification, not an additional open-ended research stage or a training promotion.
