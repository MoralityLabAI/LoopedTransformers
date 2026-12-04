# WORKSPACE-01A first-run record

Source: 5e767ce09c323409bd3591432b199c011379b6df; PR #453.
Original [hosted run](https://github.com/MoralityLabAI/LoopedTransformers/actions/runs/47247268700)
and [artifact](https://github.com/MoralityLabAI/LoopedTransformers/actions/runs/47247268700/artifacts/15795005477).
Artifact ZIP SHA256: 379468c7981c4e8062bd3756ee996e458c8a26d61696aacdb319245b3cd8e59e.
These summary values are transcribed from job 144753609869 stdout; raw
artifact bytes have not been independently replayed here.

CPU workflow passed. On the 64 development graphs, both first-hop
probe and native terminal correctness were 64/64. All plus arms and
all minus arms except the oracle future gradient scored 64/64; the
oracle future gradient minus arm scored 63/64.

Probe plus minus shuffled-label plus mean final margin: 0.01582392325996168.
Probe plus minus random sham plus: 0.011100980256018134.
Observed maximum absolute positive sham effect: 0.5834320128707322.
Registered minimum: 0.20. Provisional floor: 0.5834320128707322.
Maximum reported derivative error: 8.619905054397151e-07.

Verdict: REDESIGN_OR_PILOT_ONLY. The development contrast fell well
below its registered minimum and provisional floor. Perfect decodability
and a functioning derivative instrument do not establish causal mediation.
Task correctness had a ceiling. One shared checkpoint; training permutation
overlap was not audited. No confirmatory roots opened, no equivalence claim.

B uses a fresh graph registry, exclusion of every A and B observer/eval
permutation from training, and paired start-node counterfactuals. It is
a new development experiment, not confirmation of A.
