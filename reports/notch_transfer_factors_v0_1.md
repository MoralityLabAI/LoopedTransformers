# Frozen placement transfer factors v0.1

## Outcome and next decision

The registered probes locate strong pose and layout/count sensitivities in the
v0.2 placement controllers. They do not establish a general solver.

All nine frozen checkpoints completed all 600 probes: 5,400 registered
checkpoint/probe combinations. Every cell and the full aggregate replayed
exactly. All 144 identity controls per checkpoint reproduced the saved parent
predictions, refusals, decisions and certificates: 1,296 identity replays total.
All 244 diagnostic tests passed. No optimizer steps were performed.

The next useful registered experiment is a coordinate-free typed constraint
representation: piece membership, candidate collisions and hole coverage,
rather than raw canvas coordinates. Keep exact constraint extraction separate
from learned feasibility/choice, and test permutation/rotation consistency
before training. Compare against the frozen raw-grid controller. This is a
proposed representation experiment, not an implemented or proven solution.

The verified hybrid remains v0.8 with 9/90 selected ARC fit tasks accepted.
There is no new official score, neural promotion or environment-mastery claim.
The full Intellect-3 Logic objective remains active and unverified.

## Probe design

- Orientation: 288 cases, all four rigid orientations of each of the 72 parent
  synthetic puzzles. The original pose is the paired reference.
- Host depth: 216 cases, depths 3/4/5 on the same canvas, preserving source-piece
  positions and target ink. Depth 4 reproduces the parent exactly.
- Shape/count: 96 cases, eight replicates, three canonical shape pools and
  two through five pieces. Canvas size 18x26, pose, colors and existing-piece
  positions stay fixed. Shape-pool comparisons match width and height.

All 600 generated targets passed independent placement-certificate validation.
The exact reference found a valid placement for every case without exceeding
its 100,000-state cap. No model/solver outcome filtered a denominator.

The shape/count probes use a new fixed-slot layout. Counts select a nested
prefix of pieces; adding a piece also adds its notch and active spatial extent.
These are controlled adding-piece contrasts, not an isolated test of abstract
cardinality independent of every spatial consequence. Shape pools are canonical
hash assignments, and membership in actually observed training groups is recorded.

## Pose sensitivity

Valid-placement success of the tied model, averaged over its three seeds:

| Parent group | 0 degrees | 90 degrees | 180 degrees | 270 degrees |
|---|---:|---:|---:|---:|
| Training (32 cases/seed) | 95.83% | 75.00% | 0% | 0% |
| Test (24 cases/seed) | 56.94% | 58.33% | 0% | 0% |
| Extrapolation (16 cases/seed) | 8.33% | 0% | 0% | 0% |

Zero degrees means the host is at the top, before the generator's recorded
rotation. Parent train/test used 0/90 degrees, while extrapolation used 180/270.

Every one of the nine checkpoints, including both control architectures,
scores 0% at 180/270 on these native orientation probes. This includes rotations
of originally solved puzzles. Rotating extrapolation puzzles back to the top
recovers a few tied-model successes, but leaves most failures unresolved.

The intervention rotates the entire problem; the unchanged row-major parser
may consequently reorder piece identities and MRV tie choices. Thus this
establishes pose sensitivity of the complete frozen pipeline, not a causal
proof that one particular input feature is solely responsible.

## Host depth

Tied-model mean valid-placement success, retaining each puzzle's original pose:

| Parent group | Depth 3 | Original depth 4 | Depth 5 |
|---|---:|---:|---:|
| Training | 35.42% | 98.96% | 85.42% |
| Test | 37.50% | 61.11% | 56.94% |
| Extrapolation | 0% | 0% | 0% |

The shallower host is a large shift even with identical source pieces, target
ink positions and canvas size. Extrapolation keeps its original unseen pose,
so its depth results cannot separate depth sensitivity from the already
observed orientation failure.

On test/depth 3, exact constructed-target success is 34.72%, versus 37.50% valid
placement. The difference matters: satisfying placement constraints does not
always select the constructed target uniquely.

## Adding pieces and changing shape pools

Tied-model mean valid-placement success in the matched fixed-slot layout:

| Shape pool | 2 pieces | 3 pieces | 4 pieces | 5 pieces |
|---|---:|---:|---:|---:|
| Train-assigned | 91.67% | 62.50% | 50.00% | 16.67% |
| Test-assigned | 100.00% | 62.50% | 58.33% | 20.83% |
| Extrapolation-assigned | 87.50% | 62.50% | 50.00% | 20.83% |

There are eight cases per cell per seed. Exact-target accuracy equals valid
placement in these matched cases. High two-piece success in the unseen pools
shows that an unfamiliar canonical shape alone does not force failure here.
Adding pieces consistently creates a larger failure boundary.

The exact reference expands exactly 3,4,5 and 6 states for two, three, four and
five pieces respectively, on every matched case. It finds the first complete
path without failed search branches. Therefore the neural count/layout drop
is not evidence that these probes demand difficult combinatorial search.

A fixed canvas and preserved existing-piece positions remove some confounds,
but not all: the additional pieces increase active extent, candidate context
and required decisions. The results do not identify which of those mechanisms
causes the drop.

## Ambiguity and correctness boundary

Eight probe cases admit a different valid exact-reference output from the
constructed target: seven depth probes and one orientation probe. Since both
outputs have valid placement certificates, these are witnesses that the
constraint objective can permit more than one output, not invalid targets.

Two checkpoint/probe outcomes produced a valid but non-target placement.
The saved results retain both validity and exact-target scores. Any future
ARC integration must preserve an ambiguity/refusal contract or establish the
additional task rule; a certificate for one solution is not a uniqueness proof.

No normalization wrapper, search fallback, teacher correction, threshold
adjustment, new neural feature or retraining was used in this experiment.
Every model used the same supplied exact geometry and MRV scheduling as v0.2.

## Limits of interpretation

This is descriptive failure localization on adaptively reused synthetic
problems and registered synthetic variations, not a fresh benchmark.
Repeated poses, depths and seeds are not independent problem samples.
The aggregate contains per-seed results and paired losses/gains, rather than
using unconditional averages as causal proof of a single factor.

No official ARC question inputs, held answers or protected evaluation were
accessed, and no calibration/grouped-holdout fitting or tuning occurred.
The previous controller transfer result remains 0/90. These probes do not
justify weakening its promotion gates.

## Artifacts and reproducibility

Worktree: C:/projects/LoopedTransformers/tmp/candidate-c-v06-rollout.

- Registration 9444266.
- Implementation and initial tests 0740c06.
- Frozen corpus and exact references 0e55c56.
- Full corpus/certificate replay test 5588f14.
- Nine separate replayed checkpoint-probe commits.
- Full replayed aggregate 81c64e3.

The 12 new tests cover all 600 target certificates, identity inputs/targets,
rotation inversion, depth preservation, fixed-slot prefix comparisons,
dimension-matched pools, corruption rejection, pair denominators, hash guards,
and full prepared-corpus replay. The full 244-test diagnostic suite passed.

SHA-256 values:

- Registration: 482a315bc30c8e88ffe820c56f1f3ec091672e1af158863a0ec34f2bba6e94da
- Implementation: 1ff2031698e438250fee7ba7e125671de4b1feabb5b700b0bd0c6b4bbb88e4ff
- Corpus: cb845ce23968ec8ed7cce7b3dead1a30d358eecb7cccd8634ab7ec511a80ff90
- Aggregate: c5489708534ade7326955276e5b46fbf3091ad81549d4c532d30cab9c5f41280

Read-only reproduction:

    C:/projects/LoopedTransformers/.venv/Scripts/python.exe -m research_gym.scripts.notch_transfer_factors_v0_1 verify-aggregate
    C:/projects/LoopedTransformers/.venv/Scripts/python.exe -m unittest tests.test_notch_transfer_factors_v0_1

Controller weights, parent data, hybrid modules and the active isolated v0.3.1
training worktree were unchanged. During this turn, the separate supervisor 22248
and trainer 23076 were verified live; trainer CPU time reached 11,184.33 seconds.

