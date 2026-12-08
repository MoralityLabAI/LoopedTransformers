# LT-MECHSCALE-03: hidden-basis recovery

Development pilot, REDESIGN_OR_PILOT_ONLY. Registered protocol: 1ecc71092fd30047754e77f33f3f8549ec073a36. Source and complete receipt: f9555b8c22fa5500e4f01e2980d6c0c333997be6.

## Results

64 fresh seeded wiring roots, 79 structured oracle calls/root, 24 held-out single observed-coordinate bit-flip edges/root (1536 per arm). Shared transcript for all algorithms, no confirmation roots allocated.

| Arm | Valid models | Exact transition | Planted row set | Exact four-step state |
|---|---:|---:|---:|---:|
| Rank-guided sparse | 64 | 64 | 60 | 100% |
| Random basis (256 draws) | 0 | 0 | 0 | 0% |
| Donor basis | 0 | 0 | 0 | 0% |
| Privileged planted basis | 64 | 64 | 64 | 100% |
| Dense polynomial | 64 | 64 | N/A | 100% |
| One-input mutation control | 64 | 0 | N/A | 7.75% |

Invalid/abstaining models score zero. Primary exact sparse recovery effect +1.0, 64 wins, no ties/losses, scientific floor 0.10, root SD zero. Zero variance in this development sample does not establish zero uncertainty. The class-preserving privileged mutation control has mean exact causal delta 49.80%, one-step state 50.26%, four-step state 7.75%; all 64 controls differ from teacher, matching exactly half of all states. This is an illustrative mechanistic sensitivity control, not a calibrated sham for the search contrast. Prospective matched control and EvalMath resolution/power remain outstanding. One primary comparison; five secondary arms and other endpoints descriptive. No population claims.

Each returned guided, privileged and dense reconstruction matches all 4096 states/root: 262144/262144 per arm, 786432/786432 total exact-model evaluations. Mutation controls match 131072/262144. Roots 10,49,52,63 recover a different valid set of rows, each sharing 11 of 12 with the planted basis. They are exact executable alternatives on the entire finite domain. The search stops on the first valid basis; uniqueness is untested even for the 60 planted-set recoveries.

## Algorithm

For observed transition g, extract vector ANF from g(0), g(e_i), g(e_i+e_j). The polar tensor B(u,v)=g(u+v)+g(u)+g(v)+g(0) is alternating bilinear. For a nonzero output covector w, let M_w be its contraction with B. Every planted output covector has rank two. A rank-two alternating form over GF(2) has a two-dimensional row plane, with three nonzero elements. Pick a,b in that plane as product input covectors; subtract the product (including its diagonal linear contribution in the observed coordinates). The linear remainder must equal c+d for two distinct basis covectors c,d. Require independence of a,b,c,d and the output w except when w is itself one input. Store each gate as a dependency set. Remove candidates whose options all depend on removed candidates. DFS chooses independent covectors and satisfies gate dependencies, preferring the selected gate with fewest feasible extensions. The full selected basis is checked by direct gate fitting against the transcript, then tested independently on the entire state space.

| Counter/root | Min | Mean | Max |
|---|---:|---:|---:|
| Rank matrices scanned | 4095 | 4095 | 4095 |
| Rank-two candidates | 32 | 80.625 | 224 |
| Surviving candidates | 12 | 13.75 | 34 |
| Initial gate options | 23 | 193.15625 | 1678 |
| Surviving gate options | 12 | 16 | 82 |
| Option scans (guided) | 790 | 5565.53125 | 31120 |
| DFS attempts | 5 | 7.734375 | 13 |
| DFS merge rank checks | 11 | 21.453125 | 64 |

No DFS caps reached. Guided preprocessing includes rank enumeration for all arms, including random. The random baseline rejects every basis at its first output (256 validation rows/root, zero option scans); it is weak and cannot assess cost competitiveness against structured low-rank alternatives. The DFS count excludes the substantial algebraic preprocessing. Counters are not FLOPs or token budgets.

## Replay

From repository root with Node.js 18+:

    node experiments/lt_mechscale_03/run.mjs > /tmp/lt-mechscale-03.json
    cmp /tmp/lt-mechscale-03.json experiments/lt_mechscale_03/receipt.json

The V8 core ran in 13090 ms; a fetched-source replay and receipt audit took 12985 ms. These environment-specific full-suite times are not per-arm compute budgets. Remote fetched replay byte-identical. Separate receipt audit: 1536 held-out edges, zero overlap with acquisition states, zero malformed outcome strings. Blob IDs: run.mjs 5f4193ef421d8e5514b987da3851ed059498ac4c; receipt.json 0c89a4540ce14d62108e0371b64eec4b9eb9cfca; PROTOCOL.md f6e9ca92e01fcda45a312d62366148dab52bd88b. Standalone Node wrapper and repository-wide tests pending.

Teacher directly evaluates bit gates, while learner obtains ANF from the transcript and independently evaluates inferred covector gates. They share parity and invertible-map utilities. Full-state noiseless oracle, known exact hypothesis class, fixed width, linear mixing and synthetic pseudorandom roots remain idealizations. Held-out later rollout states can revisit acquisition states. The finite audit is exact for these particular generated circuits; the pilot does not establish a general polynomial-time algorithm or a scaling law.

## LT-MECHSCALE-04

Measure whether the rank-two search can be replaced by a polynomial-time structural procedure in this class. The latent quadratic map is a set of coordinate-edge wedges; sums of edges can have rank two, including stars and four-cycles. Compare exhaustive covector scan with rank-two candidate generation by combinations of observed contraction planes and branch-and-bound rank constraints, using 8,12,16,20,24-bit instances. Freeze query budget and search caps; preserve failures. Separate the information cost of the dense 1+n+n(n-1)/2 oracle transcript from the algebra cost of recovering basis. Include a rank-filtered random independent-basis baseline and a plane-only constraint baseline to isolate the benefit of the linear remainder. Audit all small states, larger widths with exact ANF comparison and sampled rollouts. Add nondegenerate perturbations of the class and prospectively calibrated matched controls before confirmation. Then proceed to continuous learned recurrent circuits, where exact binary ranks will need a noise-robust analogue.
