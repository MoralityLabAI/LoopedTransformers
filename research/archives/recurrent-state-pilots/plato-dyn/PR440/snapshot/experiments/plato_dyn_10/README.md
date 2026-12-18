# PLATO-DYN-10: amortized structural intelligence

Executed CPU-only DYN-10A/B/C/D/E/G synthetic benchmarks; no new neural training. Native Lean proof-state transport is blocked by unavailable Lean compiler/runtime.

## Replay

From this directory, with NumPy and SciPy 1.17.0:

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    export PYTHONPATH=../plato_dyn_09:${PYTHONPATH:-}
    python reuse.py --out reuse.json
    python signed.py --out signed.json
    python hidden.py --out hidden.json

The standalone archive bundles the unchanged DYN-09 benchmark.py dependency; the PYTHONPATH export is optional there. All successful assignments and plans are checked at runtime; full witness assignments and action lists are not saved in receipts.

## Results

48 test families and 16 validation families, 40 variables, 168 clauses, 16 replacements, planted Hamming distances 4/8, 1472 distinct canonical formula keys. Each family has a parent certificate, a separate setup child in namespace B, a separate bridge child in C, 16 test children in B, and four drift children in C. Reject planted child witnesses that would violate more than 16 original clauses; every replacement is satisfied by the child witness and violated by the parent. Target witnesses are not passed to search. Family identity and parent certificate are given. Ground-truth permutations are reserved for oracle arms and evaluation.

| Stable namespace | Success /768 | Scores | CPU s |
|---|---:|---:|---:|
| Cold | 166 | 46075 | 0.8291 |
| Fresh alignment | 712 | 18584 | 6.1577 |
| Cached | 710 | 18696 | 0.9665 including 0.3562 setup |
| Known map | 712 | 18560 | 0.6061 |

Every local-search arm uses the same case seed and a 64-score budget. Cached total CPU includes setup and JSON round-trip and excludes optional overlap checking. Generation, parent certificate acquisition and unrelated-bank retrieval are outside the timing. Cached total CPU is 16.6% above cold, but 6.37x below fresh matching. Family-cluster bootstrap (10000 draws, seed 100111) cached minus cold +70.83 pp, descriptive interval [66.67,75.00]. All 48 families improve. Setup map correct 1918/1920 identities, 47/48 complete maps. Partial transfer 10/20/30 bits yields 282/383/540 successes, using incident overlap support for ranking and cold bits elsewhere.

Third namespace: direct bridge 190/192, composed bridge 189/192, fresh 190/192, known 190/192, stale 41/192, cold 45/192. Direct bridge map recovers 1920/1920 variable identities, composed 1910/1920. Each composed map uses two separately inferred correspondences. Cached entry stores parent digest, namespace, certificate and inferred permutation; JSON persistence only, no authenticated external service.

Validation chooses overlap cutoff 2 (smallest maximizer of class-balanced accuracy). Perfect validation separation, but test accepts 18/192 drift cases and all 768 stable cases. Gate solves 710 stable and 177 drift, total CPU 2.8815 s with setup/checks. Overlap is a heuristic, not proof of namespace identity. No posthoc cutoff change.

## Signed transport

Represent literal pairs by graph edges; refine colors jointly with clause incidence. Accept a unique consistent signed permutation only after checking the canonical renamed formula equals the target. All 192 exact unchanged-anchor cases recovered across n=6,20,40; 8192 assignment checks and 192 composition checks passed; symmetric fixture abstained. If y[pi(i)]=x[i] XOR e[i], literal truth is preserved by flipping polarity. Composition is (rho composed with pi, e[i] XOR d[pi(i)]). Finite qualification, no Lean kernel claim or completeness claim for all isomorphisms. Signed matching of mutated formulas remains open.

## Hidden transition discovery

64 independent 32-state environments, three deterministic action permutations, 24 random start/goal episodes. Budgeted BFS retains discovered edges. At episode 16, eight entries of one action permutation are changed and snapshot change is announced. Persistent cache invalidates; stale control deliberately retains previous evidence.

| Arm | Verified success | Discovery queries | Invalid proposals |
|---|---:|---:|---:|
| Cold (1536) | 1073 | 40531 | 0 |
| Persistent (1536) | 1482 | 12236 | 0 |
| 96-query reference (1536) | 1529 | 71553 | 0 |
| Stale (512) | 370 | 0 | 139 |

Cold/persistent budget 32 queries per episode; reference budget 96 permits querying all edges but is not a preloaded solver. Seven reference failures are unreachable pairs. Verification uses the full table and is outside discovery query budget. No network overhead, noisy observations or inferred version change. The persistent planner uses 69.81% fewer discovery queries. No shortest-path claim for incomplete evidence.

## Native proof-state gate

Collect disjoint families of actual Lean goals, verified proof terms and typed local-context correspondences. Begin with alpha-renaming and dependency-preserving telescope transport; account for universe levels, implicit arguments and local hypotheses. Compare cold tactic search, retrieval, verified transported term and abstaining partial-map repair at equal tactic/heartbeat budgets. Replay each candidate in the target context and retain kernel failure receipts. No sorry or trust expansion. Stage in MathCan after checking pinned toolchain. Native compiler, Baby Goblin adapters, CDCL, actual external persistence, unannounced version change, signed mutation matching and CI remain outstanding.
