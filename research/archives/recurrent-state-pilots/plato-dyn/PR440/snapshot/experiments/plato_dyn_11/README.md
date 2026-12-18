# PLATO-DYN-11: persistent research memory

Executed CPU-only synthetic benchmark. No native LLM or Lean run. Dependencies NumPy 2.3.5, SciPy 1.17.0.

## Reproduce

From this directory:

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    export PYTHONPATH=../plato_dyn_09:${PYTHONPATH:-}
    python bank.py --out bank.json
    python memory.py --out .
    python qualify.py --base .
    python export.py --out model_train.jsonl

The standalone archive bundles the unchanged DYN-09 benchmark.py dependency. Raw receipt hashes and aggregate results are in summary.json; raw data is in the archive, not the commit. Timing fields may change on replay.

## A/B: unrelated bank and signed mutation

32 bank + 16 absent validation parents; 64 bank + 32 absent test parents. Independent seeds 11101/11102, disjoint canonical formula keys, 32 variables, 134 clauses, planted bit distances 4/8, clause replacements 8/16. Random variable permutation and polarity inversion. Fingerprint unsigned co-occurrence graph via sorted degrees, eigenvalues and diagonal of squared adjacency. Shortlist four, align using unsigned features and linear/FAQ quadratic assignment, infer polarity via matched unsigned clause triples, select by signed overlap. Witnesses are used for generation/verification only. Validation cutoff 97. Present test: top1 30, top4 51, correct chosen parent 50, exact signed map 45, accepted 47; known signed map 53/64 solutions, known-parent inferred 49, gated retrieval 42, cold 31, random bank 18. Absent cases all rejected (32/32), then cold 13/32. Gated CPU 1.51 s present vs cold .068 s; alignment overhead exceeds savings. Parent bank construction and certificate acquisition excluded. Heuristic, not exact correspondence proof or general SAT performance.

## C/D/E: version-blind evidence repair

32 states, three deterministic action permutations, 32 episodes, hidden changes of 4/8/12 entries in one action at episodes 7/15/23. Controller receives start/goal and live queries, no version signal. Snapshot fixed inside episode. All live discovery/audit/verification calls charged to 32-query cap. Four queries reserved heuristically during search. Cache hints are checked with fresh evidence before accepting a path; mismatches update individual edges or trigger full cache flush. All accepted paths independently replayed. Failure is abstention, not unreachable proof.

48 test roots, 1536 episodes/arm: cold 972 successes/37019 queries; flush 1425/19165; selective unbounded 1508/9556 (474 invalid intermediate proposals detected); expiry after three episodes 1484/29726. Observation-recency cache16 1005/36764, cache48 1321/34236; frequency48 1413/34488. Code's lru name is observation-recency, not last-access LRU. Caps apply to persistent cache, not separate transient fresh evidence. Maximum distinct edges 96. Shared roots across arms.

## F/G: learned audits and exchange

Logistic predictor fits 921 training rechecks with only 11 positive stale observations; features observation age, action, access count, recent observed mismatches (zero at preplanning audit). Independent validation picks 0/2/4 audits. Fixed two-audit test: learned 1327/35501, oldest 1303/35484, random 1333/35435. Learned does not beat random. Sparse positives and policy-selected observations limit the risk model. Two alternating agents with 48 entries each: isolated 1301/34449 vs exchange 1316/34578 with 11886 packets. Prior peer acquisition charged in campaign total. Up to eight newer hints per episode; digest detects accidental corruption, not authenticity or freshness. Accepted paths still use live evidence. No actual network timing or adversarial peers.

## H: train-only causal rollouts

Raw successful-only export: 892 records from seeds 112000..112031, 2388497 bytes, 19233 query events and 2492 verified path edges. Independent qualification checks all 23040 test arm/episode receipts and replays 19678 accepted plans (54999 edges). Causal projection replays all 1024 training episodes, includes 892 verified plans and 132 abstentions, captures prior observed cache before episode, records 22948 query actions plus environment observations, excludes generator seed and snapshot digest from model input. Mask environment observation tokens from agent-action training loss; exclude group metadata from model prompts. Keep root group isolation. Do not interpret abstention as impossibility. 6263073 bytes; no tokenizer count or actual training-corpus ingestion yet.

## Remaining

Larger and cheaper certificate bank, amortized alignment, learned audit curriculum with more stale examples, partial observability/noisy queries, authenticated cross-agent evidence, native Lean and Baby Goblin integration, CDCL and CI. No network or end-to-end model speed claims.
