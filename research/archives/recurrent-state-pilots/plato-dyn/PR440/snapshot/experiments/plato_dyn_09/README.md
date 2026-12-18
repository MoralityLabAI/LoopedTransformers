# PLATO-DYN-09: permutation-aware certificate transport

Executed CPU screen. 16 factorial cells: n=20/40, planted Hamming distance 1/4/8/n/2, replacement count n/5 or 2n/5. Each cell contains 8 validation and 16 test roots. Each parent and child shares clauses satisfying both planted witnesses; replacements invalidate the parent. The child is randomly renamed. Exact correspondence is privileged metadata. The anchor arm receives an unchanged renamed parent formula, while the heuristic sees only the original parent and modified child. This is a related planted distribution, not a general graph-isomorphism or SAT benchmark. All 384 child formula keys are distinct. The factorized training set uses a separate seed; neural test cases reuse the factorial test roots across four directions (two dyads).

## Replay

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmark.py --out factorial.json
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python slots.py --out slot-output
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python slots.py --out slot-output --eval
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python qualify.py --out qualify.json

Dependencies: NumPy, SciPy 1.17.0, PyTorch. No GPU. The optional training-witness return flag was added after the factorial run; default generator behavior is unchanged. Timings and serialized weight hashes may differ across builds. Archive includes per-root success/cost receipts and four checkpoints; actual satisfying assignments are verified at runtime, not stored in receipts.

## Results

256 test roots: cold 106, unmapped 105, random map 109, known map 205, local signature 203, graph match 205, verified anchor 205. Cold/graph match scores 13385/6411. Graph match recovers 7648/7680 variable identities and 246 complete maps. Anchor recovers all 256. Search CPU time cold .249 s, graph match .157 s, but graph alignment adds 1.475 s; no measured speedup. Known correspondence and anchor have additional information. HiGHS MILP solved 256/256 under separate node/time caps (64 nodes, .25 s each; total 6.55 s wall); work units differ. No installed CDCL backend.

At 40 variables, pooled across replacement counts, planted distances 1,4,8,20: cold 8,7,8,8; transported 32,32,29,6 (32 roots per distance). Planted witness distance is not necessarily nearest satisfying assignment distance. Fixed clause density and near-certificate construction matter. Validation chooses all 64 scores for warm search; equal 32/32 split solves 192/256. The time cost of alignment is included in the allocation receipt but excluded from the candidate-score budget.

Four factorized slot models (seeds 920–923, width 12, 180 updates, 512 training roots at n=20) use explicit learned bit embeddings, shared clause messages and two rounds of recurrent update. Each variable has a dedicated slot, and variable permutation is an explicit operation; this is an architectural positive control. Calibration uses both bit values in independent random certificates and fits a shared ridge map, with separate random-pair control. Known-map bit decoding 30720/30720, inferred-map 30632/30720. Max observed permutation equivariance discrepancy 0. Native/known/inferred latent proposals each solve 823/1024 after bounded local search, versus actual parent 820/1024 and shuffled transport 629/1024. Native proposal 25560 scores vs parent 25500. Exact packed bits remain a smaller and simpler memory than learned embeddings. No end-to-end neural cost advantage. A rank-one semantic code with two embeddings is not evidence of general neural conjugacy.

## Exact qualification

For bijection p on variable indices, rename literal signs unchanged and carry assignment by y[p(i)]=x[i]. Each literal has identical truth value under transport, hence satisfaction is invariant. For a consistent partial assignment a, residual restriction commutes with renaming: R(pF,pa)=pR(F,a), modulo clause/literal order and duplicates. Consecutive maps compose by ordinary function composition. This permits exact certificate or residual-cache reuse when the bijection is established. Under approximate matching, the target verifier must check every proposed witness; overlap alone is not an isomorphism proof.

128 formula permutation-composition checks, 8192 exhaustive assignment checks, 3072 sampled prefixes and 55216 exhaustive compatible extensions passed. The deliberately symmetric anchor fixture abstains. These checks are finite qualification, not a Lean kernel proof.

## Remaining gates

Actual modern incremental CDCL, variable-permutation canonicalization for ambiguous anchors, amortized alignment over independently sampled children and families, full runtime accounting, hidden transition systems, native Lean proof-state transport and native Baby Goblin. No CI or Lean replay performed. Next: compare structural reuse with a verified graph/certificate bank under amortized cost and partial correspondences; move to proof states where checking is cheaper than constructing a witness.
