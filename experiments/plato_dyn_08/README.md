# PLATO-DYN-08: certificate-guided verified search

Executed CPU pilot, extending DYN-07 from functional graphs to planted 3-SAT repair. This is a synthetic SAT certificate task, not native Lean proof repair or Baby Goblin inference.

## Replay

    OPENBLAS_NUM_THREADS=1 python search.py --out search.json
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python latent.py --out .
    OPENBLAS_NUM_THREADS=1 python qualify.py

Dependencies: Python, NumPy, PyTorch (2.10.0+cpu in the executed latent run). No GPU. The archive contains both toy model weights, source, raw per-case counts, split digests, independent qualification and summary. Raw receipts record success, budget units and initial violations where relevant, not the actual satisfying assignments. Every returned successful assignment is checked at runtime by the independent reference verifier. Time fields and serialized weight hashes may differ on replay.

## Design

For each root sample a parent assignment and three child witnesses, each differing from it in four bits. Sample shared clauses satisfied by all four assignments. Parent-only clauses are replaced by clauses satisfied by the selected child witness and violated by the parent. Formula order is shuffled on a Python list before conversion to NumPy; an initial NumPy-row shuffle attempt failed the oracle assertion and was corrected before accepted runs. No planted child witness enters test search or activation mapping. The near-certificate construction is intentionally favorable to related certificate reuse. The larger screen fixes Hamming distance at four, so relative perturbation size decreases with variable count.

At 20 variables, 84 clauses, eight replacements: train/cal/val/test roots 768/256/128/256, three children each. All 5632 parent/child formula keys across splits are distinct. Calibration reuses each parent certificate three times. At 40 variables, 168 clauses, sixteen replacements: new seeds, 64 validation and 128 test roots. No latent model trained at 40 variables.

The local-search arms use identical per-child seeds, 64 full-formula scores, including every speculative flip. Retrieval chooses maximum clause overlap from the bank of that split's existing parent formulas and their verified certificates; wrong-root retrieval excludes the true parent. Parent retrieval cost and certificate construction cost are outside the search budget. Retrieval found the true parent on every case. The 64-node DPLL screen uses fixed frequency-based variable choice, random or parent-hinted polarity, and optional canonical residual cache across sequential siblings of one root. Cache only completed SAT/UNSAT residuals; UNKNOWN is never cached. A cache hit counts as a node. DPLL node counts and full-formula score counts are different work units. CPU search timings exclude retrieval and latent encoding overhead.

## Test results

| Arm | 20 variables, n=768 | 40 variables, n=384 |
|---|---:|---:|
| Cold local search | 540 | 122 |
| Parent / retrieval | 729 | 381 |
| Wrong-root retrieval | 557 | 106 |
| Cold DPLL | 768 | 378 |
| Parent DPLL | 768 | 377 |
| Parent DPLL + cache | 768 | 377 |

Cold/parent local-search score counts: 29685/12590 at 20 variables; 22463/5769 at 40. DPLL cold/parent/cached node counts: 8319/7229/7229 at 20; 8605/7544/7543 at 40. Cache hits 81/72, little additional benefit. Parent-minus-cold root-cluster bootstrap (10000 draws, descriptive) +24.61 pp [21.22,27.99] at 20 variables; +67.45 pp [62.50,72.14] at 40. Each root's three children are correlated. This is not evidence of general SAT scaling or advantage over modern CDCL solvers.

## Residual quotient

For a consistent assignment prefix p, let R(F,p) remove satisfied clauses and delete false literals from the remaining clauses; canonicalize literal and clause order and remove duplicates. For every extension z of p, F(z) iff R(F,p)(z). Thus a cached residual witness can be lifted into the original problem by retaining the prefix. Equal canonical residuals give a sufficient syntactic quotient, not necessarily the coarsest semantic quotient. Independent brute-force checks on 128 six-variable formulas (108 SAT, 20 UNSAT), 4096 sampled partial states (2989 distinct residual keys within formulas), and 75897 extension checks passed. No Lean kernel claim.

## Latent repair screen

Two width-64 GRUs, seeds 820 and 821, 240 AdamW updates, batch 64, trained on 2304 child examples. Encoder reads position/bit tokens of the parent certificate. Child formula encoder pools clause embeddings, then runs four GRUCell steps; target witness bit BCE plus parent reconstruction auxiliary BCE. Freeze weights; fit ridge, orthogonal, shuffled, and bit decoder on calibration parent encodings only. All neural arms resume actual recipient inference with the same child formula, then pass its final thresholded candidate to the same verified 64-score local search. Semantic replay decodes the parent and re-encodes it with the recipient. Unpatched is an unrelated parent activation from a cyclic root shift; self patch matches native receipts exactly. This is verified candidate success on an intervention, not a strict answer-contrast test because many satisfying assignments may exist.

Test directed rows n=1536 (768 children, two directions of one dyad): parent 1458; decoded parent 1354; ridge 1329; semantic replay 1313; orthogonal 1307; native 1306; shuffled 1203; unpatched 1195. Native direct proposal valid on 6, ridge 2. Complete decoder correct 3/1536; bit accuracy 24864/30720 (80.94%). Parent search calls 25180; native 36662; ridge 36022. Direct parent certificate is a stronger, cheaper reference in this toy domain. No native competence gate reached or causal generalization claim. No measured end-to-end speedup.

## Next gate

Improve representation fidelity before scaling: explicit factorized memory, permutation-aware repair features, matched-budget CDCL and local search, variable-distance and mutation-size factorial, independently generated hard non-planted instances, root-disjoint eight-seed confirmation. Test proof-state reuse with native Lean verifier and typed prefix lifting. The hidden transition system and native Baby Goblin intervention remain unexecuted. No CI or Lean replay was performed.
