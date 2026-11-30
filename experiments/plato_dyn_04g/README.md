# PLATO-DYN-04G: mutable functional graph transport

Executed exploratory CPU pilot: eight width-64 GRUs, seeds 340–347, 1,800 AdamW updates each, PyTorch 2.10.0+cpu. Dense supervision of graph edges and pointer; base training includes all 256 four-node functional graphs. Calibration uses 192 topologies, and 64 are held out of transport fitting (sum of four successors modulo four equals zero). Initialization-write order partitions separate training, calibration and test prefixes. There are 4,608 calibration rows and 1,536 rows in each test split. Four independent model dyads, eight directed patches; repeated cases are not independent replicates.

## Reproduce

    python experiments/plato_dyn_04g/test_oracle.py
    for seed in 340 341 342 343 344 345 346 347; do
      python experiments/plato_dyn_04g/run.py --out ./plato04g-output --seed "$seed"
    done
    python experiments/plato_dyn_04g/run.py --out ./plato04g-output

Oracle qualification: three tests passed, including all 21,504 state-action transitions. Actual model inference is performed by a recurrent cell given only the operation token; FOLLOW supplies no destination. Source and recipient have equal initial pointers and differing true traces within two follows. The mutation arm rewrites an edge guaranteed to change the donor path, using oracle state for case construction only. All arms receive identical suffixes. Full trace correctness is the primary endpoint; final correctness is additionally evaluated on cases where the final donor and recipient answers differ. Native competence requires correct source and target donor traces and correct recipient factual trace. Decode, alignment and encoder fitting use calibration rows only. Oracle reconstruction arms are privileged reference controls. The joint-centroid arm abstains outside its calibration support.

## Result on calibration-held-out topologies

| Mutation | Follows | Native | Ridge | Additive semantic | Pairwise semantic | Procrustes |
|---|---:|---:|---:|---:|---:|---:|
| No | 2 | 12288 | 12285 | 12258 | 12288 | 12253 |
| No | 4 | 12282 | 12274 | 12228 | 12288 | 12190 |
| No | 8 | 12282 | 12255 | 12126 | 12282 | 11886 |
| Yes | 2 | 12286 | 12285 | 12257 | 12288 | 12236 |
| Yes | 4 | 12283 | 12279 | 12236 | 12283 | 12176 |
| Yes | 8 | 12255 | 12247 | 12178 | 12265 | 11936 |

Denominator: 12,288 per cell. Pairwise semantic reconstruction uses decoded one-hot variables plus pairwise products. All five semantic labels decode correctly in every held-out source case. Its primary endpoint advantage over ridge is +18 traces, with dyad differences +8,+4,+2,+4. This is a near-ceiling exploratory effect; no independent root-level significance claim. The oracle factorized arms give the same counts as decoded arms. At mutation depth eight, pairwise reconstruction recovers 12,199/12,205 native-competent traces; ridge 12,184/12,205. Final contrast correctness is 9,555/9,568 versus 9,543/9,568. Joint centroid coverage is zero on held-out topologies. Pointer-only recovers 565/12,288 full traces, shuffle 1,852, unpatched 0.

Geometric defect is RMS latent discrepancy normalized by target calibration activation RMS about its mean. For the primary cell, one-step / eight-follow-plus-write defect: ridge .477/.920; Procrustes .536/.881; additive semantic .386/.774; pairwise semantic .404/.786; PCA rank 15 .400/.682. The low-defect PCA map has 11,953/12,288 trace success. This metric is not a reliable proxy for causal behavior in this experiment. The map is fit on initialization endpoints, and subsequent FOLLOW states can leave that distribution. No full latent conjugacy is established.

## Next: PLATO-DYN-05

1. Repeat on attention cells and final-answer supervision. Compare dense, intermediate pointer-only and final-pointer-only objectives at matched CPU budgets; keep native failures and report competent subsets.
2. Add six-node graphs, and a topology-disjoint training condition. Track every intermediate training topology, including mutations: if the intended holdout is never-exposed, enforce the restriction on every graph state in every training episode. Distinguish initial-only holdout from never-exposed graph holdout.
3. Fit maps at independently sampled stages (after writes, after FOLLOW, after edge rewrites), test stage transfer and independent transition-aligned fitting. Freeze rank/regularization selection before confirmation.
4. Add quotient-directed patches using decoded graph and pointer, plus a smaller equivalence class induced by the permitted future action language. Compare explicit graph reconstruction, pairwise semantic reconstruction, and continuous maps under matched information and calibration access. Use exact partition refinement for four-node finite states; distinguish behavioral trace equivalence from latent proximity.
5. Include unknown mutation locations, multiple rewrites, delayed pointer queries, and fresh dyads/splits. Compare exact trace accuracy and selective routing/calibration; quantify decoder failure versus encoding failure and recurrent continuation failure. Composition through an independent third model must be assessed on verified trajectories and a calibration-supported latent subspace.

No pretrained LLM transfer, attention architecture replication, repository CI, or base-training topology generalization was verified in this pilot.
