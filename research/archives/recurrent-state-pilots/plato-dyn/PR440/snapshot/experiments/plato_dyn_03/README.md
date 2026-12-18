# PLATO-DYN-03: held-out compositional register states

Executed CPU-only exploratory pilot, PyTorch 2.10.0+cpu. Independently initialized width-64 GRU cells (seeds 230–237), 1000 AdamW steps each, dense supervision. The GRU is a deliberately cheap recurrent memory proxy; it is not the DYN-02 attention cell.

## Replay

    for seed in 230 231 232 233 234 235 236 237; do
      python experiments/plato_dyn_03/run.py --out ./plato03-output --seed "$seed"
    done
    python experiments/plato_dyn_03/run.py --out ./plato03-output

Each process sets one PyTorch CPU thread. Original run used four parallel training processes under a 4 GiB container memory limit. Per-model training seconds and last-batch losses are in summary.json; evaluation took 3.91 s. No model weights are committed. The generated receipt contains hex bitmasks of per-case correct and competent outcomes. The local executed runner matches the Git blob recorded in the summary. Wall time will differ on replay.

## Split and intervention

Four 4-valued registers (256 joint states). Train on all joint states with first-write permutation indices 0–11, calibration on 192 states with permutation indices 12–17, and test on seen/held-out joint states with permutation indices 18–23. Map-held-out states satisfy sum(values) mod 4 = 0. Thus semantic states are held out of map fitting, not base network training. All per-register values occur in calibration. First four operations initialize the registers in random order, next four XORs produce the intended state. Calibration and test histories are unique and disjoint by construction. There are 1536 calibration prefixes and 768 cases in each test partition. Training also includes two random operations after the prefix.

Fit maps on paired calibration activations. At evaluation, choose two distinct query addresses and a distractor; pair with a recipient whose two queried values differ from donor. Transplant the donor state and read the first address via recipient readout, then apply a distractor overwrite and zero or more distractor XORs before reading the second address. Score both answers jointly. Suffix does not change the queried values. It is a retention test, not a graph traversal or general reasoning test.

The factorized arm decodes four independent categorical labels using a ridge probe, then reconstructs the target latent state with a calibration-fitted additive one-hot encoder. Oracle factorized substitutes the true test state and is privileged. Joint centroid uses the same decoded labels and abstains if that combination is absent from calibration; incorrect guesses may land in covered classes, hence nonzero held-out coverage. Abstentions count as failures in unconditional accuracy. Within-class shuffled ridge retains state semantics and disrupts alignment of specific histories. All ranks were fixed before evaluation and are reported, not selected on test.

## Findings

Held-out state accuracy, counts out of 6144 per arm (8 directed patches, four model dyads):

| Continuation depth | Native | Ridge | Within-class ridge | Procrustes | Decoded factorized | Oracle factorized |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 6144 | 6094 | 6111 | 6099 | 6143 | 6144 |
| 4 | 6140 | 6068 | 6085 | 6012 | 6143 | 6144 |
| 9 | 6044 | 5944 | 5976 | 5806 | 6090 | 6091 |

At depth nine, factorized scores 5849/5863 on the native-competent subset; ridge 5716/5863. Factorized beats ridge in every dyad, with pooled dyad differences of 44,22,27,53 successes at depth nine. The near-perfect decoder and oracle reconstruction suggest a denoising semantic bottleneck. Full joint centroid is almost always unavailable for held-out configurations. PCA rank 12 is far below the supervised factorized encoder despite the one-hot semantic space having only 12 independent coordinates. This suggests the principal variance directions need not isolate sufficient semantic features. It does not identify intrinsic task dimension or prove a general neural geometry result.

No inference treating 6144 rows as independent replicates. Test roots and splits are shared. No final-only supervision comparison in this pilot. The first nine continuation steps target only a distractor; future work should test arbitrary updates, fresh state partitions, seed-level generalization, recurrent attention cells and geometric commutation. CI has not been verified.

## Next experiment: PLATO-DYN-04G

Mutable directed graph with n=4 first, then n=6/8. State consists of a functional adjacency map, current pointer, and (later) a bounded stack or visited-set. Train from operation streams WRITE(u,v), START(u), FOLLOW (no externally supplied destination), and QUERY. FOLLOW must update the pointer inside the recurrent model; external code only computes the exact oracle and checks output. Train dense graph/pointer supervision first, final-answer-only as a second regime. For graph-state transport, patch before an independently sampled suffix that may rewrite an edge on the future path, then executes FOLLOW repeatedly. Select donor/recipient with equal initial pointers but distinct future oracle traces to eliminate a pointer-only explanation. Exclude graph topologies and histories from calibration; separate a stronger split excluding topologies from base training and map fitting. Use explicit graph-code factorized reconstruction (all successor labels plus pointer), pointer-only baseline, oracle graph-code ceiling, centroid with abstention, continuous maps and shuffled controls. Compare conditional and unconditional verified trace and final success. Compute one-step commutation and multi-step error on fixed held-out probes, reporting arbitrary graph mutation separately from distractor updates. Fit before test queries; report dyad effects and all failed native runs. Require a fresh confirmatory partition and independent seeds before general claims.
