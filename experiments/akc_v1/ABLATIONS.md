# Five-seed ablations

Entries show means ± sample SD across model seeds. Each seed weights eligible families equally. Empty denominators are excluded. Retrieval uses 64 candidates per family.

## Embedding migration at loops 1→2

| Map | Recall@10 | MRR | nDCG | Neighbor overlap | CKA above null mean |
|---|---:|---:|---:|---:|---:|
| centered | 0.865 ± 0.045 | 0.601 ± 0.045 | 0.690 ± 0.036 | 0.507 ± 0.032 | 0.662 ± 0.030 |
| scaled | 0.867 ± 0.037 | 0.615 ± 0.042 | 0.700 ± 0.034 | 0.507 ± 0.033 | 0.662 ± 0.030 |
| ridge | 0.873 ± 0.019 | 0.664 ± 0.023 | 0.738 ± 0.019 | 0.589 ± 0.022 | 0.720 ± 0.025 |
| pca | 0.820 ± 0.040 | 0.512 ± 0.065 | 0.620 ± 0.052 | 0.500 ± 0.036 | 0.661 ± 0.034 |
| local | 0.755 ± 0.048 | 0.403 ± 0.021 | 0.534 ± 0.018 | 0.474 ± 0.026 | 0.653 ± 0.035 |

## Exact donor success on discordant pairs

| Intervention | Same model, different loop | Earlier checkpoint | Independent model |
|---|---:|---:|---:|
| pca | 0.325 ± 0.023 | 0.313 ± 0.010 | 0.316 ± 0.017 |
| scaled | 0.330 ± 0.014 | 0.332 ± 0.013 | 0.324 ± 0.017 |
| shuffled | 0.210 ± 0.007 | 0.218 ± 0.006 | 0.219 ± 0.019 |
| rotation | 0.208 ± 0.017 | 0.210 ± 0.008 | 0.220 ± 0.012 |
| donor_self | 0.330 ± 0.019 | 0.330 ± 0.019 | 0.330 ± 0.019 |
| self_swap | 0.192 ± 0.008 | 0.192 ± 0.008 | 0.192 ± 0.008 |
| untouched | 0.192 ± 0.008 | 0.192 ± 0.008 | 0.192 ± 0.008 |

## Independent-model transport by fixture

| Family | Discordant pairs per seed | PCA | Shuffled | Donor self |
|---|---:|---:|---:|---:|
| boolean_repair | 61 | 0.348 ± 0.037 | 0.052 ± 0.045 | 0.443 ± 0.061 |
| pointer_chase | 53 | 0.158 ± 0.045 | 0.072 ± 0.045 | 0.155 ± 0.031 |
| storyworld | 4 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| boundary_factor | 56 | 0.257 ± 0.016 | 0.250 ± 0.000 | 0.221 ± 0.071 |

## Structured training

| Arm | Composition exact | Effective rank | Keep on invariant | Twin exact on changed | Rare pair failure | Reached 80% / 20 | Steps among hits | Collapse count |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ordinary | 0.397 ± 0.026 | 6.559 ± 0.296 | 0.757 ± 0.066 | 0.324 ± 0.064 | 0.909 ± 0.045 | 5 / 20 | 10.0 | 1 |
| anna | 0.403 ± 0.044 | 5.647 ± 0.379 | 0.746 ± 0.049 | 0.256 ± 0.104 | 0.927 ± 0.052 | 5 / 20 | 10.0 | 4 |
| anna_separation | 0.401 ± 0.041 | 6.019 ± 0.295 | 0.724 ± 0.035 | 0.317 ± 0.064 | 0.918 ± 0.059 | 5 / 20 | 10.0 | 1 |
| anna_consistency | 0.400 ± 0.051 | 5.648 ± 0.351 | 0.765 ± 0.031 | 0.268 ± 0.098 | 0.918 ± 0.059 | 5 / 20 | 10.0 | 3 |

Rare changed-label pairs per seed on retrieval were boolean_repair 11, pointer_chase 9, storyworld 0, boundary_factor 0.
The archive retains the validation curves, every layer pair and control, and the individual oracle predictions.
