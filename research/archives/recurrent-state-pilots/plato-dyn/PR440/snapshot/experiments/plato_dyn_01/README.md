# PLATO-DYN-01: functional transport of recurrent computation

Status: executed exploratory CPU pilot. This is a four-state register task with per-step supervised training; it does not establish transfer of language reasoning or general model conjugacy.

## Reproduce

From the repo root, with PyTorch installed:

    python experiments/plato_dyn_01/run.py --out /tmp/plato-dyn-replay.json

Defaults: 3 independent initialization/data-order seeds (17–19), 24-wide shared recurrent attention cell, 400 AdamW updates each, 1 CPU thread, 96 examples per update. The finite prefix space is partitioned into 3072 training, 512 calibration, 512 held-out prefixes. The test donor and recipient have distinct oracle states. Three XOR-only suffix operations preserve the state distinction. The full donor state is patched into the target model; oracle answers are evaluated after the suffix. Test roots and models are reused across directed pairs, so pooled counts are descriptive.

## Executed receipt

PyTorch 2.10.0+cpu, wall time 12.99 s, 6 directed pairs, 393 counterfactual cases per pair.

| Arm | Correct / 2358 | Mean normalized one-step defect |
|---|---:|---:|
| Native donor | 2358 | — |
| Ridge | 2358 | 0.146027 |
| Procrustes | 2355 | 0.266691 |
| Random rotation | 658 | 1.333141 |
| Identity | 649 | 1.403070 |
| Shuffled fit | 565 | 1.227291 |
| Mean | 565 | 0.933986 |
| Unpatched recipient | 0 | — |

Source native: 2357/2358; recipient factual: 2358/2358. See receipt.json for pair-level counts.

The defect is the RMS difference between mapping after a source step and applying a target step after mapping, divided by native donor activation RMS about its mean. The mean arm illustrates why geometric error alone is insufficient.

## Next locked experiment

1. Train on final labels only and compare with per-step auxiliary labels.
2. Add explicit semantic-class centroid transfer as a strong baseline. Add a matched-state, different-history control; require transfer of history-dependent information beyond the four-class state where the task requires it.
3. Disjoint root families, independent data splits per seed, no test-based choice of map or rank. Keep all failed fits. Repeat with 8 fresh seeds; treat model seeds as the primary unit of uncertainty.
4. Vary widths (32/64/128), training compute, suffix lengths (1/2/4/8/16), calibration sizes and PCA rank. Test rank 1/2/3/4 before larger ranks; the finite semantic state is small.
5. Add pointer chase with novel graph structures, bounded Dyck stacks, multi-register copy/overwrite, and variable-length planning. Test out-of-distribution depths.
6. Fit independent A→B, B→C, A→C maps and measure direct/composed patch outcomes. Cycle error must be reported on the supported subspace rather than demanding full-space identity.
7. Only after passing the above gates, move to existing LDT/TRM and pretrained language model adapters. Register raw per-root outcomes, paired controls, hashes, CPU/RAM costs and frozen evaluation protocols.

## Interpretation

Ridge and orthogonal transport transfer a trained finite-state task with near-ceiling performance in this exploratory run. A shared class code or other small task bottleneck can explain the result. Test functionally richer state before claiming a common computational geometry.
