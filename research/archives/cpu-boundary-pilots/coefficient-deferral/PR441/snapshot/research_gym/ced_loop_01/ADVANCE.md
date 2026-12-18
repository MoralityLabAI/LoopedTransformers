# CED-LOOP-02 / 03 qualification and online budget receipts

## CED-LOOP-02

Run from repository root:

```sh
python research_gym/ced_loop_01/checkpoint_probe.py
python -m research_gym.ced_loop_01.checkpoint_probe --snapshot PATH_TO_VERIFIED_SNAPSHOT --visit 6 --threads 2 --theta 0.15 --out runs/ced_checkpoint.json
```

First command requires CPU PyTorch only. Second command uses the pinned INK-ROUTE-01 loader, its pinned Transformers version, and the verified full checkpoint snapshot. No remote model code, network fetch, GPU or new weights. The actual checkpoint test is outstanding.

The hook ranks the native coefficients without changing surviving slot order. Dropped slots become the sentinel ID already supported by PackedExperts, with zero weight. Renormalized control restores the original total routed mass, including model-specific scaling. Five sequential arms: full, identity, native, renorm, full replay. One isolated expert visit is modified; upstream input hashes and sparse masks must match, with exact final-logit identity/restoration checks. Expected layer schedule is 6 pre-core visits, 3 x 12 core visits and 6 post-core visits, fail closed on mismatch. Per-projection logical packed payload counts are derived from actual completed projection calls and the safetensors header. Logical payload is not OS disk traffic; warmup, tracing overhead, cache state and OS I/O require separate profiling before latency claims.

Local CPU Torch 2.10.0+cpu synthetic contract passed 448 FP32/BF16 routing-row cases and four hook arms. This does not establish compatibility or numerical parity on the real checkpoint. Only single-visit intervention supported at present. Native routing must have distinct valid IDs, nonnegative finite weights, and positive total mass; otherwise fail closed.

Checkpoint probe Git blob df73f9f86285335894f752941d6f8cb4e1f0559c. Source SHA-256 45b039735e6ea28ae0647c90e7514147f4bba9729dfa341140172d97a497e178.

## CED-LOOP-03

```sh
python research_gym/ced_loop_01/online.py --roots 64 --target 3 --out runs/ced_online.json
```

Online controller observes prior cumulative spend, current route, and known horizon. A debt-adjusted threshold is clamped by feasibility: with remaining budget B and F future decisions, at least max(1,B-KF) and at most min(K,B-F) experts are selected. The exact quota follows by induction on the remaining horizon. This guarantee assumes known horizon and homogeneous expert-call units. It does not guarantee equal CPU time, equal bytes, or accuracy. No future routing trace is used for quota construction.

Pilot: 256 fresh development worlds (64 per family), paired across three router sharpness levels; 5,376 arm-world records and 64,512 step observations. 12,555 randomized feasibility checks passed. All strict arms spent exactly 36 calls per world. Controller gain 0.06 is a provisional design choice. Static threshold 0.153 was calibrated on 48 unlabeled worlds separate from evaluation.

| Sharpness | Static calls | Feedback calls | Quota calls | Fixed correct | Quota native correct | Quota renorm correct | Quota sham correct |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 46.3086 | 38.8359 | 36 | 160/256 | 136/256 | 150/256 | 111/256 |
| 1.0 | 36.1406 | 36.1719 | 36 | 164/256 | 160/256 | 158/256 | 112/256 |
| 2.0 | 27.2266 | 32.5195 | 36 | 152/256 | 156/256 | 152/256 | 118/256 |

Native vs renorm discordant outcomes (native-only / renorm-only): 8/22, 8/6, 4/0. Native vs fixed: 9/33, 8/12, 8/4. Adaptive allocation fails to consistently beat fixed allocation. Same masks for native and renorm within each world. The sham is equal-count random expert choice, not retained-mass matched. The rank-quality prior in the generator favors ranked routing; it cannot establish a trained-model mechanism. Shifts reuse roots and must not be counted as independent replicates.

Evidence: PILOT_ONLY. Independent unit family-specific world, 256 units; 5,376 paired arm-world observations, exposed development readout. Primary contrast quota native vs quota renorm; dose identical selected indices; provisional correctness floor 0.05; matched-sham floor and power preflight pending; six planned arm comparisons, no multiplicity-adjusted confirmation claim. Full raw receipt is reproducible via command above and distributed in the session archive, not committed as a 23 MB JSON.

Online source Git blob 34a29d03aff2b6c09cb494797f7b9b76b7cc3a97.
Source SHA-256 c2405b003f50bb261d95e80b26d5a0bed431bcfdcc86c5537692a1bf7eff70eb.
Manifest SHA-256 eb4ad5baafa6a4c72ccbacbe530b03eff5d3b1e431d1770bc997034b76e54927.
Raw receipt SHA-256 5ebb941d8ed28c5bd676e2ba95d738f4d52d9f4a33d1783360a0ae9be5fbe3b9.

Next: qualify live packed model single-visit parity before enabling whole-model skipping. For CED-LOOP-04 use an iterative task with independently valid early readouts; sequential mandatory transitions from the current synthetic gym cannot be dropped and called adaptive recurrent depth. Include fixed-depth/fixed-prefix and budget-matched random controls, separate CPU-time matching, and preflight on independent development roots before sealing confirmation.
