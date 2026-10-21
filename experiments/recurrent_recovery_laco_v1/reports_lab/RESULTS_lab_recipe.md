# Re-run with the LaCo reproduction's own recipe (laco-lab, Qwen3-0.6B-Base `runs/c06/pe`)

Recipe: layers 15-19 collapsed into one (m=4, 24 layers left, merge mode `last`, norms `base`, qk-norm `base`), taken verbatim from
`laco-lab/runs/c06/pe/laco_recipe.json` (jev-qwen branch `add/laco-lab-layer-compression`, commit in `manifests/laco_lab_c06_pe.source_commit.txt`),
applied to the same task-tuned teacher. FLOPs-matched baselines use shorter collapses from the *same* group (m=3, m=2; derived, not from the lab).
Same settings as the first study: 800 steps, 8 loop adapters of rank 16, C matched to 2.7M parameters. Seed-1 repeats of C and D are included.
Tables: `tables.md`, figures: `figs/`. (The "latency" column is noisy: the GPU was shared.)

| | B | C (matched) | C seed 1 | D T=1 | D T=2 | D T=4 | D T=8 | D T=2 seed 1 |
|---|---|---|---|---|---|---|---|---|
| text KL to teacher | 0.925 | **0.332** | 0.337 | 0.483 | 0.480 | 0.551 | 0.975 | 0.487 |
| ARC/PIQA acc_norm | 0.502 | 0.521 | 0.513 | 0.495 | 0.499 | 0.497 | 0.443 | 0.510 |
| algorithmic ID, direct | 0.104 | 0.447 | 0.430 | 0.379 | 0.400 | 0.377 | 0.232 | 0.387 |
| algorithmic LONG, direct | 0.045 | 0.049 | 0.049 | 0.051 | 0.053 | 0.047 | 0.049 | 0.051 |
| algorithmic ID, scratchpad | 0.021 | **0.705** | 0.711 | 0.539 | 0.564 | 0.539 | 0.332 | 0.559 |

The conclusions of the first study hold with the lab's recipe:
- Extra loops do not help: D is flat or worse from T=1 to T=4 and clearly worse at T=8; untrained repetition (E) is destructive (text KL 0.92 -> 1.18 -> 3.7 -> 8.5 for T=1,2,4,8).
- At matched parameters C beats D on text KL (0.33 vs 0.48), direct accuracy (0.45 vs 0.38-0.40) and scratchpad accuracy (0.71 vs 0.54-0.56); the gaps are several times the seed-to-seed spread
  (C seeds differ by 0.005 KL / 0.017 accuracy; D seeds by 0.012 KL / 0.013 accuracy).
- At matched FLOPs real layers win: m=3 (FLOPs of D T=2) + LoRA gets KL 0.21, ARC/PIQA 0.53, LONG direct 0.13; m=2 (FLOPs of D T=3) gets 0.13 / 0.57 / 0.17 (teacher LONG: 0.166), against D T=2/T=3-4 at 0.48-0.55 / 0.50 / 0.05.
- This recipe is harsher on the untrained pruned model (B: KL 0.92, direct 0.10) than the 7-layer range found by my own search (KL 0.76, direct 0.33), so recovery fractions are larger for every method, but the ordering is unchanged.
