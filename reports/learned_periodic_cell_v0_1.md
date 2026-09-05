# Learned periodic-repair cell v0.1

Completed and checkpoint-verified on 2026-09-04.

## Outcome

A **4,203-parameter, two-visit shared Transformer** learned the registered
periodic-group decision primitive exactly. A **4,427-parameter MLP** did too.
All three seeds (401, 419, 431) of both architectures passed every registered
gate and reproduced their predictions from saved weights.

| Measure, per seed | Shared Transformer | MLP |
|---|---:|---:|
| Exact local inputs | 59,049/59,049 | 59,049/59,049 |
| False accepts on unseen dense inputs | 0/58,848 | 0/58,848 |
| Synthetic full-grid repairs | 100/100 | 100/100 |
| Synthetic correct refusals | 30/30 | 30/30 |
| ARC fit tasks, all visible grids exact | 2/90 | 2/90 |
| Parameters | 4,203 | 4,427 |
| Mean training seconds | 4.914 | 1.019 |
| Maximum observed process RSS | 296,693,760 bytes | 289,992,704 bytes |

This is a successful learned primitive with exact finite-domain verification,
not general reasoning mastery or an official benchmark score. The MLP matches
the Transformer's results and trained faster here; no Transformer advantage is
established. These are small CPU timing observations, not a controlled hardware
or equal-FLOP comparison.

## What is learned, and what remains supplied

For each candidate periodic residue group, the model receives ten color counts,
each capped at two. The output is one of ten colors or REFUSE. Its target rule is:
emit color c only when that color has at least two observations and all other
colors have none; otherwise refuse.

Training covers all 201 distinct capped histograms with at most two active colors.
The ten supported-color examples are each repeated twenty times; the 191 refusal
examples appear once, making 391 training rows. Training uses 100 epochs,
700 AdamW updates, one CPU thread, fixed hyperparameters and the final epoch.
All 58,848 histograms with three or more active colors are excluded from training.

After training, every one of the 3^10 = 59,049 possible capped inputs is passed
through the model. The resulting predictions are cached for execution. This
table is derived from the checkpoint, not filled in with teacher answers. Its
identical SHA-256 across all six runs is:

`fe30a01077dc37b8cec58980911246ec54ce72ef8d9704a8b543112bf0000fd6`.

The runtime supplies color counting, periodic grouping, period enumeration,
mask color zero, and agreement checking between candidate completed grids.
The Transformer revisits its latent token state twice with a shared block;
it does not discover the program grammar or the grouping algorithm.

Every group color/refusal used by the executor comes from model predictions.
Masked cells receive those colors literally. Known cells are preserved, but
predicted colors are not compared against known colors to veto or repair model
semantics. A unit test deliberately substitutes a wrong legal prediction and
confirms that the wrong color is written rather than corrected.

Because the entire local input domain is checked, the result is stronger than
sampled accuracy for this primitive. It remains a very simple sufficient-statistic
classification problem: it does not show that a neural model is needed, beats
exact code, or can invent novel reasoning rules.

## End-to-end evaluation

Before training, the generated corpus was frozen without selecting cases based
on model or exact-search success:

- 50 random-tile repairs.
- 50 modular-product-tile repairs.
- Ten ambiguous periodic checker patterns.
- Ten entirely masked grids.
- Ten grids with insufficient evidence.

Positive grids vary in dimensions and period. Randomly masked cells leave at
least two original observations per true residue. The exact baseline passes all
130 cases, and every neural run matches that result. Generated complete grids are
evaluation targets; training uses only the local histograms described above.

The conditioned repair executor was also run on every visible demonstration of
all 90 permitted ARC fit tasks. Both learned architectures exactly reproduce
sources 2452 and 2526, matching the general exact periodic executor. This uses
mask zero as a supplied instruction, rather than learning mask choice anew.
The seven demonstrations from those tasks were inspected during earlier research,
so their transfer result is not pristine held-out evidence.

Source 2452 is the 18-by-18 case beyond the old catalog's >=20-size periodic
operator. Source 2526 was already reproduced by that old primitive. These facts
do not change the original 182/313 symbolic training score. No official question
input, held answer, calibration or grouped-holdout example was accessed.

## Verification and provenance

Eight new tests passed, including exhaustive independent teacher semantics,
bijection of input encodings, training/evaluation separation, deterministic corpus
generation, model output shapes, ambiguity refusal and wrong-symbol propagation.

All six checkpoints were loaded with strict state-dictionary matching. Every
local prediction and complete evaluation record reproduced, including raw
synthetic and ARC predictions. The verifier also regenerated the corpus and exact
baseline, checked registration/input/source/checkpoint hashes, parameter counts
and all 700 optimizer updates, and recomputed the gates.

The immutable per-run metrics initially say checkpoint replay is pending. The
subsequent receipts in `matched_result.json` resolve that status for all six runs;
the original metrics were intentionally not rewritten.

Commit sequence:

- Registration: 44bba11.
- Implementation/tests: e2f1587.
- Frozen corpus and exact baseline: cf82a67.
- Transformer seeds: fa8cd55, e0337fd, 655511d.
- MLP seeds: 4dee90e, 8ca9bc6, dce86a1.
- Replay verifier: a1b1a11.
- Verified aggregate: 95faa27.

Artifacts:

- `configs/learned_periodic_cell_v0_1.json`
- `research_gym/scripts/learned_periodic_cell_v0_1.py`
- `research_gym/scripts/verify_learned_periodic_cell_v0_1.py`
- `experiments/learned_periodic_cell_v0_1/synthetic_cases.jsonl`
- `experiments/learned_periodic_cell_v0_1/exact_baseline.json`
- `experiments/learned_periodic_cell_v0_1/{policy}_seed{401,419,431}.{pt,json}`
- `experiments/learned_periodic_cell_v0_1/matched_result.json`

Read-only reproduction from this worktree:

    C:/projects/LoopedTransformers/.venv/Scripts/python.exe -m unittest tests.test_learned_periodic_cell_v0_1 -v
    C:/projects/LoopedTransformers/.venv/Scripts/python.exe -m research_gym.scripts.learned_periodic_cell_v0_1 --policy tied_transformer --seed 401 --verify
    C:/projects/LoopedTransformers/.venv/Scripts/python.exe -m research_gym.scripts.learned_periodic_cell_v0_1 --policy mlp --seed 401 --verify

Repeat the latter commands for seeds 419 and 431. The full aggregate writer
refuses to overwrite its existing result.

## Next decision toward Intellect-3 mastery

This closes a bounded component-learning step: a trained module can supply
exact periodic-group semantics and preserve known repair behavior. Do not spend
more training budget enlarging this solved primitive unless new requirements
change its domain.

The next module should address missing background-writing, shape-changing or
context-sensitive relations, or learn instruction selection without receiving
the answer in its features. Keep the exact baseline and explicit responsibility
boundary. All-29-task mastery remains unverified; most of the 90 refused ARC tasks
are still outside this repair module's scope.

The separate frozen v0.3.1 comparison remains at four completed runs and five
pending at this turn's check. Its clean-tree guard is blocked by unrelated
semantic-repair files in the main repository; they remain untouched.
