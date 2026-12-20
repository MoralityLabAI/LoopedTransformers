# Mathlib retrieval without a destination module

The symbolic index now prioritizes matching result types when total matches tie. Read the [fresh 600-proof evaluation](heldout/RESULTS.md) and [usage guide](heldout/README.md). The original comparison below keeps its historical count-only control.

[Results](RESULTS.md) · [Ranks for each proof site](ranks.tsv) · [Development design](PLAN.md)

Given the arguments of a theorem application and its expected type, recover a head declaration from the entire pinned Mathlib catalog. The caller's original import graph, candidate module, namespace and family are unavailable to the ranker. The [earlier experiment](../README.md) supplied the correct module. Both experiments use the same 264 real proof sites, so scores are development diagnostics.

## Reproduce

Use Python 3.12, NumPy and CPU PyTorch, an installed Lean 4.35.0 executable, and an existing project's `.lake/packages` with [Mathlib 4.35.0](https://github.com/leanprover-community/mathlib4/tree/56a005855ea17e0b0958f73ec801ae140b0a1679) and its compiled dependencies. The scanner needs the public, server and private object files. It trusts the existing build and checks the Mathlib Git revision. Run from this directory. Choose a new output directory outside the checkout.

```sh
python -m unittest -v test_global
python run.py OUT --lean PATH_TO_LEAN --packages PATH_TO_PACKAGES
python audit.py OUT
```

The runner uses cached files, one CPU training thread and local Lean processes. It does not run Lake, install packages or contact inference providers. The audit alone uses the Python standard library and an existing run. It checks saved results and reproduces ordering from the supplied score tables. A full rerun regenerates the catalog, fits the models and executes Lean.

## What is searchable

1. [Catalog.lean](Catalog.lean) reads all directly exported `Mathlib.*` submodules in [Mathlib.lean](https://github.com/leanprover-community/mathlib4/blob/56a005855ea17e0b0958f73ec801ae140b0a1679/Mathlib.lean). [catalog.py](catalog.py) bounds file mapping lifetimes with six batches. The rule for a public theorem is the previous experiment's nonprivate, noninternal theorem predicate. Each card contains its name, declaring module, number of universe parameters and a template for the result and binder type signatures. References to earlier binders become argument slots.
2. [Extract.lean](../Extract.lean) with `--sites` reproduces the previous site selection. Its original module filter is used only to obtain the same historical calls, before global retrieval. The subsequent index never looks up a witness to construct a bucket. Evaluation uses Finset, Multiset and Fintype callers. Training uses List, Set and Order callers. Both sides search the identical global library.
3. [index.py](index.py) uses the number of supplied universe levels and arguments for an indexed SQLite join. This is still a fixed, fully applied one-to-eight-argument grammar. The caller is excluded to prevent trivial retrieval of itself. Equal declaration names with equal templates in the same bucket count once. Conflicting templates fail the build. Shallow signatures retain the head symbol and immediate argument heads. A bit in the candidate mask records exact agreement at a slot. Slot zero is the result type. Disagreement is soft evidence because definitionally equal expressions can have different shapes.
4. [rank.py](rank.py) uses the original [LDT and scaffolded gym CGRT](../../rankers.py) in pointwise mode. Each candidate gives one derivation graph. The graph records matching facts and required slots for that candidate alone. The LDT refines the set of outstanding slots in two passes. Both train against the observed historical declaration using the full listwise softmax. The loss for one site is `log(sum(count[m] * exp(score[m]))) - score[historical_mask]`. Thus all candidates contribute, even when thousands share a feature pattern. The objective models the historical call and does not assert that alternative proofs are false.
5. Each model starts from scratch with seed 4921. Use 16 epochs of shuffled arity batches, AdamW at 0.003 and gradient clipping at one. Reload the selected final weights. Compute every possible score for arities 1–8 before ranking development sites, rounding logits to four decimals. Sort all candidates by descending model score or by ascending mismatch count, then by name. Hash the **complete** name order before reading any evaluation label for planning. No shortlist is learned or filtered by module.
6. Once the ranking is fixed, the first occurrence of the historical theorem is a safe upper bound on replay for these known-solvable calls. Only now do we load the modules of the names through that bound, along with the callers and their transitive imports. The plan cannot skip earlier candidates. [Lean replay](../Extract.lean) revisits the saved proof position directly, checks applications in the real local context, checks definitional equality, rejects circular dependencies and measures the returned signature packet. Output plus a 512-byte reserve must fit 4,096 bytes. Oversized answers are skipped. Failure to verify through the bound aborts the run. The number of modules loaded in this step is unrelated to the number searched.
7. [audit.py](audit.py) reconstructs every ordering from the catalog vectors and scores, checks the full-order hashes and verified prefix, validates each winner and its instantiated slots, and writes `report.json` and `ranks.tsv`. The reverse-enumeration control keeps the same alphabetical tie rule. Randomly choosing among tied first candidates is a separate sensitivity check. The result-priority tie rule was tested after observing the model results.

## Inspect the run

`global.sqlite` holds module counts, the candidate catalog and signature-match vectors. `sites.jsonl` contains the separate historical labels. `scores.json` and `frozen.jsonl` retain the complete scores and order commitments. `plan.jsonl`, `required.txt` and `replay.jsonl` retain the verification work. Keep the SQLite file, raw receipts and native `.pt` checkpoints outside the study tree. The local package includes them.

For paired first-choice evidence, put [EvalMath](https://github.com/MoralityLabAI/EvalMath) src on PYTHONPATH. Use the [pinned scripts](../../README.md) and substitute `ldt` and `scaffold` for ARM.

```sh
python ../../../../../../research_gym/scripts/evalmath_fsi_gate.py --cases OUT/ARM.jsonl --registration ARM.json --report OUT/ARM.fsi.json
python EM/skills/evalmath-mechinterp-power/scripts/preflight.py --pilot OUT/ARM.pilot.json --out OUT/ARM.power.json --report --strict
```

Both strict preflights exit 2 on the development data. Preserve these failures with the successful kernel receipts.
