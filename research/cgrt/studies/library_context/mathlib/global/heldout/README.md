# Fresh-proof comparison of result-type priority

[Findings](RESULTS.md) · [Per-site ranks](ranks.tsv) · [Frozen design](PLAN.md) · [Source modules](modules.txt)

## Use the symbolic index

Run from the parent `global` directory. BASE is the experiment directory of the [global benchmark](../README.md) at c37eeb9 or the supplied archive's `base` directory.

```sh
python index.py BASE --query heldout/query.json --limit 4
```

A query supplies the universe count, argument shapes and observed type signatures. Slot zero holds the expected result. Supplying the caller name excludes that declaration. The index searches every eligible declaration across all 8,624 modules. The display limit applies after sorting. The returned names are proposals. Only Lean decides whether an application is valid.

The default [symbolic lookup](../index.py) uses the integer score `2 × matching_slots + result_match`. The extra point can only break a tie. Name order resolves the remainder. The Python function also accepts `prefer_result=False` to reproduce the count-only control. The original global experiment retains that control for historical reproducibility.

## Reproduce the benchmark

Use the existing global catalog, original site exclusions, frozen weights and compiled tables. The [global prerequisites](../README.md) apply. A full run needs the installed Lean 4.35.0 binary and an existing directory of cached Lake packages for Mathlib 56a005855ea17e0b0958f73ec801ae140b0a1679. The saved-run audit requires Python and NumPy. OUT must be fresh for the full run.

```sh
python heldout/test_fresh.py
python heldout/run.py BASE OUT --lean PATH_TO_LEAN --packages PATH_TO_PACKAGES
python heldout/verify.py BASE OUT
```

The last command independently reconstructs orders and checks the saved receipts. Use the full run for new kernel executions. No training, downloads, GPU or model services are involved.

1. [Lean](../../Extract.lean) scans the 100 preregistered modules, excluding all previous source modules. It walks each caller up to the existing 384-position cap, taking the first eligible fully applied public theorem from another Mathlib module. The source pool is independent of candidate ranks.
2. [Sampling](cohort.py) rejects previously used names in either role, repeated names and repeated public query shapes. It samples round-robin across sources in manifest order using SHA-256 of the caller name within a source. Reproductions must match the [pinned 600-site digest](sites.sha256). The proofs are fresh positive examples. Their declarations were already present in the public Mathlib catalog, so this is a holdout of applications rather than unseen library content.
3. [Search](search.py) validates the catalog and frozen policy files, interns repeated telescope signatures and scores the same index bucket for all four methods. All candidate positions are fixed before consulting the historical head. For efficiency, the plan includes only the prefix through that known solution. Loading a subset of modules for verification imposes no retrieval shortlist. The final upstream inputs are unchanged.
4. Lean reconstructs each proof position and verifies candidates in order until one checks, including definitional equality, the circular dependency check and the 4,096-byte signature packet bound with 512 bytes reserved. Method order rotates by site. [Verification](verify.py) checks order digests, prefix completeness, cohort identity, winner positions and packet contents. The `*_original` columns give the historical theorem rank. The other rank columns give checks through the first valid candidate.
5. The frozen comparisons use the new rule as the candidate. For each of count, ldt and scaffold, set ARM accordingly. With EvalMath src on PYTHONPATH, run the [repository bridge](../../../../../../../research_gym/scripts/evalmath_fsi_gate.py) from the parent global directory.

```sh
python ../../../../../../research_gym/scripts/evalmath_fsi_gate.py --cases OUT/ARM.jsonl --registration heldout/ARM.json --report OUT/ARM.fsi.json
```

The statistical unit is the calling module. Shared imports and reusable templates make the independence assumption uncertain. The analysis does not certify generalization to all Mathlib proofs.
