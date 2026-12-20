# Retrieval inside real Mathlib proofs

For search without a known destination module, see [the full-catalog extension](global/README.md) and [its results](global/RESULTS.md). The original scoped experiment is retained below.

[Results](RESULTS.md) · [Per-query ranks](scores.tsv) · [Development design](PLAN.md)

Given a proof application with the theorem name missing, which declaration in the requested module accepts its arguments and proves the expected result? This extension of the [Nat pilot](../README.md) uses the compiled proofs of [Mathlib 4.35.0](https://github.com/leanprover-community/mathlib4/tree/56a005855ea17e0b0958f73ec801ae140b0a1679). It operates locally on a previously built checkout. No inference service or network access is required for training or verification.

## Run the benchmark

Use Python 3.12, NumPy and CPU PyTorch. The recorded run used Python 3.12.10, NumPy 2.5.4, PyTorch 2.15.0+cpu and Lean 4.35.0 (eb6cafb7290e8bd5f2937522d8d804f58f02bafc). Supply the installed Lean binary and a project's existing `.lake/packages` directory containing the pinned `mathlib` checkout and compiled dependencies, including private proof data. Keep the generated files outside the repository. From this directory run

```sh
python -m unittest -v test_mathlib
python benchmark.py OUT --lean PATH_TO_LEAN --packages PATH_TO_PACKAGES
python benchmark.py OUT --audit-only
```

Use a fresh OUT path for each full run. The runner checks the Mathlib Git revision, Lean version and presence of the module objects. It trusts the local build and dependency cache. It invokes Lean twice without running Lake or installing software. An existing run can be audited with the Python standard library. In the local archive the run root is named `experiment`.

* [Extract.lean](Extract.lean) imports the [106 selected modules](modules.txt), walks actual proof terms, reconstructs local binders and lets, and creates one retrieval problem per eligible caller and original theorem. It visits at most 384 term positions per proof. Search scope is the original imported module, distinct from the calling module. Arity and universe count are given. The search bucket contains every nonprivate, noninternal theorem there matching those counts. Position is the traversal index within the proof. No negative substitution is synthesized by changing the theorem statement.
* The raw judgments in `OUT/raw.jsonl` come from the Lean kernel. Each proposed head receives the original universe levels and the unchanged argument spine. Lean checks the application in its original local context and tests definitional equality of the result to the expected type. Multiple answers can succeed. A type mismatch eliminates a candidate. Unexpected kernel errors abort extraction.
* Each candidate packet contains the source site, scope, observed argument and result signatures, candidate name and required signatures. Lean measures the compressed JSON in UTF-8. It excludes the entire site if any packet exceeds 4,096 bytes including a 512-byte reserve. The bound in `bounded` covers this serialized representation. It does not bound a tokenizer, the full proof, or the cost of the imported environment.
* [study.py](study.py) builds `run/mathlib.sqlite`. The indexed catalog uses module, universe count, arity and name. The database holds precomputed, site-specific signature slots. The original answer and kernel judgments stay outside its tables. `inputs(db, caller)` returns a query and the complete joined bucket. This is an index of the extracted sites, not an IDE server for arbitrary new goals.
* The [two rankers](../rankers.py) see shallow symbols from the result and argument types, with local names and universe levels hidden. Candidate requirements use the corresponding instantiated telescope. Slot zero is the result. Each remaining slot represents one binder. The LDT first observes result agreement, then refines the set of unsupported slots with argument evidence. Rows with mixed arities are grouped before attention. The scaffolded [ProofNet](../../../../lean_cgrt_hrm400/lcgrt/model.py) sees a rule connecting all required slots to a common goal, plus the available facts. Names serve only as identifiers and deterministic tie breaks. Signatures can disagree for definitionally equal types, so neither scorer can reject a candidate.
* Training uses one CPU thread, seed 4921, 16 epochs, batches of 24 and the existing weighted binary objective. Both models start from scratch and reload their saved weights. No dev-based checkpoint choice is made. The LDT has 2,305 parameters and the CGRT has 29,483. `run/loss.json`, `run/dev.jsonl` and `run/summary.json` retain the loss curves, per-query predictions and aggregate metrics.
* The second Lean invocation reads just the complete ordered names in `run/orders.jsonl`, reconstructs the sites independently and rejects any changed candidate set. It checks each ordering until the first valid application. The method run first rotates by site. [benchmark.py](benchmark.py) audits the returned packets in `run/replay.jsonl` against the exhaustive labels, choices, counts and scope. `run/audit.json` and `run/scores.tsv` summarize that replay. An audit alone checks saved records. A full run repeats the kernel work.

## Paired evidence

The [EvalMath bridge](../../../../../research_gym/scripts/evalmath_fsi_gate.py) compares first-choice correctness against signature ordering, grouping by candidate module. Use the same [EvalMath pins](../README.md) as the Nat pilot. Put the EvalMath src directory on PYTHONPATH and substitute `ldt` and `scaffold` for ARM.

```sh
python ../../../../../research_gym/scripts/evalmath_fsi_gate.py --cases OUT/run/ARM.jsonl --registration ARM.json --report OUT/run/ARM.fsi.json
python EM/skills/evalmath-mechinterp-power/scripts/preflight.py --pilot OUT/run/ARM.pilot.json --out OUT/run/ARM.power.json --strict --report
```

The strict preflight exits 2 on this unsealed development study. Inspect the reported reasons. A new held-out population and a prior precision analysis would be needed to test a generalization claim.
