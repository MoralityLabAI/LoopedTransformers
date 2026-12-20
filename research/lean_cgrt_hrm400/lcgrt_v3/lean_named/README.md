# Certified context retrieval for conditional inclusions

[Mathematics and readout](RESULTS.md) · [Frozen development design](PLAN.md) · [Subterm property](Subterms.lean) · [Countermodel checker](BitModel.lean) · [Lower bound](PremiseBound.lean)

## Verify the mathematics

Use Lean 4.33.1 and Mathlib revision `0df444a360eaa60ab8c11dca51a86af692955474`. Set ROOT to the absolute path of the extracted archive. Run these commands inside that Mathlib project.

```sh
lake env lean -s 65536 -j 3 "$ROOT/NamedProofs.lean"
bash "$ROOT/lcgrt_v3/lean_named/check.sh" "$ROOT"
```

NamedProofs.lean consolidates LeanProfile, LeanOrder, LeanExhaust, WordFrame, Conditional, Generators, Subterms, BitModel, PremiseBound and ColorBound. It only needs Mathlib. The script checks the modules, standalone theory and six batches against the supplied axiom logs. Append `--core` to skip the six batches. The script prints a fresh temporary directory for LEAN_PATH. Use that directory when compiling new generated proofs. Upstream infrastructure and the neural weights are unnecessary for the mathematical argument.

## Use the worker

Run Python commands from the extracted root. In the repository instead include both the root and research/lean_cgrt_hrm400 on PYTHONPATH and point the data arguments at the extracted directories. See environment.json in the archive for tested versions. For the pure solver and certificate writer no ML package is required. The following writes a complete file for Lean.

```sh
python -B -c 'from lcgrt_v3.lean_named.emit import packet; print(packet([4,0,[2],1,[4],[[0,[],1,[4]]]])["lean"])' > Query.lean
```

The input is `[levels, x, w, y, v, facts]`. The question asks whether w(x) is contained in v(y) given all facts, each of the form `[a, u, b, z]`. Words run from right to left. Positive indices denote closure and negative indices denote interior. An empty list denotes identity. Input bounds are 1 to 999999 levels, variables numbered 0 to 63, words of length at most 24, and at most 96 facts. Level zero in the theory is omitted from the wire format. The service caps distinct subterms at 256. Resource exhaustion or any failed check must be treated as unresolved.

For MCP stdio, register the executable `python` with arguments `-B -m lcgrt_v3.lean_named.service named` and the extracted directory as its working directory. The tool is `curate_inclusion`. To test a round trip, supply the task and optional selector as extra arguments.

```sh
python -B -m lcgrt_v3.lean_named.service named '[4,0,[2],1,[4],[[0,[],1,[4]]]]' double
```

The available modes are first, area, links, linear, single, double and tie. A sufficient proposal is pruned. An insufficient proposal triggers a full solve. Always check the returned Lean file. The service supplies source, it does not invoke Lean. Positive `indices` are zero-based positions in the original facts list. The theorem core0 uses only those facts in the order returned. Each drop0_j checks a refutation without original index j from that core. Theorem lower0 bounds every sufficient subset of the original list. Compare this bound with the verified core size to establish a global minimum. Python verifies index correspondence. For a refutation core0 uses all premises.

For an additional search for a global minimum, send `minimize=true` to the MCP tool. It runs only for proofs whose initial bound is loose, with at most 40 facts. It limits the search to 32 refinement rounds, 512 distinct sufficiency checks and 100000 search nodes. It can leave global minimality unresolved. In a packing certificate, price0 checks counterexamples that force the proof to touch every listed block. The matching core and this bound jointly certify optimality. The exact index mapping and the equality of task inputs across certificates are verified by Python replay. A negative result never uses a reduced context.

## Reproduce the receipts

Use Python with CPU PyTorch and the MCP SDK. The comparison is deterministic under the recorded configuration. The replay commands regenerate sources, check equality against existing files and match theorem names against axiom logs. Rebuilding the logs with Lean independently checks the proofs.

```sh
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python -B -m pytest -q -p no:cacheprovider lcgrt_v3/lean_named
python -B -m lcgrt_v3.lean_named.diagnose named frame check
python -B -m lcgrt_v3.lean_named.trial named live check
python -B -m lcgrt_v3.lean_named.followup named live check
```

To refit the three models in a fresh directory, first verify the Lean batches as above. Copy the verified log only after comparing the new theorem batch. The fitting command checks the training source and theorem names again.

```sh
fresh=$(mktemp -d)
python -B -m lcgrt_v3.lean_named.data "$fresh"
cmp "$fresh/NamedTeachers.lean" named/NamedTeachers.lean
cp named/NamedTeachers.txt "$fresh/"
python -B -m lcgrt_v3.lean_named.fit "$fresh"
```

For the finite-sample assessment, put the pinned EvalMath src directory on PYTHONPATH and run the included bridge. The assessment in named/fsi.json records the hashes of the inputs. Use `research_gym/scripts/evalmath_fsi_gate.py` in the repository.

```sh
python -B fsi_gate.py --cases named/paired.jsonl --registration lcgrt_v3/lean_named/registration.json --report replay-fsi.json
```
