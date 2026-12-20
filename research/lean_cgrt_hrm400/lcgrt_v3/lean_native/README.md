# Native inequality proofs

[Results](RESULTS.md) · [Trial plan](PLAN.md) · [Lean tactics](Native.lean) · [Filter theorem](ContextBound.lean) · [Input example](Demo.lean.in)

## Check the proofs without models

In a Lean 4.33.1 Mathlib project pinned at `0df444a360eaa60ab8c11dca51a86af692955474`, run the standalone file from the archive or build the individual modules with Bash. Set ROOT to the absolute path of the extracted archive. The build creates a fresh temporary directory and compares each compiler log to its recorded output.

```sh
lake env lean -j 3 -s 65536 "$ROOT/NativeProofs.lean"
bash "$ROOT/lcgrt_v3/lean_native/check.sh" "$ROOT"
```

The standalone file contains 66 axiom reports and 18 declaration comparisons, including a positive control for the dependency check. The module build also checks the extracted requests, all 67 masks and both demo proofs.

## Solve a new problem

Use trusted local Lean files. Import Native and open Race.Native. Place one mesh_dump invocation on its own line at each goal to solve. Here is the first example in Demo.lean.in.

```lean
import Native
open Race.Native

theorem combine {X : Type*} [TopologicalSpace X] (A B C D : Set X)
    (h : A ⊆ closure B) (k : B ⊆ C) (l : closure C ⊆ D) :
    interior (closure A) ⊆ interior D := by
  mesh_dump (spaces X) 1
```

The system term tells Lean which unary operators to recognize. The numeral counts positive levels to try for each polarity. Use 1 with the bundled adapters.

| Term | Meaning |
|---|---|
| spaces X | Closure and interior of sets |
| bounds a b | Join on the left with a and meet on the left with b |
| operators c i | Closure on X and closure on its order dual |
| closing c | Closure only |
| adjoints g j | Upper after lower and lower after upper for two Galois connections |
| plain X | Ordinary partial order with no nontrivial unary operators |

When the left operand has dual type, explicitly use OrderDual.ofDual to state inequalities in the original order. Other systems can implement Race.System. The extractor tries the last argument and its last argument as possible inputs. Unknown subterms stay opaque. The search protocol caps inputs at 64 atoms, 96 facts and 24 operations per word. Equality, join on the left and meet on the right can create several requests.

Use the directory printed by check.sh as LEAN_PATH. In a Mathlib project, copy the demo to a new scratch directory and collect the queries. This first invocation deliberately leaves open goals. Only its MESH lines are used.

```sh
export LEAN_PATH=/path/printed/by/check.sh
scratch=$(mktemp -d)
cp "$ROOT/lcgrt_v3/lean_native/Demo.lean.in" "$scratch/Request.lean"
lake env lean -j 1 "$scratch/Request.lean" > "$scratch/request.log" || grep '^MESH ' "$scratch/request.log"
```

Use Python with CPU PyTorch and the MCP SDK. See order/environment.json in the archive for tested versions. Keep the current directory at the Mathlib project and put the archive on PYTHONPATH. From a repository checkout include both the checkout root and research/lean_cgrt_hrm400 on PYTHONPATH and use the weights directory from the archive.

```sh
export PYTHONPATH="$ROOT"
python -B -m lcgrt_v3.lean_native.suggest "$ROOT/order" "$scratch/request.log" \
  --fill "$scratch/Request.lean" "$scratch/Candidate.lean"
lake env lean -j 1 -s 65536 "$scratch/Candidate.lean"
```

The command writes a new file only if every requested path is found. It checks the numeric path in Python before insertion. Accept a candidate only after the final Lean check. No model is required for replay of the resulting mesh_path lines. Without --fill the command prints quoted path strings in query order or unknown. The default tries five expansions on a filtered context, then a separate full-context retry with an allowance of 256. Use --retry 0 to disable it. An abstract refutation always becomes unknown here.

## Reproduce the development results

From the extracted archive root run the following. The recorded data are checked byte for byte. Set OMP_NUM_THREADS and MKL_NUM_THREADS to 2 for the tested configuration.

```sh
python -B -m pytest -q -p no:cacheprovider lcgrt_v3/lean_native
python -B -m lcgrt_v3.lean_native.trial live native order
python -B -m lcgrt_v3.lean_native.score native order
python -B -m lcgrt_v3.lean_native.suggest order native/Request.txt \
  --fill lcgrt_v3/lean_native/Demo.lean.in Candidate.lean
cmp Candidate.lean native/Demo.lean
```

The live trial uses the local MCP server for both primary arms and the full dispatcher. Replace live with replay for direct Python replay. The score command checks the recorded receipt contents. Run check.sh to independently regenerate them. The archive includes both sets of paired cases and FSI-01 reports. To recompute those verdicts in the research checkout, use research_gym.scripts.evalmath_fsi_gate with the pinned EvalMath src directory on PYTHONPATH, registration.json and the corresponding paired.jsonl or initial.jsonl file.
