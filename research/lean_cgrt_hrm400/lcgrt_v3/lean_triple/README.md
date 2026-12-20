# Three comparable closures on a minimum finite carrier

[Results and short proof](RESULTS.md) · [Standalone Lean theorem](LeanTriple.lean) · [Frozen protocol](PLAN.md)

## Verify the mathematics

In a Mathlib project with Lean 4.33.1 and Mathlib commit `0df444a360eaa60ab8c11dca51a86af692955474`, run

```sh
lake env lean -j 2 -s 65536 /absolute/path/to/LeanTriple.lean
```

The file imports only Mathlib. No checkpoints, Python, RPC server or extra Lean modules are required. Check for exit code zero and five axiom reports ending in `[propext, Classical.choice, Quot.sound]`. The last report is for `Triple.minimum`. The namespace uses uppercase A, B, C for the closure maps from coarse to fine and lowercase for the corresponding interiors. Lean orders topology instances by reverse inclusion of their open sets.

## Reproduce the search

Use the extracted archive root for these commands. In the source checkout use the research package and add the repository root to PYTHONPATH to expose research_gym. The archive includes the recorded raw inputs under triple. The replay uses the original planner response, so the 27B model is optional. The environment record contains the versions used for this run.

```powershell
$env:PYTHONPATH = (Get-Location).Path
$env:PYTHONUTF8 = "1"
$env:OMP_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"
python -B -m pytest -q -p no:cacheprovider lcgrt_v3/lean_triple
python -B -m lcgrt_v3.lean_triple.replay triple
python -B -m lcgrt_v3.lean_triple.replay triple --reference
python -B -m lcgrt_v3.lean_triple.context triple
```

The reference flag uses the original per-neighborhood computation. The default computes common-neighbor counts by a CPU matrix product in each round. Both require exact matches for every selected ID and branch width, all six attempts, the example, the per-point crosswalk and the standalone Lean bytes. Timings include system load and can vary. The context audit uses a fresh stdio MCP server, reading the saved first attempt. The summary stores an empty word as the starting set. Each pair of lists gives the required and forbidden words.

For a separate trial create a fresh directory and copy the supplied checkpoint and planner log into it. In PowerShell use

```powershell
New-Item -ItemType Directory trial
Copy-Item triple/experts.pt, triple/plan.json trial/
python -B -m lcgrt_v3.lean_triple.mesh trial
python -B -m lcgrt_v3.lean_triple.space trial
python -B -m lcgrt_v3.lean_triple.result trial
```

To collect a fresh planner choice, copy only experts.pt and run the following before mesh.

```powershell
python -B -m lcgrt_v3.lean_triple.plan trial C:/path/to/llama-server.exe C:/path/to/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf
```

The planner calls a temporary local server. The worker evaluates the chosen schedule first if it parsed, then the fixed AAA control if different, then three mixed waves. An invalid answer remains recorded in plan.json. The theorem generator is specialized to 35 selected witnesses and validates their pairwise conflicts. For different scores it fails closed. The replay command is specific to the archived run. New runs cannot overwrite planner and attempt records.

## Code map

* `order.py` and `base.py` construct the finite operation table and emit the universal upper proof.
* `search.py` builds the witness graph. `mesh.py` supplies the MCP search tool. `features.py` implements batched replay. `context.py` serves the dependency query.
* `space.py` constructs the example independently and checks it by direct traversal. `sharp.py` emits the finite proof.
* `lower.py` follows the first recurrent transcript. `result.py` combines the finite and universal proofs. The corresponding Lean templates contain the human-designed argument.
* `explain.py` checks an alternative 26-row explanation. It uses inclusions from the proof graph. The standalone theorem uses the original 35 individual regions.
