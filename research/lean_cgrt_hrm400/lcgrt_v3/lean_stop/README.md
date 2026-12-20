# Lean Stop

[Results and limitations](RESULTS.md) · [Standalone Lean proofs](LeanStop.lean)

This package learns inputs to a fixed-gain two-state recurrence. It can stop a ranking with an interval certificate or compute the limit directly. A read-only MCP service exposes ranked theorem names and candidate witness applications. The included proof constructor handles one specified conjunction of fixed-point properties. The certificate governs ranking. Only Lean can close a proof.

## Reproduce the run

Use the extracted bundle as the data root. For a repository checkout, add the repository root and `research/lean_cgrt_hrm400` to `PYTHONPATH` and point the commands to the extracted data root. Use Python 3.12 and `python -m pip install -r lcgrt_v3/lean_hybrid/requirements.txt`. The recorded environment used Python 3.12.10, PyTorch 2.15.0+cpu, NumPy 2.5.4, SciPy 1.18.1, MCP 1.30.0 and pytest 9.1.1. Timing comparisons depend on machine load and implementation.

The FSI-01 bridge uses EvalMath revision `814bc8f4bdac895f13c2811a204ba711503b8516`. Put that checkout's `src` on `PYTHONPATH` for the evaluate command. No sealed benchmark input is needed. From the extracted root in PowerShell run

```powershell
$env:PYTHONUTF8 = "1"
$env:OMP_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"
python -B -m pytest -p no:cacheprovider -q lcgrt_v3/lean_stop
python -B -m lcgrt_v3.lean_stop.evaluate . --verify
python -B -m lcgrt_v3.lean_stop.benchmark . --verify
python -B -m lcgrt_v3.lean_stop.benchmark . --repeat --verify
python -B -m lcgrt_v3.lean_stop.build . --verify
```

The evaluation reconstructs the split, index, candidates and scores from the weights. It checks every interval against a separate fixed-point equation and regenerates all five reports. Benchmark verification checks scores, batch-size sensitivity and selected names. It does not compare new wall-clock times to recorded times. Exact replay of floating-point feature extraction and training may require the same software and CPU.

To rerun training, make a fresh data directory containing copies of `branch24/split.json`, `branch24/training.json` and `printable.jsonl`. The following commands refuse to overwrite recorded outputs. Use a new destination for each run.

```powershell
python -B -m lcgrt_v3.lean_stop.train $fresh
python -B -m lcgrt_v3.lean_stop.evaluate $fresh
python -B -m lcgrt_v3.lean_stop.benchmark $fresh
python -B -m lcgrt_v3.lean_stop.benchmark $fresh --repeat
python -B -m lcgrt_v3.lean_stop.witness $fresh
python -B -m lcgrt_v3.lean_stop.build $fresh
```

## Check the formal results

The standalone file needs only a trusted Lean 4.33.1 project with Mathlib revision `0df444a360eaa60ab8c11dca51a86af692955474`. From the project run `lake env lean /absolute/path/to/LeanStop.lean`. The seven printed declarations should use only `propext`, `Classical.choice` and `Quot.sound`. There is no need for a running language model, MCP, Python or the training data to check the final theorem file.

For live replay run `python -B -m lcgrt_v3.lean_stop.witness . --verify` from the extracted root on Windows. The helper expects the bundle on C and the trusted WSL Lake project at `~/lcgrt-leandojo-gym/Resolution`. Set `LCGRT_WSL_DISTRO` if the distro differs from `Yukon-Ubuntu24`. On Linux start the process inside the trusted Lake project, put the extracted root on `PYTHONPATH` and pass the absolute data root instead of the dot. The proof builder uses the local template and the binder spelling in `witness.py`. Renaming binders can change signature matching. Only use trusted Lean projects and inputs.

## Use the ranker

Run `python -B -m lcgrt_v3.lean_stop.service .` as a local stdio MCP server with the extracted root as its working directory. It exposes one tool, `witness_context`. A sample request follows.

```json
{"goal":"(f : α → α) (hf : ContractingWith K f) ⊢ ∃ w, Function.IsFixedPt f w","predicate":"ContractingWith","locals_":["f","hf"]}
```

The tool restricts the shortlist to the supplied namespace and sends at most 12 names, candidate heads, type digests, anchors and an elimination trace. Slots in the trace index the namespace-filtered candidate order before reranking. The direct solver returns an order, with earlier slots breaking exact ties. The interval procedure abstains if more than one possible maximum remains. The service runs both for auditing. The client verifies the restricted identifiers against the local type index and rechecks numerical decisions. It treats the service as a local trusted producer of features. A remote peer could supply an unrelated grid. The host never executes free-form MCP output.

For embedding, `exact.adaptive(rows)` takes lists of nine Python integers in units of 1/4096. Its `winner` can be null. Use `exact.exact_top(rows)` to return every maximizing index. For a vectorized path use `vector.winners(grid, mask)` on an int64 array ending in nine coordinates with a boolean candidate mask. The function returns the first maximum and a tie flag. It rejects anchors outside ±2³⁰. The unbounded Python path accepts larger integers.
