# Live Lean subgoal retrieval

Read [the results](RESULTS.md) and browse the [18 named proofs](LeanFocusProofs.lean). The package combines a structural index, a trained recurrent worker, a verified record of attempted steps and an optional local language model. A single Lean session loads Mathlib once. Each attempt re-elaborates the entire path in a clean branch. Successful proofs can be compiled without the goal inspection code.

## Environment

Use a trusted local project. The Lean process executes Lean source. Only the host supplies theorem headers and programs. The stdio MCP services return registered names and have no command-execution tool.

From the extracted bundle root, use Python 3.12 with `python -m pip install -r lcgrt_v3/lean_hybrid/requirements.txt`. In a repository checkout put the repo root and `research/lean_cgrt_hrm400` on `PYTHONPATH` and supply the data from the bundle. The recorded run used Lean 4.33.1 and Mathlib revision `0df444a360eaa60ab8c11dca51a86af692955474`. On Windows, place the bundle on C and configure `LCGRT_WSL_DISTRO` if the WSL distro differs from `Yukon-Ubuntu24`. The runner expects the trusted Lake project at `~/lcgrt-leandojo-gym/Resolution` there. On Linux launch live commands from the trusted Lake project with the code on `PYTHONPATH`, using absolute paths for the data root and input files. Recorded verification needs no running compiler or GPU.

## Try a theorem

```powershell
$env:OMP_NUM_THREADS="2"
$env:MKL_NUM_THREADS="2"
$env:PYTHONUTF8="1"
$pkg = "lcgrt_v3/lean_focus"
python -m lcgrt_v3.lean_focus.fast . quick run --input "$pkg/Compact.in"
python -m lcgrt_v3.lean_focus.solve . examples "$pkg/Perturbed.in" "$pkg/Stability.in"
```

The first command uses up to four requests and applications, selecting structure-only by default. Add `--mode live` for the hybrid. The second tries up to 16 applications, adds a conjunction rule and runs both examples in one session. These commands create a new directory and save the trace even if search fails. Use a different output path each time. The fast solver writes `proof.lean` on success. The broader solver writes one source per distinct proof under `proofs`.

For a new input write a trusted, single-line Lean theorem header **after the declaration name and before the proof assignment**. Omit the name, imports and proof. The search uses Mathlib only and does not load additional local declarations. The file `Compact.in` gives a complete example.

```text
{X : Type*} [TopologicalSpace X] (s t : Set X) (hs : IsCompact s) (ht : IsCompact t) : IsCompact (s ∪ t)
```

A separate optional controller can suggest namespaces or prioritize names in each packet. It needs a compatible llama-server and local GGUF. The recorded runs used Ternary Bonsai 2.5 27B PTQ1_0. Output directories must be fresh.

```powershell
python -m lcgrt_v3.lean_focus.solve . directed "$pkg/Perturbed.in" "$pkg/Stability.in" --server "$server" --gguf "$model"
python -m lcgrt_v3.lean_focus.agenda . planned "$pkg/Perturbed.in" "$pkg/Stability.in" --server "$server" --gguf "$model"
```

The first compares plain and namespace-directed search. The second asks once for an ordered plan from the root choices. A suggested name can move to the front only if the current packet already contains it. Repeated goal queries within a single search reuse the first order. There is no model-generated Lean text in the accepted source.

## Use MCP separately

Run `python -m lcgrt_v3.lean_focus.service .` to expose `focus_context`. For a goal with two compact hypotheses, a sample tool argument is

```json
{"mode":"hybrid","goal":{"target":"IsCompact (s ∪ t)","shape":["IsCompact","%","%",["Union.union",["Set","%"],["Set.instUnion","%"],"%","%"]],"facts":[["IsCompact","%","%","%"],["IsCompact","%","%","%"]]}}
```

Use the snapshot returned by `recordTargets` in real runs. The rankers are `shape`, `loop` and `hybrid`. `python -m lcgrt_v3.lean_focus.stream .` exposes `next_name` with the same arguments plus a zero-based `index` from 0 through 3. `python -m lcgrt_v3.lean_focus.lanes .` exposes `scoped_context` with `goal` and a list of up to four `namespaces`. Each service loads the type and worker index on startup. Keep it running for multiple calls.

## Verify the archived evidence

Run these in the extracted bundle. The first command checks all 120 searches and recompilation receipts. Adding `--rerank` recomputes every MCP ranking from weights. The second replays the other 120 searches and checks that every returned slot and action agrees with the original ranked list and path. The final two commands recompute the optional controller's use of the saved replies and verify both stability proofs. No fresh generation is needed.

```powershell
$pkg = "lcgrt_v3/lean_focus"
python -m lcgrt_v3.lean_focus.trial . verify --rerank
python -m lcgrt_v3.lean_focus.fast . focus/incremental check
python -m lcgrt_v3.lean_focus.solve . focus/controlled "$pkg/Perturbed.in" "$pkg/Stability.in" --verify
python -m lcgrt_v3.lean_focus.agenda . focus/agenda "$pkg/Perturbed.in" "$pkg/Stability.in" --verify
python -m pytest -q lcgrt_v3/lean_focus
```

To reproduce the grouped statistics run `python -m lcgrt_v3.lean_focus.gate . --verify` with the repository's FSI-01 bridge and pinned EvalMath source on `PYTHONPATH`. Raw cases are under `focus/evidence`. The archive includes the checked result of the external gate.

For a new plain compiler pass, use a trusted Lake project with the absolute bundle root in `B`. The first command compiles the readable collection, the second checks original panel sources as separate branches and the last launches fresh processes for the two stability proofs.

```bash
lake env lean "$B/lcgrt_v3/lean_focus/LeanFocusProofs.lean"
lake env lean --run "$B/lcgrt_v3/lean_router/Batch.lean" "$B/focus/jobs.jsonl" "$B/new-panel.jsonl"
lake env python3 "$B/lcgrt_v3/lean_compose/recheck.py" "$B/focus/controlled/proofs" "$B/new-stability.jsonl"
```

## Rerun the panel

Create a new scratch root with `branch24`, `typed`, `printable.jsonl` and an otherwise empty `focus` containing `shapes.jsonl`. Keep code and weights unchanged. To rebuild the structural export use `FOCUS_TYPE_EXPORT=/absolute/path/to/fresh/shapes.jsonl lake env lean "$B/lcgrt_v3/lean_focus/Shapes.lean"` in the trusted project. The exporter reads declaration types from the permitted development modules. It does not request proof terms. Set the data path `R` to the scratch root and put `B` on `PYTHONPATH`.

```bash
python -m lcgrt_v3.lean_focus.trial "$R" probe
python -m lcgrt_v3.lean_focus.trial "$R" run
python -m lcgrt_v3.lean_focus.trial "$R" score
lake env lean --run "$B/lcgrt_v3/lean_router/Batch.lean" "$R/focus/jobs.jsonl" "$R/focus/verified.jsonl"
python -m lcgrt_v3.lean_focus.trial "$R" verify --rerank
python -m lcgrt_v3.lean_focus.fast "$R" "$R/focus/incremental" run
python -m lcgrt_v3.lean_focus.fast "$R" "$R/focus/incremental" score
```

The raw run includes all failures. The score step emits candidate witnesses. Only the following independent verification establishes that the sources compile without the probe. The run plan hashes code and data, so use original bytes and LF endings to replay the archive. Fresh compiler timings, model generations and printed metavariable names can vary. Do not mix jobs and receipts across runs.
