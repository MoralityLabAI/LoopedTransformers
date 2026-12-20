# Lean guidance from checked proof states

This package extends [lean_mesh](../lean_mesh/README.md). It can rank premises from a local Mathlib index, estimate which primitive tactics will change a goal, and adapt simple proof scripts from earlier declarations. Search accepts a solution only after a separate Lean compilation, a check of the axioms and a match between the source and its receipt. [The development report](RESULTS.md) separates the matched 27B run from the exploratory transfer experiments.

## Use a trained bundle

Run the commands from the root of the extracted experiment bundle. In the research checkout, use `research/lean_cgrt_hrm400` and pass the absolute path of the extracted bundle in place of `.` for the data folder. The host dependencies are in `lcgrt_v3/lean_mesh/requirements.txt`. The live tools use the existing [LeanDojo gym](../leandojo_gym/README.md) with Mathlib at `~/lcgrt-leandojo-gym/Resolution`. On this host, the worker runs in WSL under Lean 4.33.1 and Mathlib revision `0df444a360eaa60ab8c11dca51a86af692955474`.

```powershell
$env:OMP_NUM_THREADS="2"
$env:MKL_NUM_THREADS="2"
python -m lcgrt_v3.lean_guidance.curate . --lazy
```

Use that command as the stdio server for an MCP client. Add `--types` to enable live, read-only type lookup through Lean. With `--lazy`, requests for goals or earlier proof sketches skip loading model weights and the full library index. The first library query builds the in-memory index. The paired benchmark warms the index before search.

| MCP tool | Inputs and purpose |
|---|---|
| `lean_goals` | Pass `{}` to list permitted statement IDs. |
| `lean_context` | Supply `task_id`, `target`, `variables` as name/type pairs, and `history` as preceding tactics. Use an empty target for the statement alone. Returns a budgeted evidence packet and action scores. |
| `mathlib_premises` | Supply `target`, `variables` and an optional `title` to find indexed library facts. The caller can use an arbitrary goal without adding a source file. |
| `mathlib_types` | With `--types`, supply `names` for up to eight indexed declarations. Lean provides the actual printed types. Oversized entries are skipped. |
| `lean_analogies` | Supply `task_id` to get candidate scripts, source locations and substitutions. No script is executed through MCP. |

For example, use this request with `mathlib_premises`.

```json
{"title":"span_le","target":"Ideal.span s ≤ I","variables":[],"limit":4}
```

Use `{"names":["Ideal.span_le"]}` with `mathlib_types` to inspect the top result. Library coverage is limited to the module families in `ExportPremises.lean`. The packet budget is measured over the serialized UTF-8 evidence array. It excludes scores, prompts, protocol framing and other response metadata.

## Try a trusted local theorem

The file must start with the single import `import Mathlib` and end at a top-level theorem or lemma's `:= by`. Include useful earlier declarations. The local CLI accepts the path at startup. The MCP caller cannot supply a path. Treat Lean source as executable code and use files you trust. The filters are not a sandbox.

```powershell
python -m lcgrt_v3.lean_guidance.transfer . my-run --custom my-goal.lean.in --repair
```

This first runs the transfer expert alone. A zero-proposal result means there was no supported match. To expose just this statement through MCP, start `curate . --custom my-goal.lean.in --lazy` with the same module prefix and use ID `custom`.

For optional escalation on an unresolved custom task, set `LEAN_SERVER` and `LEAN_GGUF` to the paths of a compatible local llama-server and GGUF. The bundle contains the tiny workers. The 27B model and runtime are external. With both flags the planner starts only if the transfer attempts fail. In that fallback, global `exact?` search is disabled following its timeouts in the development trial. Each output folder must be new.

```powershell
vramorama run --owner lean-guidance-dev --vram 11G --wait 90 --enforce-vram 512 --no-keep-awake -- python -m lcgrt_v3.lean_guidance.transfer . my-run-with-controller --custom my-goal.lean.in --repair --server $env:LEAN_SERVER --gguf $env:LEAN_GGUF
```

## Reproduce and audit

The bundle includes training records, precomputed weights, the Mathlib metadata index and the recorded outcomes. Use fresh output paths when rebuilding. Check receipts without running Lean or loading a GPU model.

```powershell
python -m lcgrt_v3.lean_guidance.audit . live24
python -m lcgrt_v3.lean_guidance.audit . transfer24 --transfer
python -m lcgrt_v3.lean_guidance.audit . repaired24 --transfer
python -m lcgrt_v3.lean_guidance.audit . later-verified --later
python -m pytest -q lcgrt_v3/lean_guidance/test_guidance.py
```

For independent verification run `lake env lean` on the saved `.lean` files from the matching Lake project. A receipt audit rechecks file integrity and accounting. The standalone invocation checks the proof itself.

To rebuild the index, set `LEAN_PREMISE_INDEX` in the Lean environment to a new absolute output path ending in `geometry.jsonl`. Run `lake env lean /path/to/ExportPremises.lean` from the Mathlib project. The exporter writes theorem names, defining modules and constants appearing in the types. It omits proof terms. The ordering and hashes can depend on the local Lean build. Refit the ranker after rebuilding.

To regenerate the local leaf export, run `python3 /path/to/extract.py /path/to/Resolution dev-leaves.json` in the Lean environment. The following commands assume a fresh working area containing that export, the new index, and a copy of `fit17` from the original mesh. Use the same working directory for all commands.

```powershell
python -m lcgrt_v3.lean_guidance.split dev-leaves.json fresh
python -m lcgrt_v3.lean_guidance.mine fresh observed
python -m lcgrt_v3.lean_guidance.step observed decision
python -m lcgrt_v3.lean_guidance.library fresh geometry.jsonl premises
vramorama run --owner lean-guidance-dev --vram 11G --wait 90 --enforce-vram 512 --no-keep-awake -- python -m lcgrt_v3.lean_guidance.trial . live24 $env:LEAN_SERVER $env:LEAN_GGUF
python -m lcgrt_v3.lean_guidance.audit . live24
python -m lcgrt_v3.lean_guidance.diagnostics . live24 dev-leaves.json
python -m lcgrt_v3.lean_guidance.transfer . transfer24
python -m lcgrt_v3.lean_guidance.transfer . repaired24 --repair
python -m lcgrt_v3.lean_guidance.later . dev-leaves.json later-verified
```

The development comparison alternates which policy goes first. The 75-second search deadline is checked between actions. A running RPC or compilation can take the elapsed time past it. `mine` and `trial` can resume after a confirmed process exit if the recorded plans agree. Check the completed results with `audit`. For the FSI-01 report, run the checkout's `research_gym/scripts/evalmath_fsi_gate.py` with `--cases live24/paired.jsonl --registration live24/scope.json --report live24/fsi.json` and the pinned EvalMath source on the Python path. Keep private runtime logs local.
