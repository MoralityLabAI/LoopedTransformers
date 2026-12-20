# Lean proof search with typed premise retrieval

The local worker ranks Mathlib declarations for a Lean statement. It uses the words and symbols in printed types, the references from similar training statements, and a learned two-state recurrent model. A separate lattice records which entries can include their types within a byte budget. The same worker can return evidence through MCP or help run a bounded proof search. See [the development results](RESULTS.md) for the limitations.

## Run locally

Start at the extracted bundle root. From a source checkout, put both the repo root and `research/lean_cgrt_hrm400` on `PYTHONPATH`, and use the extracted directory as the data argument instead of `.`. The host used Python 3.12, PyTorch 2.15.0 CPU, NumPy 2.5.4 and SciPy 1.18.1. Install the dependencies into your Python environment if necessary.

```powershell
python -m pip install -r lcgrt_v3/lean_hybrid/requirements.txt
$env:OMP_NUM_THREADS="2"
$env:MKL_NUM_THREADS="2"
python -m lcgrt_v3.lean_hybrid.service .
```

The final command is a stdio MCP server. Configure the client to launch it with the extracted directory as the working directory. It builds a sparse index on startup. Use a client startup timeout that allows for this. All retrieval runs locally without Lean or a GPU.

| Tool | Use |
|---|---|
| `typed_premises` | Send `target`, `variables` as name/type pairs and optional `title`, `mode`, `limit` and `byte_limit`. |
| `lean_goals` | List the available statement IDs and headers. |
| `lean_context` | Send `task_id`, `target`, `variables` and `history`. An empty target uses the statement header. Returns model scores and a mix of local declarations and Mathlib evidence. |
| `lean_analogies` | Request proof sketches from earlier declarations with a `task_id`. |
| `lean_instance_steps` | Request candidate instance applications using the first 32 loop-ranked names for a `task_id`. This separate tool has its own response size. |

For example, pass this JSON object to `typed_premises`.

```json
{"title":"span_le","target":"Ideal.span s ≤ I","variables":[],"mode":"loop","limit":10,"byte_limit":1500}
```

The five ranking modes are `name`, `type`, `combined`, `linear` and `loop`. The first two return at most 12 and 16 names respectively. `combined` adds votes from similar statements and the training frequencies of names. The learned models rerank up to 96 candidates from the union of four shortlists. Name and type order break ties by library position. The input is text, so relevance scores and printed types can be misleading. Printed types use the snapshot's pretty-printer and can contain implicit arguments or ellipses.

The default limit covers **1,500 UTF-8 bytes of compact JSON for the evidence array**. It excludes model scores, the projection receipt, prompts, protocol overhead and other tools. Names have priority. For selected names the host computes the exact marginal cost of a full signature, removes infeasible upgrades through the repository's verified lattice interface, then solves the remaining 0/1 knapsack. An upgrade at zero-based rank i has integer value `1000 // (i + 2)`. This utility is a design choice. It says nothing about the truth or usefulness of a theorem.

## Try a trusted theorem

The [local gym](../leandojo_gym/README.md) must be configured for live checks. This host uses WSL, Lean 4.33.1 and the Lake project `~/lcgrt-leandojo-gym/Resolution`. The Mathlib revision is `0df444a360eaa60ab8c11dca51a86af692955474`. Treat Lean files as executable code. Only use trusted inputs. The text filters do not provide isolation.

Use an input file with a single `import Mathlib`, earlier declarations if needed, and a final unindented theorem or lemma with a simple identifier, ending at `:= by`. Use a fresh output directory.

```powershell
python -m lcgrt_v3.lean_hybrid.solve . examples/Hausdorff.lean.in proof-run
```

The runner tries earlier proofs, then a typeclass application with optional simplification, then search. It saves the accepted source in `proof-run/proof.lean`. A custom request through MCP uses `python -m lcgrt_v3.lean_hybrid.service . --custom examples/Hausdorff.lean.in` and ID `custom`. The MCP caller cannot submit a file path.

For optional 27B escalation set `LEAN_SERVER` and `LEAN_GGUF` to compatible local executables and weights. The controller starts only when the specialized workers and the first cheap root actions fail. This command uses the GPU scheduler on the research host.

```powershell
vramorama run --owner lean-typed-dev --vram 11G --wait 90 --enforce-vram 512 --no-keep-awake -- python -m lcgrt_v3.lean_hybrid.solve . my-goal.lean.in another-run --server $env:LEAN_SERVER --gguf $env:LEAN_GGUF
```

## Check or reproduce the evidence

Run these commands independently from the extracted directory. The audit can recompute every recorded context packet with the supplied weights. The proof verifier checks source digests and recorded certificates. To check the mathematics independently, run `lake env lean /absolute/path/to/proof.lean` from the matching Lake project.

```powershell
python -m pytest -q lcgrt_v3/lean_hybrid/test_hybrid.py
python -m lcgrt_v3.lean_hybrid.score . typed-coverage
python -m lcgrt_v3.lean_hybrid.audit . paired-typed --replay
python -m lcgrt_v3.lean_hybrid.diagnostics paired-typed typed-coverage
python -m lcgrt_v3.lean_hybrid.instantiate . instances --packets typed-coverage --audit
python -m lcgrt_v3.lean_hybrid.fit branch24 printable.jsonl refit
```

To regenerate all rankings, call `python -m lcgrt_v3.lean_hybrid.score . new-coverage` in a fresh directory for outputs. The script only opens evaluation labels after the rankings are written. For scoring, supply `--sources resolution-dev.json` once using the matching local export, or copy the bundled `references.json` to the new output directory and repeat the command.

For full data reconstruction use the following steps. Keep the original `fit17`, `decision`, `fresh/queries.json` and `geometry.jsonl` from the bundle. Work in a fresh directory, with the Python packages importable. The Lean export writes a new file using `LEAN_TYPE_INDEX`. Select an absolute path for `printable.jsonl` in the Lean environment. Run `lake env lean /path/to/ExportTypes.lean` and `python3 /path/to/extract.py . /path/to/resolution-dev.json` from the Lake project. The export contains trusted local research sources, including development proofs, and should stay separate from inference.

```powershell
python -m lcgrt_v3.lean_hybrid.corpus resolution-dev.json fresh/queries.json geometry.jsonl branch24
python -m lcgrt_v3.lean_hybrid.roots branch24 branch24/roots.json
python -m lcgrt_v3.lean_hybrid.recover branch24
python -m lcgrt_v3.lean_hybrid.fit branch24 printable.jsonl typed
vramorama run --owner lean-typed-dev --vram 11G --wait 90 --enforce-vram 512 --no-keep-awake -- python -m lcgrt_v3.lean_hybrid.trial . paired-typed --server $env:LEAN_SERVER --gguf $env:LEAN_GGUF
python -m lcgrt_v3.lean_hybrid.audit . paired-typed --replay
python -m lcgrt_v3.lean_hybrid.score . typed-coverage --sources resolution-dev.json
python -m lcgrt_v3.lean_hybrid.diagnostics paired-typed typed-coverage
python -m lcgrt_v3.lean_hybrid.instantiate . instances --packets typed-coverage
```

Use the checkout's `research_gym/scripts/evalmath_fsi_gate.py` with `--cases paired-typed/paired.jsonl --registration paired-typed/scope.json --report paired-typed/fsi.json` and EvalMath revision `814bc8f4bdac895f13c2811a204ba711503b8516` on the Python path. Keep runtime logs private. The controller, Lean project, full Resolutions source export and EvalMath checkout are separate dependencies. Optional CPU-only trials can omit both controller flags. They are a different intervention and need their own output folder.
