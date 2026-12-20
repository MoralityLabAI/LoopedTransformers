# Lean premise mesh

This development prototype ranks declarations, proposes tactics and runs a bounded search against live Lean states. Start in `research/lean_cgrt_hrm400` in the checkout, or the root of the local experiment bundle. See [PILOT.md](PILOT.md) for measured outcomes and failure cases.

## Run locally

Use a Python environment with the packages in `lcgrt_v3/lean_mesh/requirements.txt`. The host run used Python 3.12.10, PyTorch 2.15.0+cpu, NumPy 2.5.4 and the MCP Python SDK 1.30.0. CPU training, retrieval replay and receipt checking need no GPU or live Lean instance. Only search and the stdio tools require MCP. Use fresh output paths. The bundle includes trained weights and their metadata in `fit17`.

```powershell
$env:OMP_NUM_THREADS="2"
$env:MKL_NUM_THREADS="2"
python -m lcgrt_v3.lean_mesh.train new-fit --seed 17 --epochs 12
python -m lcgrt_v3.lean_mesh.evaluate --weights new-fit/mesh.pt --out retrieved.jsonl
python -m pytest -q lcgrt_v3/lean_mesh/test_mesh.py
```

Search uses the [LeanDojo gym](../leandojo_gym/README.md) and a working Mathlib project at `~/lcgrt-leandojo-gym/Resolution`. On Windows the bridge defaults to WSL2 with `LCGRT_WSL_DISTRO=Yukon-Ubuntu24`. Its worker uses `$HOME/lcgrt-leandojo-gym/.venv/bin/python` unless `LCGRT_LEANDOJO_PY` overrides it. The pilot used Lean 4.33.1, Pantograph 0.3.19 and LeanDojo-v2 1.0.10. The development slice records Mathlib revision `0df444a360eaa60ab8c11dca51a86af692955474`.

```powershell
python -m lcgrt_v3.lean_mesh.search small --weights new-fit/mesh.pt --modes mesh_ldt trm dense mesh lexical --budget 24 --per-module 2
python -m lcgrt_v3.lean_mesh.audit small
python -m lcgrt_v3.lean_mesh.audit small --contrast mesh_ldt trm
```

For optional GPU planning, set `LEAN_SERVER` to the absolute path to a compatible llama-server and `LEAN_GGUF` to the model file. The local run used the Prism b12178 runtime and Ternary Bonsai 2.5 27B PTQ1_0 on a laptop RTX 5080 under a vramorama lease. The server binds to loopback, uses an ephemeral key and is shut down after search. Runtime logs can include machine paths. Keep them private. The GGUF and runtime are separate dependencies.

```powershell
vramorama run --owner lean-mesh-dev --vram 11G --wait 90 --enforce-vram 512 -- python -m lcgrt_v3.lean_mesh.search live --weights new-fit/mesh.pt --modes cascade_route director director_raw director_lexical --server $env:LEAN_SERVER --gguf $env:LEAN_GGUF --budget 40 --custom lcgrt_v3/lean_mesh/contraction.lean.in
python -m lcgrt_v3.lean_mesh.audit live --custom lcgrt_v3/lean_mesh/contraction.lean.in
```

Use `--custom` only for **trusted local Lean source**. It must start with the single import `import Mathlib` and end at the final top-level theorem's `:= by`. The sample input contains no target proof. Lean elaboration can execute code and the prefix checks are not a sandbox. Omit `--custom` for Resolutions development statements. The search driver requires a matching training manifest beside the checkpoint and checks hashes of both weights and corpus.

## Retrieve through MCP

An MCP host can start the following command over stdio with its working directory set as above. Add `--custom lcgrt_v3/lean_mesh/contraction.lean.in` to scope the process to one task with ID `custom`.

```powershell
python -m lcgrt_v3.lean_mesh.service --weights new-fit/mesh.pt
```

Call `lean_goals` with an empty object to discover theorem IDs. Call `lean_context` with the task ID and current goal. With the custom input, a statement-only request looks like this.

```json
{"task_id":"custom","target":"","variables":[],"history":[],"mode":"mesh_ldt","byte_limit":1200,"beam":10}
```

For live use, send the current target, pairs of local names and types, and preceding tactic strings. The process exposes two read-only tools. A caller cannot pass an arbitrary path or execute a tactic through them. The packet includes slot, name, source and signature. The byte limit counts the compact UTF-8 JSON evidence array including delimiters. Suggestions, scores, transport framing, variable text and model prompts have separate costs. The selector uses a small in-file pool and fixed Mathlib names. It does not index the entire library or fetch remote MCP sources.

## What the policies do

- `dense` reuses a sandwich-normalized attention block for six updates. Its input adapter is projected after optimization steps. The projection alone does not certify contraction.
- `trm` shares a post-normalized token/channel mixer across two latent updates and one answer update, twice. This is a TRM-style worker. It omits the full TRM training procedure and has fewer parameters than the dense worker.
- `mesh` mixes tactic-family, premise and family-conditioned usage logits with a two-way learned gate. Workers and gate train on separate development modules. Training uses the statement and teacher-forced tactic history, whereas search uses live subgoals. No 27B parameters are updated.
- `trm_ldt` and `mesh_ldt` use the repository's lattice interpretation of LDT. Candidate sets combine by union and intersect with available slots, allowed source classes and identifier checks. This filter cannot prove a premise is applicable or rule out all omitted premises. Only Lean checks proof steps.
- `lexical` ranks by the graph's overlap, recency, definition and identifier features. `lexical_compact` and `mesh_compact` allocate the packet to earlier in-file declarations with shorter signatures and source labels. The latter combines lexical and neural ranks. These modes suit callers that already supply local variables.
- `director_raw` uses goal text, locals, recent history and a fixed fallback list. `director_lexical` also gets lexical evidence and suggestions. `director` sees the mesh packet and can reroute fallback suggestions to one additional worker. Each queries the local model on every expanded state. Model text passes a restricted tactic parser.
- `cascade` and `cascade_lexical` try a worker first. They favor `assumption` on an exact type match and request at most one model completion per theorem, on the first stall. `cascade_route` preserves a matching hypothesis name with `exact` and allows the model to route fallback suggestions. All variants deduplicate attempted state and tactic pairs, retain failed attempts and count novel subgoals toward the depth limit.

The gym loads a temporary open proof state, then performs a separate Lean compilation of every complete trace with `#print axioms`. Acceptance requires successful compilation, the gym's axiom allowlist and the exact source hash. The audit command cross-checks stored receipts and source files. Independent rechecking requires running Lean on those files in the matching Mathlib environment.
