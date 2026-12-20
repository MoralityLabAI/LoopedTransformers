# Lean import selection and goal feedback

See [the experiment](RESULTS.md) for the evidence and limitations. The default live solver needs the small workers and a Lean environment. The 27B worker is optional. Only use trusted Lean sources and trusted Lake projects. Lean elaboration can run code.

## Replay without a GPU or Lean

The evidence bundle has the code, `imports` and the earlier `transfer` models side by side. Use Python 3.12, PyTorch and [the project dependencies](../lean_hybrid/requirements.txt). In a checkout, include both the repo root and `research/lean_cgrt_hrm400` on `PYTHONPATH`. In the bundle, run from the extraction root.

```powershell
$env:OMP_NUM_THREADS="2"
$env:MKL_NUM_THREADS="2"
$env:PYTHONUTF8="1"
python -m lcgrt_v3.lean_imports.check imports --rank
python -m lcgrt_v3.lean_imports.check imports --live lcgrt_v3/lean_imports/Residual.lean.in imports/live
python -m pytest -q lcgrt_v3/lean_imports
```

The first command re-ranks 798 statements, reconstructs all original proposals and checks the saved Lean results, packet reductions and separate diagnostic runs. Omit `--rank` for a faster check. The second command reconstructs both paths of the custom example and checks the saved state transition, source bytes and certificate. Neither command starts a new compiler. To reproduce the paired statistics use `python -m lcgrt_v3.lean_imports.gate imports --check` with the repository bridge and pinned EvalMath source on `PYTHONPATH`.

## Run as a context service

```powershell
python -m lcgrt_v3.lean_imports.service imports
```

Use a local MCP stdio client. The host registers the 12 panel prefixes on startup. To register only one trusted file, append `--custom lcgrt_v3/lean_imports/Residual.lean.in`. Use `custom` for its ID. Begin with `import Mathlib`, inline earlier modules in numbered `section RouterParent0` through `end RouterParent0` blocks, then local declarations. End at an unindented theorem or lemma whose header ends in `:= by`. A source without parent markers has only local candidates.

- `statements` lists registered IDs and declarations.
- `rule_context` accepts e.g. `{"task_id":"a71a93d6d01efff7","mode":"mesh","compact":true}`. Available modes are `empty`, `local`, `prior`, `trm`, `graph`, `mesh`, `parent` and `all` for comparisons. Each individual evidence array contains at most two names, their origin and optional signatures, up to 800 UTF-8 bytes. Compact mode preserves the deterministic host scripts. Keep full signatures when prompting another model.
- `remaining_goal` accepts e.g. `{"task_id":"custom","target":"dist ((B ∘ A) x) ((B ∘ A) z) ≤ b * a * dist x z","used":["residual_error_bound","two_stage_fixed"],"budget":705}`. It returns at most one fresh name, preferring a local lemma. The host obtains the target directly from Lean, checks the receipt and enforces the cumulative limit. The server only ranks registered premises. A client-supplied goal is never compiled by this service.

## Run an interactive proof

Use the repository's [Pantograph gym](../leandojo_gym) and [configuration](../lean_guidance/mine.py) with the trusted Resolution project at `~/lcgrt-leandojo-gym/Resolution`. The recorded runs used Lean 4.33.1, Pantograph 0.3.19 and LeanDojo v2 1.0.10. Use fresh run directories.

```powershell
python -m lcgrt_v3.lean_imports.solve imports lcgrt_v3/lean_imports/Residual.lean.in fresh-static
python -m lcgrt_v3.lean_imports.feedback imports lcgrt_v3/lean_imports/Residual.lean.in fresh-feedback
```

Each command owns its MCP child process and starts from a single Lean root. The static command tries up to three complete scripts. Add `--server PATH_TO_SERVER --gguf PATH_TO_MODEL --gpu-layers 99` to let the optional local model propose a final tactic after two failures. The feedback command can retain a partial proof after the second step and ask for one more premise. It writes `result.json` and, only on certified success, `proof.lean`. The live host qualifies unambiguous simple parent namespaces. This is a limited source scanner, so complex Lean scopes may still need manual resolution. The immutable batch replay uses the original short names.

## Repeat compiler checks

In a trusted Lake project set `B` to the absolute path of the bundle. The recorded Mathlib revision was `0df444a360eaa60ab8c11dca51a86af692955474`. The following creates a new JSONL ledger and requires that all 14 complete sources compile independently. Change `imports/proofs` to `imports/scope/proofs` or `imports/qualified/proofs` for the diagnostics, choosing a new output file each time.

```bash
lake env python3 "$B/lcgrt_v3/lean_compose/recheck.py" "$B/imports/proofs" "$B/recompiled.jsonl"
lake env lean "$B/imports/feedback/proof.lean"
```

## Retrain and repeat the trial

Use a separate scratch root. Copy `transfer/weights` and create a fresh `imports` directory with copies of `fit.jsonl`, `queries.jsonl`, `corpus.json`, `split.json` and `panel.json`. Put the extracted code on `PYTHONPATH`. To instead recreate the source split from the original development export, put `resolution-dev.json`, `transfer` and `apply` beside the future `imports` directory and run `python -m lcgrt_v3.lean_imports.data . imports` before training. The original source export is separate.

```bash
python -m lcgrt_v3.lean_transfer.model imports imports/weights
python -m lcgrt_v3.lean_imports.plan imports
python -m lcgrt_v3.lean_imports.plan imports --rank
python -m lcgrt_v3.lean_imports.project imports
python -m lcgrt_v3.lean_imports.director imports "$SERVER" "$GGUF" runtime.log --gpu-layers 99
```

The first four steps suffice for new small-model rankings and MCP packets. The last step requires the local GGUF and a compatible llama-server. The archived configuration records their hashes. Freeze all proposals before copying the original `labels.jsonl` or running `python -m lcgrt_v3.lean_imports.data . imports --reveal` on the source export. Run `python -m lcgrt_v3.lean_imports.measure imports --rank-only` for reference-name agreement.

For the complete proof comparison set `R` to the scratch root and run the following from the trusted Lake project. Then run the verification commands from the scratch root.

```bash
lake env lean --run "$B/lcgrt_v3/lean_router/Batch.lean" "$R/imports/director/jobs.jsonl" "$R/imports/trace.jsonl"
python -m lcgrt_v3.lean_imports.measure "$R/imports" --rerun
lake env python3 "$B/lcgrt_v3/lean_compose/recheck.py" "$R/imports/proofs" "$R/imports/standalone.jsonl"
python -m lcgrt_v3.lean_imports.measure "$R/imports" --verify --rerun
```

The optional follow-ups run in the order `slices`, `scope`, `qualify`. For each module run `python -m lcgrt_v3.lean_imports.MODULE imports prepare`. Use the same batch runner with both `jobs.jsonl` and `trace.jsonl` under its directory, respectively `imports/slice`, `imports/scope` or `imports/qualified`. Then run the module with `score`, recheck its proofs if any, and use `check` to validate. Timings, trained weights, generations and diagnostics can change on other systems. Keep fresh runs separate from the archive and never transfer receipts to modified jobs.
