# Applying imported and local Lean premises

Start with [the results](RESULTS.md). The argument pointers and the import-aware tool are experimental. All decisions use explicit Lean identifiers, short fixed tactic forms and local CPU workers. The caller retains control of the proof budget and Lean remains the verifier.

## Use the MCP tool

Run from the extracted bundle with Python 3.12, PyTorch and the dependencies in [the retrieval package](../lean_hybrid/requirements.txt). In a source checkout put the root and `research/lean_cgrt_hrm400` on `PYTHONPATH` and supply the extracted data directories side by side. The tool can run without Lean. Accept only trusted local source for compilation. Lean elaboration can execute code.

```powershell
$env:OMP_NUM_THREADS="2"
$env:MKL_NUM_THREADS="2"
python -m lcgrt_v3.lean_apply.service apply
```

Use stdio. Call `statements` with no arguments, then `context_pair` with an object such as `{"task_id":"3017a63501944c19"}`. Pass the optional integer `limit` of 1, 2 or 3 to restrict the packet. The response contains up to three premise names and optional signatures. `source` is `parent` or `local`. The 800-byte cap applies to the compact UTF-8 evidence array. Protocol fields, diagnostics, the statement and the original Lean context are separate. The server reads only its registered inputs and never compiles caller text.

For a trusted custom file pass `--custom my.lean.in` at launch. The file begins with `import Mathlib` and contains earlier declarations followed by one final unindented lemma or theorem ending at `:= by`. The host must inline any dependency sections before the local declarations. Use `section RouterParent0` through `end RouterParent0` and number later sections consecutively. Without these markers all names are local. The paired proof builder targets imported rules. For a file with only local declarations use [local-first search](../lean_transfer/README.md).

The following host command starts its own stdio subprocess, checks each packet against an independent in-process computation and writes up to three attempts per goal. Use a fresh directory. The bundled diagnostic keys were selected after inspecting local failures.

```powershell
python -m lcgrt_v3.lean_apply.service apply --out demo --keys 3fd74e7202e5c29c cbf67e8eed5ce2f1 3017a63501944c19 c1c6831e4713d270 a7296840992eb999
```

For two hints use `--limit 2` in both the host command and `verify_join`. For one custom file replace `--keys` and the IDs with `--custom my.lean.in`. Pass the same custom option to `verify_join`. To check new jobs, run the next commands from a trusted Lake project with Mathlib. Set `B` to the absolute path of the extracted bundle and `PYTHONPATH` to include it. The original environment was Lean 4.33.1 with Mathlib revision `0df444a360eaa60ab8c11dca51a86af692955474`. The Python verification steps can run on a separate host that sees the same bytes.

```bash
lake env lean --run "$B/lcgrt_v3/lean_router/Batch.lean" "$B/demo/jobs.jsonl" "$B/demo/trace.jsonl"
python -m lcgrt_v3.lean_apply.verify_join "$B/apply" "$B/demo"
lake env python3 "$B/lcgrt_v3/lean_compose/recheck.py" "$B/demo/proofs" "$B/demo/standalone.jsonl"
python -m lcgrt_v3.lean_apply.verify_join "$B/apply" "$B/demo" --check
```

The recheck command requires at least one accepted proof. A failed context aborts diagnostic verification. The separate frozen trial counts that event as an unsolved case. Proof hashes refer to exact source bytes. Keep the full inlined context, line endings and final axiom query.

## Verify recorded evidence without compiling

```powershell
python -m lcgrt_v3.lean_apply.assess apply --check --rerun
python -m lcgrt_v3.lean_apply.verify_join apply apply/join --check
python -m lcgrt_v3.lean_apply.ablate apply --check
python -m lcgrt_v3.lean_apply.compact apply
python -m pytest -q lcgrt_v3/lean_apply
```

`--rerun` reconstructs all 6,225 prediction sets and 924 ranked packets. Omitting it replays the recorded decisions. Both paths rebuild the scripts, bind receipts to the complete inputs, check axioms and recompute the summaries. The separate `gate apply --check` command requires the repository FSI-01 bridge and pinned EvalMath package on `PYTHONPATH`.

## Reproduce the two-name comparison

In a working copy with the paired trial results and fresh output paths, run `python -m lcgrt_v3.lean_apply.ablate apply`. Use the Lean batch command with `apply/ablation` in place of `demo`, then run `python -m lcgrt_v3.lean_apply.ablate apply --score`. The resulting ledger checks both local hints together, either alone, and neither. The following commands reproduce the two-name MCP query and compare the returned first scripts and contexts byte for byte with the accepted first-hint attempts. There is no need to run the extra fallback scripts for that comparison.

```powershell
python -m lcgrt_v3.lean_apply.service apply --out apply/small --limit 2 --keys 3fd74e7202e5c29c 3017a63501944c19 c1c6831e4713d270
python -m lcgrt_v3.lean_apply.compact apply
```

## Retrain and reproduce the main trial

The bundle contains training inputs and evaluation labels. For a new run create a scratch root with a copy of `transfer` and an empty `apply` directory. Copy `fit.jsonl`, `queries.jsonl`, `panel.json` and `data.json` from the supplied `apply` directory. Retain the original records elsewhere. From the scratch root run the following commands with the package on `PYTHONPATH`.

```bash
python -m lcgrt_v3.lean_apply.pointer apply
python -m lcgrt_v3.lean_apply.plan apply
```

After freezing, copy the original `labels.jsonl` into the new `apply` directory. To rebuild the argument summary run the following command.

```bash
python -c "from pathlib import Path; from lcgrt_v3.lean_apply.readout import evaluate; from lcgrt_v3.lean_guidance.split import save; p=Path('apply'); save(p/'arguments.json',evaluate(p))"
```

Run the same Lean batch command with `apply` in place of `demo`, then `python -m lcgrt_v3.lean_apply.assess apply`. Recompile emitted sources through `recheck.py` and add `--check` to the assessment. Fresh fits may differ across machines. Never reuse a trace for changed jobs.

For the original extraction use `python -m lcgrt_v3.lean_apply.data . apply` **instead of** copying the four data files, with a nonexistent output directory. After training and freezing run `python -m lcgrt_v3.lean_apply.readout . apply` **instead of** copying labels. Both commands need the original unsealed development source export, plus earlier split manifests. The export is omitted from the bundle. The recorded inputs and outputs suffice to check predictions and compile the proof files.
