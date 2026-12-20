# Composing short Lean proofs

The worker builds short scripts from statement shapes, selected earlier declarations and a typed MCP packet. The existing three-checkpoint [router](../lean_router/README.md) fills unused slots. Lean checks up to three distinct programs. See [development results](RESULTS.md) for the limits of the evidence.

The commands assume the extracted bundle, Python 3.12, the [local Lean gym](../leandojo_gym/README.md) and the router's Lean 4.33.1 environment with Mathlib `0df444a360eaa60ab8c11dca51a86af692955474`. A source checkout needs the repository root and `research/lean_cgrt_hrm400` on `PYTHONPATH`, plus the bundle's data and CPU checkpoints. Use a copy of the bundle for new runs. Run only trusted local Lean files and imports. The program filters help prevent mistakes and provide no sandbox.

## Try a new statement

```powershell
python -m pip install -r lcgrt_v3/lean_hybrid/requirements.txt
$env:OMP_NUM_THREADS="2"
$env:MKL_NUM_THREADS="2"
python -m lcgrt_v3.lean_compose.solve . route/weights compose/Difference.lean.in my-result
```

For a different theorem, supply a file with one `import Mathlib`, necessary declarations and a final unindented theorem or lemma ending at `:= by`. Use a new destination. The host asks the local `typed_premises` MCP tool for up to six names and their available signatures within 1,600 bytes. It verifies the packet against the local index. No language model server or GPU is required.

`result.json` records the packet, fallback order, schedule, execution and compiler certificates. The worker emits `proof.lean` only after the compiler accepts the intended source and reports allowed axioms. The host does not use arbitrary text from the retrieved signatures as tactic code. The matcher recognizes a limited surface grammar and English-letter identifiers. Unsupported syntax may lead to abstention or failed attempts. Earlier definitions can be multiline, but the matching rules inspect only selected lines.

## Replay the included evidence

```powershell
python -m pytest -q lcgrt_v3/lean_compose/test_compose.py
python -m lcgrt_v3.lean_compose.evaluate . route compose --check
```

The offline check regenerates the small-router schedules, validates the baseline compiler ledger and typed packets, reconstructs the exact jobs, checks the successful witness bytes and repeats the early-stop comparison. It checks the saved demonstration against its schedule and certificate. It does not start an MCP server or compiler. The nine tests also exercise rejection of altered inputs, reports, axioms and mismatched source hashes.

To perform independent checks in the trusted Lake project, use absolute paths. Set `BUNDLE` to the extracted directory and choose a new output path. Each proof is checked in its own Lean process. The shorter examples have no project-specific prerequisites.

```bash
lake env lean "$BUNDLE/lcgrt_v3/lean_compose/Examples.lean"
lake env python3 "$BUNDLE/lcgrt_v3/lean_compose/recheck.py" "$BUNDLE/compose/dev.proofs" "$BUNDLE/new-recheck.jsonl"
```

## Rebuild the trial from the included fixed packets

Generate the compiler inputs on the Python host. The trial directory is created on the first command.

```powershell
python -m lcgrt_v3.lean_compose.batch . route trial/dev.jobs.jsonl
python -m lcgrt_v3.lean_compose.batch . route trial/train.jobs.jsonl --tag train
```

In the Lake project, set `TRIAL` to the absolute path of that directory.

```bash
for tag in dev train
do
  lake env lean --run "$BUNDLE/lcgrt_v3/lean_router/Batch.lean" "$TRIAL/$tag.jobs.jsonl" "$TRIAL/$tag.trace.jsonl"
done
```

Back on the Python host, run `python -m lcgrt_v3.lean_compose.evaluate . route trial`. This writes the scores and proof files. Fresh timings may differ. For the optional paired evidence report, use the full repository's `research_gym` and EvalMath revision `814bc8f4bdac895f13c2811a204ba711503b8516` with its `src` on `PYTHONPATH`. Run `python -m lcgrt_v3.lean_compose.gate trial`. Adding `--check` to `gate compose` verifies the original report. The [router guide](../lean_router/README.md) describes regenerating the earlier model checkpoints, six-premise packets and baseline evidence.
