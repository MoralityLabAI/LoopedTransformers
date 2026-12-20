# Local context for Lean

This package adds a read-only local MCP tool and small, CPU-trained rankers. It runs alongside the [Mathlib worker](../lean_hybrid/README.md), the [script router](../lean_router/README.md) and the [composition worker](../lean_compose/README.md). See [results](RESULTS.md) before interpreting a score.

## Live inference

Start in an extracted copy of the experiment bundle. Source checkouts need the repository root and `research/lean_cgrt_hrm400` on `PYTHONPATH`, plus the bundle data. The experiment used Python 3.12, PyTorch on CPU, the local WSL [Lean gym](../leandojo_gym/README.md), Lean 4.33.1 and Mathlib revision `0df444a360eaa60ab8c11dca51a86af692955474`. The weights and byte-limited context tool work without a running Lean project. Checking new proofs requires the gym. Use only trusted local inputs and imports. Lean elaboration can execute code.

```powershell
python -m pip install -r lcgrt_v3/lean_hybrid/requirements.txt
$env:OMP_NUM_THREADS="2"
$env:MKL_NUM_THREADS="2"
python -m lcgrt_v3.lean_transfer.solve . transfer transfer/Bound.lean.in my-run --mode hybrid --additional-only --local-first
```

Supply a fresh output directory. A trusted custom input needs one `import Mathlib` line, the required earlier context and a final unindented theorem or lemma ending at `:= by`. The host accepts proofs only with matching source digests and allowed axioms. The local-first mode can try up to two direct applications before it loads the Mathlib index. Failed attempts count toward the three-script total. The fallback deduplicates programs and fills remaining slots. No generative model call is required.

To repeat the eager comparison use `--specialize` in place of `--local-first`. Without either option the original local policies use the generic application and simplification builders after the first existing router action, subject to capacity. The original trial chose between lexical, TRM-style and graph rankings. The new hybrid and specialization modes are exploratory.

## Local MCP integration

Launch the following command as a persistent stdio server. Omit `--custom` to expose the 27 development tasks in the bundle.

```powershell
python -m lcgrt_v3.lean_transfer.service transfer --custom transfer/Bound.lean.in
```

Call `lean_statements` with an empty object, then `local_context`. The server accepts no file path or executable tactic from the MCP caller. The optional `target` argument supplies a displayed subgoal for reranking.

```json
{"task_id":"custom","mode":"hybrid","byte_limit":800,"limit":3,"additional_only":true}
```

The bound applies to the compact UTF-8 JSON evidence array. It excludes the explanatory receipt, model metadata and protocol framing. The packet preserves the selected name order and uses the earlier discrete budget projection to choose which signatures also fit. `additional_only` excludes names already visible in the input under the token matcher. Leave it off for general proving if a visible definition might need unfolding.

The `trm` and `graph` rankings average three checkpoints each. `hybrid` keeps the first three TRM-style names and orders them by the graph votes. Smaller byte limits can drop names. The `recent`, `lexical`, `linear` and `single` controls are available. The service ranks earlier declarations in the current file, skipping synthetic parent sections. It does not establish applicability or semantic dependencies.

## Replay

From the bundle root, run the checks below. The offline checker regenerates decisions from the saved inputs and checkpoints. It verifies proof jobs, ordered receipts and source bytes, then checks the two live examples, the specialization diagnosis and the 108 recorded MCP responses. It does not rerun Lean, the services or timed trials.

```powershell
python -m pytest -q lcgrt_v3/lean_transfer
python -m lcgrt_v3.lean_transfer.checks . transfer
```

For `--gates`, use the full checkout with `research_gym/scripts/evalmath_fsi_gate.py` and add the pinned EvalMath `src` directory at revision `814bc8f4bdac895f13c2811a204ba711503b8516` to `PYTHONPATH`. Retrain into a separate directory with `python -m lcgrt_v3.lean_transfer.model transfer new-weights`.

In the trusted Lake project set `BUNDLE` to the absolute extracted path. Choose unoccupied outputs.

```bash
lake env lean "$BUNDLE/transfer/lazy/proof.lean"
lake env python3 "$BUNDLE/lcgrt_v3/lean_compose/recheck.py" "$BUNDLE/transfer/proofs" "$BUNDLE/recompiled.jsonl"
lake env python3 "$BUNDLE/lcgrt_v3/lean_compose/recheck.py" "$BUNDLE/transfer/coverage/proofs" "$BUNDLE/coverage-check.jsonl"
```

## Rebuild the panels

This requires the separate trusted `resolution-dev.json` export described in the typed retrieval guide. The evaluation labels are extracted in a separate step after prediction. The parser performs approximate textual extraction. Only the designated unsealed development export is supported.

```powershell
python -m lcgrt_v3.lean_transfer.panel . resolution-dev.json trial
python -m lcgrt_v3.lean_transfer.data . resolution-dev.json trial
python -m lcgrt_v3.lean_transfer.library . trial
python -m lcgrt_v3.lean_transfer.coverage . resolution-dev.json trial
python -m lcgrt_v3.lean_transfer.model trial trial/weights
python -m lcgrt_v3.lean_transfer.plan . trial
python -m lcgrt_v3.lean_transfer.readout . resolution-dev.json trial
python -m lcgrt_v3.lean_transfer.additional trial
python -m lcgrt_v3.lean_transfer.overlap . trial
python -m lcgrt_v3.lean_transfer.warm trial
python -m lcgrt_v3.lean_transfer.diagnostic trial prepare
```

In the trusted Lake project set `TRIAL` to the absolute trial path. Compile each group.

```bash
for group in "$TRIAL" "$TRIAL/coverage" "$TRIAL/specialize"
do
  lake env lean --run "$BUNDLE/lcgrt_v3/lean_router/Batch.lean" "$group/jobs.jsonl" "$group/trace.jsonl"
done
```

On the Python host, run `python -m lcgrt_v3.lean_transfer.retry trial prepare`. Compile `retry.jsonl` into `retry.trace.jsonl` using the same Lean runner. Then run `python -m lcgrt_v3.lean_transfer.prop_slice trial prepare` and compile `props.jsonl` into `props.trace.jsonl`. These two diagnostics change the context and are scored separately from the main results. On the host, finish scoring.

```powershell
python -m lcgrt_v3.lean_transfer.assess . trial
python -m lcgrt_v3.lean_transfer.diagnostic trial score
python -m lcgrt_v3.lean_transfer.retry trial score
python -m lcgrt_v3.lean_transfer.prop_slice trial score
python -c "from pathlib import Path; from lcgrt_v3.lean_transfer.coverage import audit; audit(Path('.'),Path('trial'))"
python -m lcgrt_v3.lean_transfer.gate trial
```

The final gate requires EvalMath. The comprehensive bundle checker also expects the original named demonstrations, standalone witness receipts and timing records. New runs may have different timings, errors and outcomes.
