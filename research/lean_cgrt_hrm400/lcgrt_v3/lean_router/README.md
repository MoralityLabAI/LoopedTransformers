# Choosing Lean workers from compiler feedback

The controller reads a theorem statement and a bounded packet of Mathlib premises. It orders up to three proof attempts. The host owns the menu, proof construction and acceptance check. A local language model can choose among those workers. Its replies cannot introduce tactic text.

[Development results](RESULTS.md) cover the limits of the comparison. Everything in this directory operates on trusted local files. Lean input, imported modules and the Python tools are executable. The text filters and receipts do not isolate untrusted code.

## Live use

Start in the extracted bundle. The experiment used Python 3.12, PyTorch 2.15.0, MCP 1.30.0 and the [local Lean gym](../leandojo_gym/README.md) in WSL. The Lake project uses Lean 4.33.1 with Mathlib revision `0df444a360eaa60ab8c11dca51a86af692955474`. The CPU-only router requires no language model. A source checkout needs both the repository root and `research/lean_cgrt_hrm400` on `PYTHONPATH`.

```powershell
python -m pip install -r lcgrt_v3/lean_hybrid/requirements.txt
$env:OMP_NUM_THREADS="2"
$env:MKL_NUM_THREADS="2"
python -m lcgrt_v3.lean_router.solve . route/weights examples/Router.lean.in run1 --mode mesh
```

Use a fresh output directory. A custom input must have a single `import Mathlib` line, any required local context and a final unindented theorem or lemma with a simple or qualified name ending at `:= by`. Only host-selected files are used. The solver tries a [relation proof](../lean_chain/README.md) first when applicable. Otherwise it calls the local `typed_premises` tool, checks the returned names and types against the index and builds candidate scripts. The host compiles each chosen script separately. It writes `proof.lean` only on a successful check of the exact source digest and permitted axioms. `result.json` records failures as well as successes.

For a single recurrent router use `--mode loop`. The three-seed average uses `--mode mesh`. For optional third-attempt escalation, use `--mode loop --server PATH --gguf PATH` with compatible llama.cpp binaries. The model starts only after the first two portfolio attempts fail. The local service uses loopback. Model weights, inference executable, Lean installation and full upstream project are separate dependencies. On a shared GPU use the host scheduler.

## Offline replay

The following checks recompute all schedules and paired outcomes from the included models and verify that observed action IDs, scripts, contexts, successful file hashes and axiom messages match the saved compiler output. `checks` also revalidates the 27B selections against the generated prompts. It does not rerun the 27B model. The raw receipts are local evidence. For independent mathematical checks, compile the actual Lean files.

```powershell
python -m pytest -q lcgrt_v3/lean_router/test_router.py
python -m lcgrt_v3.lean_router.checks . route
python -m lcgrt_v3.lean_router.ablate route route/reduction check
python -m lcgrt_v3.lean_router.model route new-weights
```

The final line retrains the models from scratch. The bundle uses JSON for these tiny checkpoints. Keep the original `route/weights` for comparison. In the trusted Lake project, use the following commands with absolute Linux paths and a new destination.

```bash
lake env lean "$BUNDLE/route/reduction/isUnit_one_add_X.lean"
lake env python3 "$BUNDLE/lcgrt_v3/lean_router/standalone.py" "$BUNDLE/route" "$BUNDLE/recheck.jsonl"
```

## Full reproduction

A fresh run needs the earlier typed bundle and the separate local Desingularization development export. Generate it with the [typed retrieval instructions](../lean_hybrid/README.md). Keep all training source files separate from live queries. The source split allows one to four tactic blocks for stratification. The inference records for a target end at its proof boundary. The initial two commands read only allowed development sources. In the examples the new working directory is `trial`.

```powershell
python -m lcgrt_v3.lean_router.split . resolution-dev.json trial
python -m lcgrt_v3.lean_router.imitate . resolution-dev.json trial
python -m lcgrt_v3.lean_router.collect . trial
python -m lcgrt_v3.lean_router.actions . trial
python -m lcgrt_v3.lean_router.ballot . trial trial/controller SERVER GGUF private-runtime.log
```

Run the three compiler jobs in the Lake project, choosing concurrency to fit available memory. The first two jobs are for training and the last is for evaluation. Each worker loads Mathlib once and uses a separate command state for each theorem and candidate. `watch.py` is a native Linux supervisor that saves completed rows, stops its own process group on a stalled case and resumes with unstarted cases. A timeout is never a successful proof. An incomplete evaluation panel fails validation. The archived run includes original traces, a separately recorded training timeout and corrected receipts for single-command modifiers. The current source generator positions those modifiers correctly from the start.

```bash
for i in 0 1 2
do
  python3 "$BUNDLE/lcgrt_v3/lean_router/watch.py" "$TRIAL/jobs$i.jsonl" "$TRIAL/trace$i.jsonl"
done
```

Train and freeze the schedules before reading evaluation labels. The outcome ledger verifies the input digest on every response. The final statistical gate command requires the repository and the pinned EvalMath package at revision `814bc8f4bdac895f13c2811a204ba711503b8516` on `PYTHONPATH`.

```powershell
python -m lcgrt_v3.lean_router.ledger . trial train
python -m lcgrt_v3.lean_router.model trial trial/weights
python -m lcgrt_v3.lean_router.policy trial trial/weights
python -m lcgrt_v3.lean_router.ledger . trial dev
python -m lcgrt_v3.lean_router.evaluate . trial trial/weights trial/scores
python -m lcgrt_v3.lean_router.checks . trial --gates
```

For the two premise-deletion checks, use `python -m lcgrt_v3.lean_router.ablate trial trial/reduction prepare`. Run the compiler on `inputs.jsonl` with destination `lean.jsonl` inside that reduction directory. Use `score` in place of `prepare` to emit minimized proofs. Different machine loads change timings, timeout behavior and potentially which cases supply labels. The saved evidence is required for exact replay of this run. For the separate evaluation example, use `trial/posthoc` and append `--dev` to the prepare, score and check commands. The case is selected after scoring to inspect its proof dependencies.
