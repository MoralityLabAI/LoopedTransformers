# Lean Join

Read the [results](RESULTS.md) and the [twelve named examples](NamedWitnesses.lean). The package searches for two theorem applications that can determine one shared existential witness. It records exactly which Lean scripts closed. It uses local models and stdio MCP.

## Try it

From the extracted archive use Python 3.12 with `python -m pip install -r lcgrt_v3/lean_hybrid/requirements.txt`. Recorded versions were Python 3.12.10, PyTorch 2.15.0+cpu, NumPy 2.5.4, SciPy 1.18.1, MCP 1.30.0 and pytest 9.1.1. In a repository checkout put the root and `research/lean_cgrt_hrm400` on `PYTHONPATH` and pass the extracted directory as the data root.

Use a trusted Lean 4.33.1 project with Mathlib revision `0df444a360eaa60ab8c11dca51a86af692955474`. Windows users need the bundle on C and a WSL Lake project at `~/lcgrt-leandojo-gym/Resolution`. The default WSL distribution is `Yukon-Ubuntu24`. Set `LCGRT_WSL_DISTRO` to change it. On Linux run from the trusted Lake project with the bundle root on `PYTHONPATH` and pass absolute paths. Check a standalone file directly with `lake env lean /absolute/path/to/NamedWitnesses.lean`.

The following PowerShell example runs the dispatcher from the bundle root. It opens the structural expert and loads the neural server only if a goal needs it. No 27B model is needed.

```powershell
$env:PYTHONUTF8 = "1"
$env:OMP_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"
$example = "lcgrt_v3/lean_join/Examples.in"
python -B -m lcgrt_v3.lean_join.dispatch . $example new-run
```

Each input line is a trusted Lean declaration header, after the name and before the proof assignment. Use an explicit existential type and two conjuncts. Omit theorem names, imports and proofs. For example

```lean
{X : Type*} [TopologicalSpace X] (s : Set X) : ∃ K : Set X, s ⊆ K ∧ IsClosed K
```

A fresh output directory receives `Witnesses.lean` and `dispatch.json`. Failed cases stay in the trace. The dispatcher attempts pairs sharing a witness operation, an intersection construction for a restricted least-subobject pattern, then the small learned and symbolic workers with live goal feedback. The parser is limited to a fragment of printed syntax. More complex binders, local notation, further connectives and coercions may defeat retrieval or elaboration.

Only use trusted local Lean inputs and data. Lean elaboration can execute metaprograms. The host checks the returned declaration names against local exports, constructs a fixed repertoire of actions and accepts only an error-free proof with an allowed axiom report. These checks cannot sandbox an untrusted Lean file.

## Replay saved evidence

The following commands consume the recorded outputs. The two statistical commands require EvalMath revision `814bc8f4bdac895f13c2811a204ba711503b8516` with its `src` directory added to `PYTHONPATH`. Replaying the numerical ranks uses the small CPU weights. Replaying the votes checks their input digests and decisions without calling the large model.

```powershell
python -B -m pytest -p no:cacheprovider -q lcgrt_v3/lean_join
python -B -m lcgrt_v3.lean_join.audit . --verify --rerank --check-lean
python -B -m lcgrt_v3.lean_join.repair . --verify
python -B -m lcgrt_v3.lean_join.solve . $example join/examples --verify
python -B -m lcgrt_v3.lean_join.operator_search . $example join/operators --verify
python -B -m lcgrt_v3.lean_join.dispatch . $example join/dispatch --verify
python -B -m lcgrt_v3.lean_join.extra . --verify
```

The audit regenerates the exercise pool, prefix selection, rank packets, search decisions, proof bundle and paired reports, then checks the saved axiom reports. To obtain fresh kernel evidence compile the supplied Lean files. The raw generated collections preserve compiler warnings. The named edition simplifies the inverse proof and removes identifiers from the theorem names.

## Rebuild the experiment

Use a fresh data root containing only the permitted `printable.jsonl`, `focus/shapes.jsonl` and an empty `join` folder. The controller comparison needs an installed llama-server compatible with the bundled local controller wrapper, plus the local Ternary Bonsai 2.5 27B PTQ1_0 GGUF. The binary and model digests are in `join/controller.json`. These commands create new outputs.

```powershell
python -B -m lcgrt_v3.lean_join.mine $fresh
python -B -m lcgrt_v3.lean_join.screen $fresh
python -B -m lcgrt_v3.lean_join.snapshot $fresh 120
python -B -m lcgrt_v3.lean_join.learn $fresh
python -B -m lcgrt_v3.lean_join.trial $fresh freeze
python -B -m lcgrt_v3.lean_join.trial $fresh retrieve
python -B -m lcgrt_v3.lean_join.trial $fresh direct --server $server --gguf $model
python -B -m lcgrt_v3.lean_join.trial $fresh compile
python -B -m lcgrt_v3.lean_join.audit $fresh
python -B -m lcgrt_v3.lean_join.repair $fresh
python -B -m lcgrt_v3.lean_join.solve $fresh $example "$fresh/join/examples"
python -B -m lcgrt_v3.lean_join.operator_search $fresh $example "$fresh/join/operators"
python -B -m lcgrt_v3.lean_join.dispatch $fresh $example "$fresh/join/dispatch"
python -B -m lcgrt_v3.lean_join.extra $fresh
```

The read-only MCP endpoints can run separately. Start `python -B -m lcgrt_v3.lean_join.service .` for `join_plans` or `python -B -m lcgrt_v3.lean_join.spine .` for `operator_pairs`. Each takes `goals`, an array of two goal snapshots with target text, a shallow term tree and fact trees. Use the corresponding two proposition entries of a recorded case as a schema example. The first goal in the three-element screening trace is the witness type. The service receives only the other two. Neither endpoint accepts Lean commands, network addresses or filesystem paths from the caller.
