# A local relation worker for Lean

The worker assembles proof terms from facts and Horn clauses in a trusted Lean declaration. It can ask a tiny learned ranker to choose the next fact or compute a complete additive-cost plan on the finite graph. It sends rule numbers through MCP. The host rebuilds the graph, replays the rule applications and compiles the resulting Lean program. See [measurements and limits](RESULTS.md).

## Run a statement

In the extracted bundle use Python 3.12 with `python -m pip install -r lcgrt_v3/lean_hybrid/requirements.txt`. In a checkout include the repository root and `research/lean_cgrt_hrm400` on `PYTHONPATH`. Run the commands below from the extracted directory. For a live proof you also need the [Lean gym](../leandojo_gym/README.md) and a Lake project with Mathlib. The measured host uses the WSL project `~/lcgrt-leandojo-gym/Resolution`, Lean 4.33.1 and Mathlib revision `0df444a360eaa60ab8c11dca51a86af692955474`.

```powershell
$env:OMP_NUM_THREADS="2"
$env:MKL_NUM_THREADS="2"
python -m lcgrt_v3.lean_chain.solve chains examples/SameBall.lean.in my-plan
python -m lcgrt_v3.lean_chain.solve chains examples/SameBall.lean.in my-loop --mode loop --budget 12
python -m lcgrt_v3.lean_chain.solve chains examples/Hausdorff.lean.in my-fallback --fallback .
```

Each command uses a new output directory. Inspect `chain.json` for the packet, replayed proof and compiler response. The solver writes `proof.lean` only after the Lean gym accepts that exact file. The third command enables the [typed retrieval mesh](../lean_hybrid/README.md) on abstention or failure to certify. Inspect `fallback/result.json` and `fallback/proof.lean` for that branch. To also allow a local language model on the fallback branch, supply both `--server` and `--gguf` with paths to a compatible llama.cpp server and model. Controller weights are separate.

Use a trusted UTF-8 file with one `import Mathlib` and a final top-level `theorem` or `lemma` with a simple name. End the input at its `:= by`. Lean source and Lake projects can execute code. The lexical checks only catch common mistakes. Keep all inputs and checkpoints local and trusted.

## MCP and the checker

Launch `python -m lcgrt_v3.lean_chain.service chains examples/SameBall.lean.in` as a stdio server. The only tool is `lean_derivation`. It accepts e.g. `{"mode":"plan","budget":8}`. The caller cannot supply a filesystem path or arbitrary proof text. The server never runs Lean. A reply contains the normalized prefix SHA-256, mode, budget, status and a list of indices into the ordered ground rules. For the returned indices to be meaningful use the same source and compiler version at both ends.

The host checks each index, each premise, the proposed single change to the powerset lattice and the step count. The verifier treats a fact as established only in the extracted graph. Unsupported grammar or exhausted search means abstention. Only Lean certifies the theorem. A candidate from MCP alone is insufficient. The prefix parser approximates scope and type resolution. It skips unsupported fields, can miss facts, and can suggest terms that fail elaboration.

Supported cases include local unary or binary predicates with one point sort, explicit universally quantified implications and one-line structure fields including `Equivalence`. The compiler allows up to 12 named points, three quantified variables per clause, three premises per rule and 8,192 grounded rules. Rule application budgets range from zero to 128. No model can bypass these limits or permanently drop a candidate.

## Reproduce the procedural comparison

Use a fresh folder. Compilation requires a Lean installation and an active Lake project. In this example start in a Lake project with `PYTHONPATH` pointing to the extracted package and provide an absolute data directory. The two `corpus` checks can also run in WSL with Linux paths to the same files and the package. Use `--lake` to override the default elan executable.

```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python -m lcgrt_v3.lean_chain.corpus "$DATA" prepare
python -m lcgrt_v3.lean_chain.corpus "$DATA" train
python -m lcgrt_v3.lean_chain.rank "$DATA"
python -m lcgrt_v3.lean_chain.trial "$DATA"
python -m lcgrt_v3.lean_chain.corpus "$DATA" eval
python -m lcgrt_v3.lean_chain.trial "$DATA" --verify
```

For offline replay on a working copy of the bundle, the following commands regenerate decisions from the weights and compare sources and saved receipts. The summaries are rewritten. The compiler commands above provide independent checks.

```powershell
python -m pytest -q lcgrt_v3/lean_chain/test_chain.py
python -m lcgrt_v3.lean_chain.trial chains --verify
python -m lcgrt_v3.lean_chain.panel . chains examples/SameBall.lean.in
```

The FSI-01 gate in the research checkout at `research_gym/scripts/evalmath_fsi_gate.py` uses the pinned EvalMath package on `PYTHONPATH`. Run it with `--cases chains/paired.jsonl --registration chains/scope.json --report chains/fsi.json`. Grouping is by generator family. Treat results as development evidence. The standalone archive contains the saved gate output.
