# Lean Minimum

This package searches for a lower-bound certificate for the two-closure problem. It also checks saved search records and emits standalone Lean proofs. Read the [results](RESULTS.md) and the [development protocol](PLAN.md).

## Check the theorem

Use a trusted Lake project with Lean 4.33.1 and Mathlib revision 0df444a360eaa60ab8c11dca51a86af692955474. No trained weights or Python runtime are needed to check [LeanMinimum.lean](LeanMinimum.lean).

```sh
lake env lean /path/to/LeanMinimum.lean
```

The last dependency report is for TwoClosures.Minimum.least_size. The proof file includes the earlier two-closure table, the finite example and the minimum argument. The expected axioms are propext, Classical.choice and Quot.sound. A fresh kernel check takes precedence over any stored result.

## Generate a new proof

Run Python 3.12 at the root of the extracted archive. For a repository checkout add the repository root and research/lean_cgrt_hrm400 to PYTHONPATH. The exact mode works with the standard library alone. Pick an unused destination directory.

```sh
python -S -B -m lcgrt_v3.lean_minimal.prove fresh
```

This reuses the checked upper-bound source and searches for the lower certificate. Use --plan AB, BA or BB to try other two-wave schedules. A shortfall triggers the exact AA fallback and is recorded in search.json. Run Lake on the generated LeanMinimum.lean to validate any new certificate.

For neural guidance install the dependencies in lcgrt_v3/lean_hybrid/requirements.txt. The recorded environment used Python 3.12.10, PyTorch 2.15.0+cpu, NumPy 2.5.4, SciPy 1.18.1, MCP 1.30.0 and pytest 9.1.1. The two small models are included in the archive. The large model and its executable are optional local dependencies.

```powershell
python -m pip install -r lcgrt_v3/lean_hybrid/requirements.txt
$env:PYTHONUTF8 = "1"
$env:OMP_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"
python -B -m lcgrt_v3.lean_minimal.prove guided --workers minimal
python -B -m lcgrt_v3.lean_minimal.prove planned --workers minimal --server C:/path/to/llama-server.exe --model C:/path/to/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf
```

Add --context to the last command to include the one-wave summaries. Only the two-letter plan is accepted. A malformed reply triggers exact search. The server is temporary and binds only to loopback. Model-generated text never becomes Lean code. The MCP worker server can also be run directly as `python -B -m lcgrt_v3.lean_minimal.service minimal`. Its tools identities, context and witnesses expose the normal-form proofs, one-wave summaries and bounded two-wave proof candidates.

## Reproduce recorded evidence

```powershell
python -B -m pytest -p no:cacheprovider -q lcgrt_v3/lean_minimal
python -B -m lcgrt_v3.lean_minimal.replay minimal --verify
```

Replay checks the two small workers, training pool, optimal action labels, all sixteen controls, four stored large-model replies, the finite example, short proof and source reproducibility. It does not invoke the 27B model. The archive includes the training input for the first worker under orbit and the second under minimal. The second worker is trained on vertices from Lean-checked nonempty-region arguments. Its labels are computed by the graph solver.

To repeat model fitting and the live planning comparison, copy minimal/workers.pt into a fresh experiment folder called trial and use

```powershell
python -B -m lcgrt_v3.lean_minimal.expert pool trial
lake env lean /absolute/path/to/trial/Pool.lean
python -B -m lcgrt_v3.lean_minimal.expert fit trial
python -B -m lcgrt_v3.lean_minimal.planner trial C:/path/to/llama-server.exe C:/path/to/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf
python -B -m lcgrt_v3.lean_minimal.replay trial
lake env lean /absolute/path/to/trial/LeanMinimum.lean
```

Run Lake commands from the configured project. Check Pool.lean before fitting. The experimental replay reproduces the first recorded controller certificate, including the correspondence with the short argument. It raises an error on incompatible new choices. For arbitrary new planner outcomes use the prove command, which records the actual outcome and any fallback separately.

The review PDF can be regenerated on Windows with ReportLab and the Cambria, Segoe UI, Segoe UI Symbol and Consolas font families. Run `python -B -m lcgrt_v3.lean_minimal.note proof.pdf`. The optional --fonts argument selects the directory of Windows font files.
