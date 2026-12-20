# Reproving Mathlib statements through MCP

[Read the results](RESULTS.md) · [Study plan](PLAN.md) · [Six readable proofs](Highlights.lean) · [Five example inputs](Examples.lean)

The worker ranks imported Lean lemmas for application, simplification or reverse simplification. A separate Lean host tests each candidate, updates the goals and asks again. The NumPy path serves one small worker or the complete ensemble. No language model server or GPU is required.

## Check the standalone files

Use the trusted Lean 4.33.1 Lake project with Mathlib revision `0df444a360eaa60ab8c11dca51a86af692955474`. Set R to the absolute path of the extracted archive. From the Lake project run

```sh
lake env lean "$R/lcgrt_v3/lean_reprove/Highlights.lean"
lake env lean -s 65536 "$R/reprove/IsolatedProofs.lean"
lake env lean -s 65536 "$R/reprove/RetrievedProofs.lean"
```

The first file uses ordinary Lean syntax. The second rebuilds each distinct successful trial derivation at its exported type. It includes more than one derivation for some statements. The third replays the five examples. Each needs only Mathlib and Lean. The JSON literals in the second file are serialized types and action lists.

To check the complete extraction and build the interactive worker, run the following in the same Lake project.

```sh
bash "$R/lcgrt_v3/lean_reprove/check.sh" "$R"
```

Append `--proofs` to skip regeneration of the library index and target statements. The script prints the new module directory B under R. Set B to that absolute path. It contains the compiled files plus Server.lean. It is safe to retain B for later requests. Check the archive's SHA256SUMS before using a copied package. The data and Lean inputs should be trusted. The source loader and Lake build execute code.

## Try the five examples

The deployment path uses Python 3.12, NumPy 2.5.4 and MCP 1.30.0. The PyTorch reference is optional for inference. On Linux run from the Lake project with the package on PYTHONPATH. The archive root is the Python package root. For a repository checkout, put research/lean_cgrt_hrm400 on PYTHONPATH and point the data paths at the extracted data. On Windows use native Python with the archive on C and the tested WSL project at `~/lcgrt-leandojo-gym/Resolution` in Yukon-Ubuntu24. LCGRT_WSL_DISTRO changes the distribution. Pass Windows paths to native Python and Linux paths to Lean.

```sh
export PYTHONPATH="$R${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python -B -m lcgrt_v3.lean_reprove.solve "$R/reprove" "$B" "$B/Examples.txt" "$R/reprove" mesh check
```

For the single-state model alone use a new output directory and `loop` as the final mode. The other modes are shape, linear, dual, router and mesh. The model files are small. The signature index and Lean environment are much larger. To load the read-only stdio tool separately, register `python -B -m lcgrt_v3.lean_reprove.service /path/to/reprove mesh`. For a single-worker server replace mesh with loop and request mode loop. This loads only loop.npz, the metadata, scope lists and signatures. It needs neither raw proof labels nor the test statements.

The tool `premise_actions` takes an origin, a goal, a mode and a list of already attempted action pairs for that state. Use `custom` for unrestricted access to the base signatures. The goal is a pair of a target tree and a list of local proposition trees. View.lean builds the trees from Lean expressions. Each application is an array with the constant head followed by argument trees. A leaf is a string. The response contains at most four method and name pairs. There is no source evaluation on the MCP side. Only a host that checks the resulting proof may report a solution.

## Supply another proposition

Use a fresh module with a simple ASCII name such as MyGoals.lean. Import Tactics and define a proposition, without a proof. Use an unqualified ASCII name beginning with a letter.

```lean
import Tactics
def MyClaim : Prop :=
  ∀ {X Y : Type} (f : X → Y) (s t : Set X),
    f '' (s ∪ t) = (f '' s) ∪ (f '' t)
#capture_goal MyClaim
```

Place the file in B and run

```sh
export LEAN_PATH="$B"
lake env lean -R "$B" -o "$B/MyGoals.olean" "$B/MyGoals.lean" > "$B/MyGoals.txt"
python -B -m lcgrt_v3.lean_reprove.solve "$R/reprove" "$B" "$B/MyGoals.txt" "$B/run" loop
lake env lean "$B/run/Solutions.lean"
```

The CLI prints the path or null for each request. A null is unresolved. Only successful declarations appear in Solutions.lean. The generated script unfolds the original proposition and checks the steps in the original module. The statement must be closed over BaseLibrary and must use constants already present there. Custom definitions outside the base cannot be transported by this type-only interface. Scope checks are stricter in the Mathlib trial.

## Reproduce the readout

For the following commands change to R or keep the absolute paths and PYTHONPATH as above. The first two replays use NumPy only. They check the actions and outcomes against stored Lean responses. The command-line audit additionally reruns the PyTorch selectors from their weights. The run used PyTorch 2.15.0+cpu and pytest 9.1.1.

```sh
python -B -m lcgrt_v3.lean_reprove.parity "$R/reprove" loop
python -B -m lcgrt_v3.lean_reprove.parity "$R/reprove" mesh
python -B -m lcgrt_v3.lean_reprove.audit "$R/reprove"
python -B -m pytest -q -p no:cacheprovider "$R/lcgrt_v3/lean_reprove"
```

To actually rerun all branches through Lean, including failures, invoke the reference trial with `live rerun`. Without rerun, completed case files are reused. Each saved result must match for the command to succeed. If hardware or software changes numerical rankings, use a fresh data directory for a separate trial.

```sh
python -B -m lcgrt_v3.lean_reprove.search "$R/reprove" "$B" live rerun
```

For retraining use an empty directory with library.jsonl, types.jsonl and scopes.jsonl copied from the verified export. Invoke the modules teachers, models and portable in that order with the directory as the only argument, for example `python -B -m lcgrt_v3.lean_reprove.teachers "$B"` after a full build. Existing weights are protected against overwriting. The library table contains proof-dependency names. The service only reads the separate signature table, import scopes, selected weights and metadata. For the paired gate, add the pinned EvalMath src directory to PYTHONPATH and run

```sh
python -B "$R/fsi_gate.py" --cases "$R/reprove/paired.jsonl" --registration "$R/lcgrt_v3/lean_reprove/registration.json" --report "$B/replay-fsi.json"
```
