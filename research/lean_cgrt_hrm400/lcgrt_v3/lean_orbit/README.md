# Lean Orbit

Decide whether two finite compositions of closures and complementation agree for every pair of comparable topologies. A disagreement comes with a specific pair of topologies, starting set and points in the symmetric difference. See the [results](RESULTS.md), [Lean proof](LeanOrbit.lean) and [development protocol](PLAN.md).

## Check an identity

Use Python 3.12 from the extracted bundle. In the repository, add the repository root and research/lean_cgrt_hrm400 to PYTHONPATH. The query command uses only the Python standard library.

- A applies closure in the coarser topology.
- B applies closure in the finer topology.
- c takes the complement.
- The empty string represents the identity. The rightmost operator acts first.

```powershell
python -B -m lcgrt_v3.lean_orbit.query AcAcAcA AcA --proof Equal.lean
python -B -m lcgrt_v3.lean_orbit.query AcB BcA --proof Different.lean
```

Each command prints a JSON result. The first pair agrees and has code 74. The second differs at points 0, 2, 11, 12, 13, 14, 16 and 17 in the 18-point example. Points are numbered from zero. Pass a fresh filename to write a standalone Lean theorem. For a negative answer the theorem proves that the two images differ on this explicit example. The listed point numbers come from a separate Python evaluation. Very large query terms may require increasing Lean's recursion and heartbeat limits.

The checker works in a Lake project with Lean 4.33.1 and Mathlib at revision 0df444a360eaa60ab8c11dca51a86af692955474. Supply absolute paths from that project.

```sh
lake env lean /path/to/LeanOrbit.lean
lake env lean /path/to/Different.lean
```

## Reproduce the experiment

Only the experiment requires the machine-learning dependencies. For the recorded run Python 3.12.10 used PyTorch 2.15.0+cpu, NumPy 2.5.4, SciPy 1.18.1, MCP 1.30.0 and pytest 9.1.1. From the extracted archive run

```powershell
python -m pip install -r lcgrt_v3/lean_hybrid/requirements.txt
$env:PYTHONUTF8 = "1"
$env:OMP_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"
python -B -m pytest -p no:cacheprovider -q lcgrt_v3/lean_orbit
python -B -m lcgrt_v3.lean_orbit.audit orbit --rerank
```

The audit regenerates training examples and compiler inputs, replays directed paths, checks the recorded planner outputs against the move rules, reranks with the saved weights and compares the generated theorem file byte for byte. Run Lean separately on LeanOrbit.lean, orbit/Teacher.lean and orbit/Direct.lean for fresh kernel checks. Model scores may vary on other builds.

To repeat from scratch, use a fresh directory. Stop if the teacher fails to compile. Run the Lake commands from the configured Mathlib project, substituting actual file paths.

```powershell
New-Item -ItemType Directory trial
python -B -m lcgrt_v3.lean_orbit.emit trial
lake env lean /absolute/path/to/trial/Teacher.lean
python -B -m lcgrt_v3.lean_orbit.rank trial
python -B -m lcgrt_v3.lean_orbit.collect trial
python -B -m lcgrt_v3.lean_orbit.solve trial
python -B -m lcgrt_v3.lean_orbit.batch trial
lake env lean /absolute/path/to/trial/LeanOrbit.lean
lake env lean /absolute/path/to/trial/Direct.lean
```

The optional local 27B experiment runs between collect and solve. It uses a private loopback llama-server process and stores the prompts, responses, usage and elapsed times. The executable and GGUF are external.

```powershell
python -B -m lcgrt_v3.lean_orbit.director trial C:/path/to/llama-server.exe C:/path/to/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf
```

The separate finite-space search can be repeated with `python -B -m lcgrt_v3.lean_orbit.witness`. It samples pairs of preorders, combines examples, drops points and tries mergers. The exact example used by Lean is recorded in sharp.py. Its correctness is independent of the search.

## Use the local MCP service

Run `python -B -m lcgrt_v3.lean_orbit.service orbit` with the saved weights to expose two stdio tools. The order_routes tool returns ranked paths for directed order goals using the internal four-letter alphabet a, b, B, A. Here a and b are the interiors dual to A and B. Input words have one to eight letters. The reusable_routes tool accepts a mode of bfs, loop or dual and returns successful paths for the 52 fixed directions. The host validates all proposed edges before constructing Lean terms. No model text is executed. The query command uses the compiled table directly and needs no running server.
