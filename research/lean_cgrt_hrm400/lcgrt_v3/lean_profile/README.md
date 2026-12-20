# General closure-complement proof and local MCP expert

Read the [results](RESULTS.md) or check [the standalone theorem](LeanProfile.lean). The investigation concerns one subset under n comparable topological closures and complement. The least underlying cardinality attaining a maximum orbit is 3n² + 2n + 2 for every positive n. The proof does not assume a previously computed orbit cardinality.

## Check the mathematics

Use Lean 4.33.1 and Mathlib commit `0df444a360eaa60ab8c11dca51a86af692955474`. From a configured Mathlib project, set ROOT to the absolute path of the extracted archive. No Python dependencies or model are needed for these checks.

```sh
ROOT=/absolute/path/to/extracted/archive
P="$ROOT/lcgrt_v3/lean_profile"
lake env lean -s 65536 -j 3 -R "$P" -o "$P/LeanProfile.olean" "$P/LeanProfile.lean"
LEAN_PATH="$P" lake env lean -s 65536 -j 3 "$ROOT/profile/Requests.lean"
LEAN_PATH="$P" lake env lean -s 65536 -j 3 "$ROOT/profile/Capacity.lean"
```

Expect exit status zero and 9, 12 and 3 axiom reports respectively, each listing only propext, Classical.choice and Quot.sound. The first command checks the general theorem. The others check concrete statements against its compiled module. Checking a standalone download requires just `lake env lean -s 65536 -j 3 /path/to/LeanProfile.lean`.

## Query the expert

Run Python from the archive root. For the repository use research/lean_cgrt_hrm400 as the Python package root and include the repository root on PYTHONPATH. Only standard Python is required for the identity API and enumeration. The archive records versions for optional dependencies in profile/environment.json.

```powershell
$env:PYTHONPATH = (Get-Location).Path
$env:PYTHONUTF8 = "1"
python -B -m lcgrt_v3.lean_profile.api '[27]'
python -B -m lcgrt_v3.lean_profile.api '[8,[8,-5,3,-6],[8,-6]]' --proof Equality.lean
python -B -m lcgrt_v3.lean_profile.api '[6,[5,-2],[-2,5]]' --proof Separation.lean
```

Positive k indicates closure at level k, negative k interior, and zero complement. Level 1 is finest and n is coarsest. Level zero in the Lean chain is reserved for an identity topology. A zero in the Python script represents a separate complement token. Write words from outside to inside. The rightmost operation acts first. A query contains either n alone or n and two lists. An empty word means identity. The optional file is a standalone Lean proof. Check it with the same Lean command as the theorem file.

For a negative result, frame.start and the two outputs are masks with bit 0 representing point 0. Every point sees itself. Each extra edge [source,target,k] becomes active from k through n. A closure checks whether any successor belongs and an interior checks whether every successor belongs. The FastMCP server limits requests to 1 through 999,999 levels and at most 48 operations per word.

## Replay without model inference

```powershell
python -B -m pytest -q -p no:cacheprovider lcgrt_v3/lean_profile
python -B -m lcgrt_v3.lean_profile.enumerate_space
python -B -m lcgrt_v3.lean_profile.service profile
```

The test suite uses pytest. The service replay uses the Python MCP package. It checks the original typed controls, first planner responses and post-trial disagreement checks over local stdio. It compares regenerated data with the archive. It does not execute Lean on demand. Requests.lean contains the unique proof statements to check separately. The raw script, the requested theorem and the actual proof outcome merit separate review.

Run `python -B -m lcgrt_v3.lean_profile.service serve` for a stdio MCP server with minimum_points, identity_test and review_translation. The last tool accepts a source question and a proposed line. Examples of lines are `M 4` and `E 7 0 3 0 | -3`. It withholds the answer on disagreement. Agreement is a consistency check between two readings and cannot prove the intended meaning of unrestricted prose.

To collect a fresh local model transcript with existing llama.cpp and the compatible GGUF file, use a new directory. No model weights or server binary are distributed. The optional launcher imports local_model from the existing lean_mesh package.

```powershell
New-Item -ItemType Directory trial
python -B -m lcgrt_v3.lean_profile.tasks trial C:/path/to/llama-server.exe C:/path/to/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf
python -B -m lcgrt_v3.lean_profile.service trial
```

The review note uses ReportLab and the Windows Cambria, Consolas and Segoe UI fonts. Rebuild it with `python -B -m lcgrt_v3.lean_profile.note Review.pdf` or pass a font directory as the next argument.
