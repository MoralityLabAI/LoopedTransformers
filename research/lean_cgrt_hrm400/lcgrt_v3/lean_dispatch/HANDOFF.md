# Lean dispatch handoff

Start from the extracted gym directory. The offline exercise needs only Python 3.11 or newer.

```sh
python gym.py
```

Expect 37 of 192 and 1,063,706,386 raw heartbeats. Import Gym and run from gym.py to try a policy. A policy receives a dictionary containing the original goal trees, the history of earlier attempts, cumulative beats and completion flags. Return an unused name from LANES. Each history item gives the route, open branches, checks and raw work. An episode stops on success or after three choices. The logs are development data and are visible to the user. The exercise replays outcomes and cannot evaluate new tactic programs.

## Resume only when desired

The research branch is research/lean-cgrt-v3-20261217 in LoopedTransformers-lcgrt-v3. See lcgrt_v3/lean_dispatch/PLAN.md for the frozen design and amendment. The ten program logs and portable premise rankers are under programs. Discard the interrupted prototype in the original scratch directory work/dispatch. Do not mix its controller or partial evaluation with this corrected run.

Use a trusted Lean 4.33.1 Lake project with Mathlib 0df444a360eaa60ab8c11dca51a86af692955474. Set R to the absolute extracted directory. From the Lake project run the following, setting B to the module directory printed by the build. Use Linux paths in Linux. The original Windows setup used Python 3.12, NumPy 2.5.4, CPU PyTorch 2.15.0, MCP 1.30.0 and Yukon-Ubuntu24 WSL. Native Windows Python takes C drive paths. Replay can vary with the platform.

```sh
export PYTHONPATH="$R" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
P="$R/programs"
bash "$R/lcgrt_v3/lean_dispatch/check.sh" "$R" --build
lake env lean -s 65536 "$P/TrainProofs.lean" > "$P/TrainProofs.txt"
python -B -m lcgrt_v3.lean_dispatch.proofs "$P" train check
python -B -m lcgrt_v3.lean_dispatch.learn "$P"
python -B -m lcgrt_v3.lean_dispatch.programs "$P" "$B" eval
python -B -m lcgrt_v3.lean_dispatch.audit "$P" live
python -B -m lcgrt_v3.lean_dispatch.proofs "$P" eval
lake env lean -s 65536 "$P/EvalProofs.lean" > "$P/EvalProofs.txt"
python -B -m lcgrt_v3.lean_dispatch.proofs "$P" eval check
python -B -m lcgrt_v3.lean_dispatch.solve "$P" "$B" "$P/Examples.txt" "$P" dual
LEAN_PATH="$B" lake env lean "$P/Solutions.lean" > "$P/Solutions.txt"
python -B -m lcgrt_v3.lean_dispatch.solve check "$P"
```

Stop on any error. Verify the hashes before modifying the extracted files. The first outstanding check is independent Lean replay. The scheduler training writes a fresh freeze.json. The evaluator can resume completed files in the same run. Retain the three generated name collisions as misses. Report the 205 eligible cases separately. For FSI-01 add EvalMath revision 814bc8f4bdac895f13c2811a204ba711503b8516 src to PYTHONPATH and run the bundled fsi_gate.py with --cases programs/paired.jsonl --registration lcgrt_v3/lean_dispatch/registration.json --report programs/fsi.json from R. Treat the comparison as exploratory. Do not use the interrupted run for scoring.
