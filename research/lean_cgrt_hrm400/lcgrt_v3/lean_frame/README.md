# Ordered topology workers

[Proof and results](RESULTS.md) · [Protocol](PLAN.md) · [Exact count](CountFrame.lean) · [Invariant checker](Reply.lean) · [Explicit model checker](SmallTable.lean)

## Verify the mathematics

The archive uses Lean 4.33.1 with Mathlib at revision `0df444a360eaa60ab8c11dca51a86af692955474`. Inside that Mathlib project set ROOT to the absolute path of the extracted archive. The first command checks the standalone file, including the sharp theorem and seven-point example. Python and model weights are unnecessary for Lean verification.

```sh
lake env lean -j 3 -s 65536 "$ROOT/FrameProofs.lean"
bash "$ROOT/lcgrt_v3/lean_frame/check.sh" "$ROOT"
```

The Bash script builds modules in a new temporary directory and compares the output of each with the recorded axiom log. It also prints the LEAN_PATH to use for new queries. Append --core to skip the three large batches. The standalone file is self-contained apart from Mathlib. Its source is the concatenation of LeanProfile, LeanOrder, LeanExhaust, the ten theory modules here and Seven, with imports consolidated.

## Ask a question through MCP

From the extracted archive root use Python with CPU PyTorch and the MCP SDK. See order/environment.json for versions. In the repository include both the root and research/lean_cgrt_hrm400 on PYTHONPATH. Use the two weights directories from the archive. A command without a query starts the stdio server.

```sh
python -B -m lcgrt_v3.lean_frame.service frame order
```

The MCP tool is decide_inclusion. Its arguments are task, budget and mode. The defaults are 32 expansions and the linear controller. Other modes are single, double, alternate, narrow, area, forward and backward. The single and double switches affect the controller. The two premise rankers stay fixed. No LLM server is required.

Task format is [n, x, u, y, v, facts]. The question is whether u(x) is included in v(y). Each fact [a, p, b, q] requires p(a) to be included in q(b). Operator k is closure at level k and −k is interior. Words act from right to left. An empty list is the identity. Use positive n up to 999999, variables 0 through 63, up to 24 operations per input word and up to 96 facts. Budget is between 0 and 256. A long intermediate word can also trigger a cutoff.

Run these two commands independently for a positive and negative case with the same premise.

```sh
python -B -m lcgrt_v3.lean_frame.service frame order '[1,0,[1],1,[1],[[0,[],1,[]]]]'
python -B -m lcgrt_v3.lean_frame.service frame order '[1,0,[1],1,[-1],[[0,[],1,[]]]]'
```

A proof returns a path of fact indices and lifting words. A refutation returns an invariant on the forward or dual side. The lean field is a proposed Lean file. Save its decoded text and compile it using the module build directory on LEAN_PATH. Unknown has no proof. A new response is certified only after compilation succeeds and dependencies are checked.

When available, matrix_lean is a second independent check of the explicit matrix. The matrix field gives a small countermodel, with bit j denoting point j. Each entry of sets corresponds to one variable in variables. Each row of neighbors corresponds to one level in levels and gives the smallest open neighborhoods in point order. Point zero is the failing point. For omitted positive levels reuse the nearest smaller listed level, starting from the discrete relation. The checker uses the first level of adjacency and makes all points adjacent above n. Explicit extraction stops at 32 points. Failure to extract a small table leaves the symbolic proof intact.

## Replay the run

The extracted root contains the original proof workers in order and controllers, cases, logs and proof batches in frame. Use OMP_NUM_THREADS=2 and MKL_NUM_THREADS=2 for the tested configuration. The following commands verify the saved files in place. The live trial checks the two-state controller over MCP on every evaluation task and compares the responses with direct execution.

```sh
python -B -m pytest -q -p no:cacheprovider lcgrt_v3/lean_frame
python -B -m lcgrt_v3.lean_frame.trial frame order live
python -B -m lcgrt_v3.lean_frame.seven frame order
python -B -m lcgrt_v3.lean_frame.score frame order
```

The score command regenerates the trial and checks recorded Lean receipts. Running check.sh independently regenerates the receipts. To regenerate training data and controller weights in a fresh directory after checking the training batch, run the following from the archive root.

```sh
fresh=$(mktemp -d)
python -B -m lcgrt_v3.lean_frame.traces "$fresh" order
cmp "$fresh/Practice.lean" frame/Practice.lean
cp frame/Practice.txt "$fresh/"
python -B -m lcgrt_v3.lean_frame.control "$fresh" order
cmp "$fresh/controllers.json" frame/controllers.json
```

For the FSI-01 assessment, use the research checkout and the pinned EvalMath src directory on PYTHONPATH. Run research_gym.scripts.evalmath_fsi_gate with --cases pointing to frame/paired.jsonl, --registration pointing to registration.json here and --report pointing to a new file. The recorded result is frame/fsi.json.
