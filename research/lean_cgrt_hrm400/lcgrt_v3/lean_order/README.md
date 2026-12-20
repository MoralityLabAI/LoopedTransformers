# Ordered proof workers

[Results and proof ideas](RESULTS.md) · [Trial plan](PLAN.md) · [Order and interpolation](LeanOrder.lean) · [Finite models and refutations](LeanExhaust.lean)

## Check the theorem file

Use Lean 4.33.1 and Mathlib revision `0df444a360eaa60ab8c11dca51a86af692955474`. In a Mathlib project run `lake env lean -s 65536 -j 3 /absolute/path/to/OrderProofs.lean`. The standalone file is in the replay archive and includes the earlier LeanProfile results. No models or Python are needed. Expect 44 axiom reports.

Key names are Race.System.le_of_below, Race.Tiny.universal, Race.Tiny.sharp, Race.Cut.interpolate, Race.Free.iff_route, Race.Free.countermodel and Race.Block.reject. Theorems about abstract systems assume two chains of monotone idempotents starting at the identity. They do not require a topology.

## Send a request

Run from the archive root. In the repository put both the checkout root and research/lean_cgrt_hrm400 on PYTHONPATH. The following two commands need only Python. Output proof paths must be new.

```powershell
python -B -m lcgrt_v3.lean_order.decide '[1,[1,-1],[-1,1,-1]]' --proof Counterexample.lean
python -B -m lcgrt_v3.lean_order.decide '[2,0,[1],2,[1],[[0,[],1,[]],[1,[],2,[]]]]' --proof Chain.lean
```

The first query uses `[n,left,right]`. Positive k is closure, negative k is interior and zero is complement. Read operations from right to left. Level 1 is finest. The result concerns unconditional inclusion on a single subset. A negative answer reports a fork flag, two edge thresholds a and b, the distinguished point and two three-bit membership masks. Bit 0 denotes none, bit 1 denotes some false and bit 2 denotes some true. The initial mask is 4. In a fork, point 0 sees point 1 at levels above a and point 2 above b. In the other shape, point 2 sees point 1 above a and point 1 sees point 2 above b. All points see themselves.

The second query uses `[n,x,p,y,q,facts]`. Prove p(x) ≤ q(y) assuming each fact `[i,u,j,v]` means u(i) ≤ v(j). Numbers x,y,i,j identify variables from 0 to 63. The empty word means identity. Zero is forbidden inside these operator lists. At most 96 hypotheses and 24 operators per input word are supported. The example proves that a two-link chain of inequalities remains valid after applying closure at level 1.

A positive result contains a premise index and a context for every link. A negative result contains a finite invariant and a Lean refutation of validity in the abstract model class. A negative conditional result need not be a refutation over topological spaces. A search that exhausts its budget or encounters a residual longer than 128 operations returns unknown. Pass `--limit` to set the maximum number of expanded states. The default is 256 and the maximum is 4096.

## Local MCP service

Install CPU PyTorch and the Python MCP SDK. The archive's order/environment.json records versions. Use `python -B -m lcgrt_v3.lean_order.service order` as a local stdio command from the archive root. No GGUF is needed for these tools.

| Tool | Inputs and behavior |
|---|---|
| inclusion | n, left, right for signed inclusion |
| resolve | task, limit. Try alternating single-state workers at the shortest variable-path length plus two, then spend remaining credits on saturation |
| saturate | task, limit. Skip learning and try to prove or refute with exact rules |
| fronts | task. Return a bounded summary for a scheduler |
| prove | task, budget, mode, kind. Choose alternate, forward, backward or narrow with first, weak, linear, single or double ranking |

All returned scripts are source for checking, including the scripts labeled proved or refuted. Compile new files against LeanOrder and LeanExhaust as below. Scripts produced by saturate use LeanExhaust. Scripts produced by the fast route use LeanOrder. The MCP service never evaluates arbitrary tactics.

## Recheck all archived Lean files

Run from the Mathlib project in Bash with ROOT set to the archive's absolute path. The training and evaluation batches can take several minutes.

```bash
set -e
P="$ROOT/lcgrt_v3/lean_profile"
R="$ROOT/lcgrt_v3/lean_order"
lake env lean -s 65536 -j 3 -R "$P" -o "$P/LeanProfile.olean" "$P/LeanProfile.lean"
for name in LeanOrder LeanExhaust
do
  LEAN_PATH="$P:$R" lake env lean -s 65536 -j 3 -R "$R" -o "$R/$name.olean" "$R/$name.lean"
done
for name in Teachers Found Examples
do
  LEAN_PATH="$P:$R" lake env lean -s 65536 -j 3 "$ROOT/order/$name.lean" > "$ROOT/$name.log"
  diff --strip-trailing-cr "$ROOT/order/$name.txt" "$ROOT/$name.log"
done
```

For a new certificate, use `LEAN_PATH="$P:$R" lake env lean -s 65536 -j 3 "$ROOT/Chain.lean"` after building the modules. Large generated certificates may require more heartbeats or stack space.

## Reproduce the Python and MCP results

From the extracted archive root, include this directory on PYTHONPATH for the stdio child process. Replay reads existing traces and fails on changed decisions. The code uses pytest, CPU PyTorch and MCP. FSI-01 additionally requires EvalMath and the original repository bridge. The package contains its inputs and report.

```powershell
$env:PYTHONPATH = (Get-Location).Path
$env:OMP_NUM_THREADS = "2"
python -B -m pytest -q lcgrt_v3/lean_order
python -B -m lcgrt_v3.lean_order.emit order
python -B -m lcgrt_v3.lean_order.trial order
python -B -m lcgrt_v3.lean_order.audit order
python -B -m lcgrt_v3.lean_order.examples order
python -B -m lcgrt_v3.lean_order.verify order
```

To repeat training, run emit with an empty data folder. Compile Teachers.lean and save its stdout as Teachers.txt in the same folder. Run `python -B -m lcgrt_v3.lean_order.fit fresh` for a folder named fresh, then run trial on fresh. The teacher file is regenerated from the training records before fitting. Logs are a consistency check. Recompile Lean to verify the certificates independently.

To repeat optional planner inference, use `python -B -m lcgrt_v3.lean_order.trial fresh $server $model` with a compatible local llama-server executable and Ternary Bonsai 2.5 27B GGUF. The launcher uses loopback and closes the server after the run. Model weights for the 27B planner are excluded. Run audit once to generate Found.lean. Compile it and save the output as Found.txt. Run audit again for the scored results. The original run used seed 17 and temperature zero. Hardware or inference versions can change the outputs.
