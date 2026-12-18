# LeanDojo-v2 + PyPantograph Multi-Step Lean 4 Gym (`lcgrt_v3.leandojo_gym`)

A unified, stateful multi-step Lean 4 proof-state gym bridging **Windows host Python** (or native Linux/WSL2) to **PyPantograph (`pantograph==0.3.19`)** and **LeanDojo-v2 (`lean-dojo-v2==1.0.10`)** inside WSL2.

## Architecture

```text
Windows / Linux Caller (LCGRT-v3B / v4 / gleaned_kit)
  │
  ├─ LeanDojoPantographGym  (implements gleaned_kit.KernelClient)
  │    ├─ AntiCheatFilter   (rejects sorry/admit/axiom/native_decide/set_option/#eval/tabs)
  │    ├─ SealGuard         (blocks test_file/test_long/test_family/Mathlib/Algebra/20261204)
  │    ├─ SafeKernelNegativeMiner   (live err / cycle / 1-ply child dead-end / surprise-solve)
  │    └─ SoftQuarantineFrontier    (best-first search + false-positive dead-end rescue)
  │
  ▼ JSON-lines over persistent WSL2 stdio pipe (`wsl.exe -d <distro>`)
wsl_worker.py (WSL2 venv: pantograph 0.3.19 + lean-dojo-v2 1.0.10 + elan Lean 4)
  ├─ pantograph.Server      (stateful GoalState table: start_goal, step, load_sorry, goal_root, env_inspect)
  └─ Standalone `lean`      (mandatory `#print axioms` kernel certification gate)
```

## Key Features

1. **Direct `gleaned_kit.py` Compatibility:** `LeanDojoPantographGym` implements `KernelClient.apply_tactic(state_id, action) -> KernelStepOutcome`, so `SafeKernelNegativeMiner`, `SoftQuarantineFrontier`, and `PerNodeOrthogonalCarry` plug directly into live multi-step Lean 4 / Mathlib search.
2. **Stateful Multi-Step Branching & Backtracking:** Maintains an explicit `state_id -> GoalState` table inside the Pantograph server (`constructor` goal splits, multi-subgoal stepping via `goal_id`, clean rollback to earlier `state_id`s on failed branches, `TacticHave`/`TacticLet` support, and `drop_states()` GC).
3. **Mandatory Standalone Kernel Certification (`certify_proof`):** Every accepted proof is compiled as a standalone `.lean` file with `#print axioms <thm>` and rejected unless exit code is `0` and all axioms lie strictly within `{"propext", "Classical.choice", "Quot.sound"}` (`sorryAx` and custom axioms rejected).
4. **LeanDojo-v2 `DynamicDatabase` Loader (`load_leandojo_v2_tasks`):** Ingests LeanDojo-v2 repository exports (`proven_theorems` / `sorry_theorems`) with automatic deduplication and `SealGuard` enforcement.

## Quick Usage (from Windows or Linux/WSL2)

```python
from lcgrt_v3.leandojo_gym import LeanDojoPantographGym, PantographConfig

# Optional env overrides: LCGRT_WSL_DISTRO, LCGRT_LEANDOJO_PY
cfg = PantographConfig(imports=("Init",), timeout_s=45)
# For a Lake/Mathlib project inside WSL2:
# cfg = PantographConfig(imports=("Mathlib",), project_path="/path/to/mathlib4_project", timeout_s=120)

with LeanDojoPantographGym(cfg) as gym:
    print(gym.ping())
    st0 = gym.reset("forall (a b : Nat), a + b = b + a")
    o1 = gym.step(st0.state_id, "intro a b")
    o2 = gym.step(o1.next_state_id, "rw [Nat.add_comm]")
    assert o2.status == "solved"
    cert = gym.certify_proof("forall (a b : Nat), a + b = b + a", o2.next_raw_state.proof_trace)
    assert cert.passed and cert.axioms == ()
```

## Verification

```powershell
$env:CUDA_VISIBLE_DEVICES = ""
python -m unittest lcgrt_v3.leandojo_gym.test_leandojo_gym -v
```
