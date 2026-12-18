"""Unified LeanDojo-v2 + PyPantograph multi-step Lean 4 gym bridge for Lean-CGRT v3/v4.

Provides:
  - `LeanDojoPantographGym`: stateful multi-step Lean 4 proof-state gym runnable
    from Windows (via persistent WSL2 JSON-lines worker) or natively on Linux/WSL2.
    Implements `lcgrt_v3.gleaned_kit.KernelClient` (`apply_tactic -> KernelStepOutcome`)
    so `SafeKernelNegativeMiner`, `SoftQuarantineFrontier`, and `PerNodeOrthogonalCarry`
    plug directly into live multi-step Lean / Mathlib search.
  - `AntiCheatFilter`: token-level filter rejecting `sorry`, `admit`, `axiom`,
    `native_decide`, `set_option`, `#eval`, `unsafe`, `implemented_by`, and `extern`.
  - `SealGuard`: blocks all sealed evaluation splits (`test_file`, `test_long`,
    `test_family`, `ordinary_test`, `ood_family`, `SUITE_SEED=20261204`, or explicit
    sealed theorem manifests) when importing LeanDojo-v2 / Mathlib theorem sets.
  - Mandatory standalone `lean` kernel certification (`#print axioms`) verifying that
    every accepted proof compiles cleanly and uses only whitelisted axioms.
"""
from .bridge import (
    DEFAULT_ALLOWED_AXIOMS,
    AntiCheatFilter,
    CertResult,
    GymTask,
    LeanDojoPantographGym,
    PantographConfig,
    ProofGoal,
    ProofState,
    SealGuard,
    SearchOutcome,
    load_leandojo_v2_tasks,
)
from .resolutions_slice import (
    LeafModuleInfo,
    ResolutionTheoremTask,
    build_resolutions_leaf_slice,
    extract_tactic_theorems_from_source,
    load_resolutions_leaf_slice,
    replay_and_certify_task,
    scan_pure_mathlib_leaf_modules,
)
from .twingold_slice import (
    TwinGoldModuleInfo,
    TwinGoldTheoremTask,
    build_twingold_dag_slice,
    extract_twingold_module_tasks,
    load_twingold_dag_slice,
    replay_and_certify_twingold_task,
    verify_twingold_live,
)

__all__ = [
    "DEFAULT_ALLOWED_AXIOMS",
    "AntiCheatFilter",
    "CertResult",
    "GymTask",
    "LeafModuleInfo",
    "LeanDojoPantographGym",
    "PantographConfig",
    "ProofGoal",
    "ProofState",
    "ResolutionTheoremTask",
    "SealGuard",
    "SearchOutcome",
    "TwinGoldModuleInfo",
    "TwinGoldTheoremTask",
    "build_resolutions_leaf_slice",
    "build_twingold_dag_slice",
    "extract_tactic_theorems_from_source",
    "extract_twingold_module_tasks",
    "load_leandojo_v2_tasks",
    "load_resolutions_leaf_slice",
    "load_twingold_dag_slice",
    "replay_and_certify_task",
    "replay_and_certify_twingold_task",
    "scan_pure_mathlib_leaf_modules",
    "verify_twingold_live",
]
