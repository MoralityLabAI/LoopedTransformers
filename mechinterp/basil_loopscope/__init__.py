"""Native Ampere-safe Basil-1B runtime adapter and LoopScope instrumentation."""

from .runtime import (
    BasilRuntimeConfig,
    DenoiseStepBudgetResult,
    MemoryProfile,
    PyTorchBlockEngine,
    RunProfile,
    load_basil_native,
    quantize_weight_only_int8,
    run_budgeted_generation,
    run_mode_generation,
)
from .loopscope import (
    ActivationAddress,
    InterventionHook,
    LoopScopeCapture,
    LoopScopeConfig,
    LoopScopeEngine,
    LoopScopeMetrics,
    verify_parameter_sharing,
)

__all__ = [
    "ActivationAddress",
    "BasilRuntimeConfig",
    "DenoiseStepBudgetResult",
    "InterventionHook",
    "LoopScopeCapture",
    "LoopScopeConfig",
    "LoopScopeEngine",
    "LoopScopeMetrics",
    "MemoryProfile",
    "PyTorchBlockEngine",
    "RunProfile",
    "load_basil_native",
    "quantize_weight_only_int8",
    "run_budgeted_generation",
    "run_mode_generation",
    "verify_parameter_sharing",
]
