"""Matched ~100K / ~1M / ~5M presets for native lcgrt and ppt_gym models.

Registers presets in memory on the canonical `lcgrt.model.PRESETS` and
`lcgrt.tactic_lm.PRESETS` dicts without modifying or forking the canonical
trainer code under `research/lean_cgrt_hrm400/`.
"""
from __future__ import annotations

from dataclasses import dataclass

from lcgrt import model as lcgrt_model
from lcgrt import tactic_lm as lcgrt_tlm
from ppt_gym.core import Config as PPTConfig

# (arch, width, heads, layers, slow, slots, mlp_ratio)
PROOFNET_SPECS = {
    "soak-pn-flat-100k": ("flat", 32, 4, 8, True, 8, 4),
    "soak-pn-loop-100k": ("hrm", 80, 4, 8, False, 8, 4),
    "soak-pn-hrm-100k": ("hrm", 52, 4, 8, True, 8, 4),
    "soak-pn-flat-1m": ("flat", 100, 4, 8, True, 8, 4),
    "soak-pn-loop-1m": ("hrm", 256, 4, 8, False, 8, 4),
    "soak-pn-hrm-1m": ("hrm", 168, 4, 8, True, 8, 4),
    "soak-pn-flat-5m": ("flat", 224, 8, 8, True, 8, 4),
    "soak-pn-loop-5m": ("hrm", 576, 8, 8, False, 8, 4),
    "soak-pn-hrm-5m": ("hrm", 376, 8, 8, True, 8, 4),
}

PPT_SPECS = {
    "soak-ppt-a-100k": PPTConfig(plan="a", width=72, heads=4, mlp_ratio=2, max_bytes=384),
    "soak-ppt-b-100k": PPTConfig(plan="b", width=44, heads=4, mlp_ratio=2, max_bytes=384),
    "soak-ppt-a-1m": PPTConfig(plan="a", width=216, heads=4, mlp_ratio=4, max_bytes=384),
    "soak-ppt-b-1m": PPTConfig(plan="b", width=124, heads=4, mlp_ratio=4, max_bytes=384),
    "soak-ppt-a-5m": PPTConfig(plan="a", width=496, heads=8, mlp_ratio=4, max_bytes=384),
    "soak-ppt-b-5m": PPTConfig(plan="b", width=280, heads=8, mlp_ratio=4, max_bytes=384),
}

TLM_SPECS = {
    "soak-tlm-flat-100k": lcgrt_tlm.TLMConfig(
        arch="flat", width=30, heads=2, layers=4, dec_width=32, dec_heads=2, dec_layers=1, slots=8
    ),
    "soak-tlm-loop-100k": lcgrt_tlm.TLMConfig(
        arch="loop", width=50, heads=2, layers=4, dec_width=32, dec_heads=2, dec_layers=1, slots=8
    ),
    "soak-tlm-hrm-100k": lcgrt_tlm.TLMConfig(
        arch="hrm", width=34, heads=2, layers=4, dec_width=32, dec_heads=2, dec_layers=1, slots=8
    ),
    "soak-tlm-flat-1m": lcgrt_tlm.TLMConfig(
        arch="flat", width=84, heads=4, layers=4, dec_width=128, dec_heads=4, dec_layers=2, slots=16
    ),
    "soak-tlm-loop-1m": lcgrt_tlm.TLMConfig(
        arch="loop", width=152, heads=4, layers=4, dec_width=128, dec_heads=4, dec_layers=2, slots=16
    ),
    "soak-tlm-hrm-1m": lcgrt_tlm.TLMConfig(
        arch="hrm", width=100, heads=4, layers=4, dec_width=128, dec_heads=4, dec_layers=2, slots=16
    ),
    "soak-tlm-flat-5m": lcgrt_tlm.TLMConfig(
        arch="flat", width=228, heads=4, layers=4, dec_width=256, dec_heads=4, dec_layers=2, slots=16
    ),
    "soak-tlm-loop-5m": lcgrt_tlm.TLMConfig(
        arch="loop", width=440, heads=8, layers=4, dec_width=256, dec_heads=4, dec_layers=2, slots=16
    ),
    "soak-tlm-hrm-5m": lcgrt_tlm.TLMConfig(
        arch="hrm", width=280, heads=8, layers=4, dec_width=256, dec_heads=4, dec_layers=2, slots=16
    ),
}

SCALE_PARAMS = {"100k": 100_000, "1m": 1_000_000, "5m": 5_000_000}


def register_all() -> None:
    """Register soak-02 presets in canonical module registries (in-memory only)."""
    for name, (arch, width, heads, layers, slow, _slots, _mlp) in PROOFNET_SPECS.items():
        lcgrt_model.PRESETS[name] = (arch, width, heads, layers if arch == "flat" else None)
    # Patch lcgrt.model.preset once so "-loop" without suffix works for soak-pn-loop-*
    if not getattr(lcgrt_model.preset, "_soak02_wrapped", False):
        _orig = lcgrt_model.preset

        def _wrapped(name: str, **overrides):
            if name in PROOFNET_SPECS:
                arch, width, heads, layers, slow, slots, mlp_ratio = PROOFNET_SPECS[name]
                cfg = lcgrt_model.ModelConfig(
                    arch=arch, width=width, heads=heads, layers=layers,
                    slow=slow, slots=slots, mlp_ratio=mlp_ratio,
                )
                for k, v in overrides.items():
                    setattr(cfg, k, v)
                return cfg
            return _orig(name, **overrides)

        _wrapped._soak02_wrapped = True  # type: ignore[attr-defined]
        lcgrt_model.preset = _wrapped
        from lcgrt import train as lcgrt_train
        lcgrt_train.preset = _wrapped

    for name, cfg in TLM_SPECS.items():
        lcgrt_tlm.PRESETS[name] = cfg


def scale_of(preset_name: str) -> str:
    for s in ("100k", "1m", "5m"):
        if preset_name.endswith(f"-{s}"):
            return s
    raise ValueError(f"unknown scale in preset {preset_name}")
