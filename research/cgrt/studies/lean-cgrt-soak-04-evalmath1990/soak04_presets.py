"""LEAN-CGRT-SOAK-04 preset registry (in-memory extension over canonical lcgrt.tactic_lm).

Provides exact parameter-matched and forward-FLOP-matched tied-loop (RLT) configs
alongside soak-02/03 flat baselines without modifying or forking `research/lean_cgrt_hrm400/`.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict

STUDY_DIR = Path(__file__).resolve().parent
CANON_DIR = STUDY_DIR.parents[2] / "lean_cgrt_hrm400"
SOAK02_DIR = STUDY_DIR.parent / "lean-cgrt-soak-02"
for _p in (CANON_DIR, SOAK02_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import presets as soak02_presets  # noqa: E402
from lcgrt import tactic_lm as lcgrt_tlm  # noqa: E402

SOAK04_TLM_SPECS: Dict[str, lcgrt_tlm.TLMConfig] = {
    # Flat baselines (identical to PR #515 / #516)
    "soak04-tlm-flat-100k": lcgrt_tlm.TLMConfig(
        arch="flat", width=30, heads=2, layers=4, dec_width=32, dec_heads=2, dec_layers=1, slots=8
    ),  # 102,065 params | 57.06 MFLOPs/ex (1.000x)
    "soak04-tlm-flat-1m": lcgrt_tlm.TLMConfig(
        arch="flat", width=84, heads=4, layers=4, dec_width=128, dec_heads=4, dec_layers=2, slots=16
    ),  # 1,016,375 params | 331.04 MFLOPs/ex (1.000x)
    # Tied recurrent (RLT) arms: param-matched AND exact FLOP-matched
    "soak04-tlm-loop-100k-flop": lcgrt_tlm.TLMConfig(
        arch="loop", width=50, heads=2, fast_steps=2, dec_width=32, dec_heads=2, dec_layers=1, slots=8
    ),  # 101,495 params (0.994x) | 60.75 MFLOPs/ex (1.065x)
    "soak04-tlm-loop-1m-param": lcgrt_tlm.TLMConfig(
        arch="loop", width=152, heads=4, fast_steps=8, dec_width=128, dec_heads=4, dec_layers=2, slots=16
    ),  # 1,005,107 params (0.989x) | 1,528.38 MFLOPs/ex (4.617x)
    "soak04-tlm-loop-1m-flop": lcgrt_tlm.TLMConfig(
        arch="loop", width=84, heads=4, fast_steps=4, dec_width=128, dec_heads=4, dec_layers=2, slots=16
    ),  # 759,083 params (0.747x) | 331.04 MFLOPs/ex (1.000x EXACT!)
}


def register_soak04() -> None:
    soak02_presets.register_all()
    for name, cfg in SOAK04_TLM_SPECS.items():
        lcgrt_tlm.PRESETS[name] = cfg
        soak02_presets.TLM_SPECS[name] = cfg


def approx_fwd_flops_per_ex(cfg: lcgrt_tlm.TLMConfig, L_enc: int = 256, L_dec: int = 24) -> float:
    """Analytic forward FLOPs/example (2*M*N Linear + 4*L^2*d attention)."""
    d, r = cfg.width, cfg.mlp_ratio
    D, DL = cfg.dec_width, cfg.dec_layers
    enc_blk = 2 * L_enc * (4 * d * d + 2 * r * d * d) + 4 * L_enc * L_enc * d
    enc = (cfg.layers if cfg.arch == "flat" else cfg.fast_steps) * enc_blk
    mp = 2 * L_enc * d * D if d != D else 0
    dec_blk = (
        2 * L_dec * (4 * D * D + 2 * r * D * D)
        + 2 * (L_dec * D * D + 2 * L_enc * D * D + L_dec * D * D)
        + 4 * L_dec * L_dec * D
        + 4 * L_dec * L_enc * D
    )
    dec = DL * dec_blk + 2 * L_dec * D * lcgrt_tlm.VOCAB
    return float(enc + mp + dec)
