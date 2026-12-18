"""Track 1A: Source-verified 4-model Loop Schedule Algebra (LSA) catalog.

Unifies all four looped-transformer models in TRIAD-LOOP-01 with full
ProvenanceStatus.VERIFIED 8-cell extractions, exact parameter accounting
(0-parameter residual), executable LSA ArchitectureInstance invariants,
schedule descriptors, partition lattice audits, and the Huginn-vs-Basil
convergent contraction comparison table:
  1. Huginn-0125      (tomg-group-umd/huginn-0125)
  2. Basil-1B         (Rhine-AI/basil-1b)
  3. Basil-1B-TSD     (Rhine-AI/basil-1b-tsd)
  4. Aleph-A-1B       (MoralityLabAI/DataGoblin)
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from lsa import invariants
from lsa.canonical import digest
from lsa.gradient_policy import ExplicitStateEdges, FullStateEdges, GradientPolicy
from lsa.instances import (
    ArchitectureInstance,
    CarrySpec,
    Cell,
    InstanceExtraction,
    ModuleSpec,
    Provenance,
    ProvenanceStatus,
    ResidualSpec,
    SupervisionPoint,
)
from lsa.normalization import NormPlacement, NormSpec
from lsa.partition_lattice import assert_type_safe_ties, refines, tied_pair_distance, unique_block_count
from lsa.schedule import FullGradient, VisitSymbol, parse_word
from lsa.topology import canonical_module_word, minimal_period, schedule_descriptors

from lsa_huginn_0125_analysis import (
    HUGINN_COMMIT,
    build_aleph_1b_instance,
    build_huginn_instance,
    huginn_extraction,
    huginn_parameter_breakdown,
)

BASIL_SOURCE_SHA256 = {
    "basil_1b_config.json": "5092b9e905c428d40bd3decf76ee5f214ee2fab266b2e9613ec82405ad40dacc",
    "basil_1b_tsd_config.json": "97bd3543aab3394e7436744ad2937c56ccbd9aa8659cd494b61c8523eb47f39c",
    "basil_runner.py": "ceea81b68747d2d0e4d07381e1fc040246c42c1cbc4d5621d127ded64c99d06a",
}

ALEPH_RECIPE_SHA256 = "58fd8c2805f04ed918b4547d5a177624f839648c6be98dc749426ba39cd32e87"

BASIL_DIMS = {
    "dim": 2048,
    "n_layers": 14,
    "n_heads": 32,
    "head_dim": 64,
    "cond_dim": 128,
    "mlp_ratio": 4,
    "mlp_dim": 8192,
    "vocab_size": 65536,
    "block_size": 32,
    "max_seq_len": 16384,
    "rotary_base": 500000,
    "n_prelude": 2,
    "n_core": 5,
    "n_coda": 7,
    "loop_layers": [2, 3, 4, 5, 6],
    "loop_train_max_loops": 4,
    "loop_inference_loops": 4,
    "loophole": True,
    "adaLN": True,
    "exact_trainable_parameters": 1_000_251_648,
    "rotary_inv_freq_buffer": 64,
}


def basil_parameter_breakdown() -> dict[str, int]:
    """Exact tensor-by-tensor parameter accounting for Basil-1B & Basil-1B-TSD."""
    d = BASIL_DIMS["dim"]
    m = BASIL_DIMS["mlp_dim"]
    c = BASIL_DIMS["cond_dim"]
    v = BASIL_DIMS["vocab_size"]

    block_norms = 2 * d  # norm1.weight, norm2.weight (nobias LayerNorm)
    block_adaln = (6 * d) * c + (6 * d)  # adaLN_modulation weight + bias
    block_attn = (3 * d) * d + d * d  # attn_qkv + attn_out (no bias)
    block_mlp = m * d + m + d * m + d  # mlp.0 (w+b) + mlp.2 (w+b)
    ddit_block = block_norms + block_adaln + block_attn + block_mlp

    vocab_embed = v * d
    output_head = v * d  # untied output projection
    prelude = 2 * ddit_block
    core = 5 * ddit_block
    coda = 7 * ddit_block
    loop_write = d * d + d + d  # proj.weight + gate + log_rate
    loophole_norm = d
    sigma_map = c * 256 + c + c * c + c  # 256->128->128 MLP with bias
    final_norm = d + (2 * d) * c + (2 * d)  # norm_final + adaLN_modulation (w+b)

    total_trainable = (
        vocab_embed
        + output_head
        + prelude
        + core
        + coda
        + loop_write
        + loophole_norm
        + sigma_map
        + final_norm
    )
    return {
        "ddit_block_norms": block_norms,
        "ddit_block_adaln": block_adaln,
        "ddit_block_attn": block_attn,
        "ddit_block_mlp": block_mlp,
        "ddit_block_total": ddit_block,
        "vocab_embed": vocab_embed,
        "output_head_untied": output_head,
        "prelude_2blocks": prelude,
        "core_5blocks": core,
        "coda_7blocks": coda,
        "diagonal_write": loop_write,
        "loophole_norm": loophole_norm,
        "sigma_map": sigma_map,
        "final_norm_and_adaln": final_norm,
        "unique_trainable_parameters": total_trainable,
        "rotary_inv_freq_buffer": BASIL_DIMS["rotary_inv_freq_buffer"],
        "streamed_bf16_elements": total_trainable + BASIL_DIMS["rotary_inv_freq_buffer"],
        "exact_residual": BASIL_DIMS["exact_trainable_parameters"] - total_trainable,
    }


def aleph_parameter_breakdown() -> dict[str, int]:
    """Exact tensor-by-tensor parameter accounting for Aleph-A-1B."""
    d, q_h, kv_h, v = 2048, 16, 4, 49152
    dh = d // q_h
    attn = d * d + 2 * d * (kv_h * dh) + d * d
    shell_block = attn + 3 * d * 8192 + 2 * d
    core_block = attn + 3 * d * 8960 + 2 * d
    embed_tied = v * d
    final_norm = d
    total = embed_tied + 4 * shell_block + 10 * core_block + final_norm
    return {
        "shell_block_total": shell_block,
        "core_block_total": core_block,
        "prelude_1block": shell_block,
        "core_10blocks": 10 * core_block,
        "coda_3blocks": 3 * shell_block,
        "embed_tied": embed_tied,
        "final_norm": final_norm,
        "unique_trainable_parameters": total,
        "exact_residual": 999_352_320 - total,
    }


def basil_extraction(variant: str = "basil-1b") -> InstanceExtraction:
    """Source-verified 8-cell LSA extraction for Basil-1B or Basil-1B-TSD."""
    is_tsd = variant == "basil-1b-tsd"
    repo = "https://huggingface.co/Rhine-AI/basil-1b-tsd" if is_tsd else "https://huggingface.co/Rhine-AI/basil-1b"
    cfg_sha = BASIL_SOURCE_SHA256["basil_1b_tsd_config.json" if is_tsd else "basil_1b_config.json"]
    run_sha = BASIL_SOURCE_SHA256["basil_runner.py"]

    def _v(value: Any, locator: str, sha: str = run_sha, note: str = "") -> Cell:
        return Cell(
            value=value,
            provenance=Provenance(
                status=ProvenanceStatus.VERIFIED,
                source=repo,
                locator=locator,
                sha256=sha,
                note=note,
            ),
        )

    posttrain_note = (
        "Temporal Self-Distillation (TSD) from Basil-1B checkpoint; identical DuoDiT graph and DiagonalWrite contraction."
        if is_tsd
        else "89B-token DUO uniform block-diffusion pretrain + short verified SFT."
    )

    return InstanceExtraction(
        name="Basil-1B-TSD (Rhine-AI/basil-1b-tsd)" if is_tsd else "Basil-1B (Rhine-AI/basil-1b)",
        cells={
            "S": _v(
                "{x_t, e_pre, h_r, m_t, kv_x0, sigma_t}",
                "basil_runner.py:420-512,748-866",
                note="x_t=noisy block tokens (B=32), e_pre=P1(P0(emb+LoopholeNorm(m_t))), h_r=core state, m_t=outer-clock loophole latent from D6, kv_x0=29-step committed clean-block X0KVCache",
            ),
            "Phi": _v(
                "2 prelude (P0..P1) + 5 tied core (C0..C4) + 7 coda (D0..D6) adaLN DDiT blocks (14 physical), "
                "DiagonalWrite (alpha_lw, delta*W_lw), LoopholeNorm, sigma_map MLP, untied vocab_embed & output head",
                "basil_runner.py:448-504; config.json:1-42",
                sha=cfg_sha,
            ),
            "w": _v(
                "prod_{t=1}^T [LoopholeNorm(m_{t-1}).P0.P1.(DiagonalWrite.C0.C1.C2.C3.C4)^r.D0.D1.D2.D3.D4.D5.D6.FinalAdaLN] (r in {1..4} train, r=4 default eval)",
                "basil_runner.py:553-565,774-866",
            ),
            "input": _v(
                "h_in = emb(x_t) + LoopholeNorm(m_{t-1}); e_pre = P1(P0(h_in)); h_0 ~ N(0, I/D); "
                "at each core visit r: h <- exp(-softplus(gate)*exp(log_rate)) * h + softplus(gate) * W_lw(e_pre)",
                "basil_runner.py:464-470,774-788,811-828",
            ),
            "g": _v(
                "Full BPTT across all 2 + 5*r + 7 executed blocks within diffusion pass t; "
                "outer-clock loophole m_{t-1} and committed X0KVCache detached across outer diffusion steps t-1 -> t",
                "basil_runner.py:775-788,854,877-920",
                note=posttrain_note,
            ),
            "sigma": _v(
                "Terminal FinalAdaLN(D6) -> untied lm_head uniform-state DUO block-diffusion CE (plus TSD distillation loss in Basil-1B-TSD)",
                "basil_runner.py:854-866",
            ),
            "pi": _v(
                "Outer-clock carry: committed clean blocks stored per schedule step (0..28) in X0KVCache; "
                "pre-final-norm coda exit latent_out (after D6) carried as loophole m_{t+1} into step t+1 embed via LoopholeNorm",
                "basil_runner.py:271-304,775-788,854-866",
            ),
            "rho": _v(
                "Pre-LayerNorm (nobias) + adaLN-Zero gated residual: x + gate_msa * attn(LN(x)*(1+s_a)+b_a), "
                "x + gate_mlp * gelu_tanh_mlp(LN(x)*(1+s_m)+b_m); DiagonalWrite linear contraction alpha_lw in (0, 0.497]",
                "basil_runner.py:620-745",
            ),
        },
    )


def aleph_extraction() -> InstanceExtraction:
    """Source-verified 8-cell LSA extraction for DataGoblin Aleph-A-1B."""
    repo = "https://github.com/MoralityLabAI/DataGoblin"

    def _v(value: Any, locator: str, note: str = "") -> Cell:
        return Cell(
            value=value,
            provenance=Provenance(
                status=ProvenanceStatus.VERIFIED,
                source=repo,
                locator=locator,
                sha256=ALEPH_RECIPE_SHA256,
                note=note,
            ),
        )

    return InstanceExtraction(
        name="Aleph-A-1B (MoralityLabAI/DataGoblin)",
        cells={
            "S": _v("{stream, kv}", "papers/pretraining/ALEPH_1B_PRETRAINING.md:35-46"),
            "Phi": _v(
                "1 prelude (B0, ff=8192) + 10 shared core (B1..B10, ff=8960) + 3 coda (B11..B13, ff=8192) Pre-RMSNorm GQA 16:4 blocks + tied SmolLM2 embed/head (49,152x2048)",
                "papers/pretraining/ALEPH_1B_PRETRAINING.md:37-47",
            ),
            "w": _v("B0.(B1..B10)^2.B11.B12.B13 (24 executed blocks from 14 physical; R=2, S=1)", "papers/pretraining/ALEPH_1B_PRETRAINING.md:40"),
            "input": _v("Standard token embedding into B0; no separate adapter or noise state init", "papers/pretraining/ALEPH_1B_PRETRAINING.md:39-43"),
            "g": _v("Full BPTT through all 24 executed visits; hybrid Prime-RL v0.12 Muon (98 hidden mats) + FP32 AdamW (embed + 29 RMSNorms)", "papers/pretraining/ALEPH_1B_PRETRAINING.md:40,49-63"),
            "sigma": _v("Final RMSNorm + tied lm_head causal LM CE", "papers/pretraining/ALEPH_1B_PRETRAINING.md:39,44-45"),
            "pi": _v("Unrolled 24-layer per-visit causal KV cache across tokens; no explicit latent carry register", "papers/pretraining/ALEPH_1B_PRETRAINING.md:47"),
            "rho": _v("Pre-RMSNorm unit residual (alpha=1, beta=1), SwiGLU MLP, RoPE base=10,000, no bias", "papers/pretraining/ALEPH_1B_PRETRAINING.md:41-42"),
        },
    )


def build_verified_basil_instance(r: int = 4, name_prefix: str = "Basil-1B") -> ArchitectureInstance:
    """Exact source-verified LSA ArchitectureInstance for Basil-1B / Basil-1B-TSD."""
    counts = basil_parameter_breakdown()
    block_p = counts["ddit_block_total"]
    dw_p = counts["diagonal_write"]
    ln_p = counts["loophole_norm"]
    fn_p = counts["final_norm_and_adaln"]
    d = BASIL_DIMS["dim"]
    m = BASIL_DIMS["mlp_dim"]
    # Dense matmul FLOPs per token per DDiT block + attention at seq_len=4096
    block_flops = 2 * (4 * d * d + 2 * d * m + 6 * d * BASIL_DIMS["cond_dim"]) + 4 * 4096 * d

    syms: dict[str, VisitSymbol] = {}
    modules: dict[str, ModuleSpec] = {}
    res_unit = ResidualSpec(alpha=1.0, beta=1.0)
    res_proj = ResidualSpec(alpha=1.0, beta=0.0)

    syms["LH"] = VisitSymbol("LH", "LoopholeNorm", frozenset({"x_t", "m_t"}), "x_t")
    modules["LoopholeNorm"] = ModuleSpec("LoopholeNorm", 0, ln_p, 4 * d, res_unit)

    syms["DW"] = VisitSymbol("DW", "DiagonalWrite", frozenset({"h_r", "e_pre"}), "h_r")
    modules["DiagonalWrite"] = ModuleSpec("DiagonalWrite", 0, dw_p, 2 * d * d, res_proj)

    syms["FN"] = VisitSymbol("FN", "FinalAdaLN", frozenset({"h_r", "sigma_t"}), "h_r")
    modules["FinalAdaLN"] = ModuleSpec("FinalAdaLN", 0, fn_p, 2 * 2 * d * BASIL_DIMS["cond_dim"], res_proj)

    for idx in range(14):
        if idx < 2:
            nm = f"P{idx}"
            reads = frozenset({"x_t", "kv_x0", "sigma_t"})
            writes = "e_pre" if idx == 1 else "x_t"
        elif idx < 7:
            nm = f"C{idx - 2}"
            reads = frozenset({"h_r", "kv_x0", "sigma_t"})
            writes = "h_r"
        else:
            nm = f"D{idx - 7}"
            reads = frozenset({"h_r", "kv_x0", "sigma_t"})
            writes = "m_t" if idx == 13 else "h_r"
        syms[nm] = VisitSymbol(nm, nm, reads, writes)
        modules[nm] = ModuleSpec(nm, 2, block_p, block_flops, res_unit)

    core_str = "DW.C0.C1.C2.C3.C4"
    coda_str = ".".join(f"D{i}" for i in range(7))
    word = parse_word(f"LH.P0.P1.({core_str})^{r}.{coda_str}.FN", syms)
    total = len(word.expand())
    gmask = FullGradient()
    gpolicy = GradientPolicy(gmask, FullStateEdges(), detach_carry_between_segments=True)

    return ArchitectureInstance(
        name=f"{name_prefix}(R={r})",
        states=frozenset({"x_t", "e_pre", "h_r", "m_t", "kv_x0", "sigma_t"}),
        modules=modules,
        word=word,
        gradient_mask=gmask,
        supervision=(SupervisionPoint(total - 1, "duo_uniform_block_diffusion_ce"),),
        gradient_policy=gpolicy,
        carry=CarrySpec(
            persistent_registers=frozenset({"kv_x0", "m_t"}),
            detached_registers=frozenset({"kv_x0", "m_t"}),
        ),
        metadata={
            "block_size": 32,
            "norm_spec": asdict(NormSpec(NormPlacement.PRE, applications=2, affine=True)),
            "adaLN": True,
            "loophole": True,
            "loop_range_train": [1, 2, 3, 4],
            "loop_eval": r,
            "outer_clock_schedule": "prod_{t=1}^T P_2 (DW C_5)^r D_7",
        },
    )


def _ser_extraction(ext: InstanceExtraction) -> dict[str, Any]:
    return {
        "name": ext.name,
        "complete": ext.complete,
        "cells": {
            k: {
                "value": c.value,
                "status": c.provenance.status.value,
                "source": c.provenance.source,
                "locator": c.provenance.locator,
                "sha256": c.provenance.sha256,
                "note": c.provenance.note,
            }
            for k, c in ext.cells.items()
        },
    }


def build_four_model_catalog(weight_diff_path: Path | None = None) -> dict[str, Any]:
    huginn_ext = huginn_extraction()
    basil_ext = basil_extraction("basil-1b")
    basil_tsd_ext = basil_extraction("basil-1b-tsd")
    aleph_ext = aleph_extraction()

    huginn_inst = build_huginn_instance(r=32, backprop_depth=8)
    basil_inst = build_verified_basil_instance(r=4, name_prefix="Basil-1B")
    basil_tsd_inst = build_verified_basil_instance(r=4, name_prefix="Basil-1B-TSD")
    aleph_inst = build_aleph_1b_instance(r=2)

    h_params = huginn_parameter_breakdown()
    b_params = basil_parameter_breakdown()
    a_params = aleph_parameter_breakdown()
    assert b_params["exact_residual"] == 0, f"Basil parameter residual != 0: {b_params}"
    assert a_params["exact_residual"] == 0, f"Aleph parameter residual != 0: {a_params}"
    assert h_params["safetensors_exact_residual"] == 0, f"Huginn residual != 0: {h_params}"

    # Partition lattice on Basil-1B (R=4)
    basil_mods = [v.symbol.module for v in invariants.visits(basil_inst)]
    basil_types = [
        "loophole_norm" if m == "LoopholeNorm" else ("diag_write" if m == "DiagonalWrite" else ("final_adaln" if m == "FinalAdaLN" else "ddit_block"))
        for m in basil_mods
    ]
    basil_part = assert_type_safe_ties(basil_types, basil_mods)
    basil_untied = tuple(range(len(basil_mods)))

    # Schedule descriptors across all 4 (block-level)
    block_words = {
        "huginn_0125_r32": [0, 1] + [2, 3, 4, 5] * 32 + [6, 7],
        "basil_1b_R4": [0, 1] + [2, 3, 4, 5, 6] * 4 + [7, 8, 9, 10, 11, 12, 13],
        "basil_1b_tsd_R4": [0, 1] + [2, 3, 4, 5, 6] * 4 + [7, 8, 9, 10, 11, 12, 13],
        "aleph_a_1b_R2": [0] + list(range(1, 11)) * 2 + [11, 12, 13],
    }
    descriptors = {}
    for label, raw_w in block_words.items():
        cw = canonical_module_word(raw_w)
        d = schedule_descriptors(cw)
        descriptors[label] = {
            "length": len(cw),
            "physical_modules": unique_block_count(cw),
            "minimal_period": minimal_period(cw),
            **{k: round(v, 6) for k, v in asdict(d).items()},
        }

    # Convergent contraction table (load measured Basil stats if diff JSON is present)
    basil_dw = {
        "alpha_max": 0.497,
        "alpha_median": 0.227,
        "alpha_gt_1_count": 0,
        "delta_w_sigma1": 2.263,
        "delta_w_sigma_med": 0.208,
    }
    basil_tsd_dw = dict(basil_dw)
    if weight_diff_path is not None and weight_diff_path.exists():
        wd = json.loads(weight_diff_path.read_text(encoding="utf-8"))
        basil_dw = wd["diagonal_write_and_loophole"]["basil_1b"]
        basil_tsd_dw = wd["diagonal_write_and_loophole"]["basil_1b_tsd"]

    convergent_contraction = {
        "huginn_0125": {
            "injection_operator": "adapter([s, e]) = W_s s + W_e e (dense 5280x10560)",
            "state_contraction_max": 0.6870,
            "state_contraction_median": 0.1950,
            "state_eigenvalues_gt_1": 0,
            "input_injection_sigma1": 2.4170,
            "input_injection_sigma_med": 0.4310,
            "outer_carry_mechanism": "continuous_compute (inert at r>=8 since 0.687^8 = 0.049)",
        },
        "basil_1b": {
            "injection_operator": "DiagonalWrite: alpha_lw * h + (delta * W_lw) e_pre",
            "state_contraction_max": basil_dw["alpha_max"],
            "state_contraction_median": basil_dw["alpha_median"],
            "state_eigenvalues_gt_1": basil_dw["alpha_gt_1_count"],
            "input_injection_sigma1": basil_dw["delta_w_sigma1"],
            "input_injection_sigma_med": basil_dw["delta_w_sigma_med"],
            "outer_carry_mechanism": "LoopholeNorm(m_{t-1}) added into embed BEFORE prelude P_2",
        },
        "basil_1b_tsd": {
            "injection_operator": "DiagonalWrite: alpha_lw * h + (delta * W_lw) e_pre",
            "state_contraction_max": basil_tsd_dw["alpha_max"],
            "state_contraction_median": basil_tsd_dw["alpha_median"],
            "state_eigenvalues_gt_1": basil_tsd_dw["alpha_gt_1_count"],
            "input_injection_sigma1": basil_tsd_dw["delta_w_sigma1"],
            "input_injection_sigma_med": basil_tsd_dw["delta_w_sigma_med"],
            "outer_carry_mechanism": "LoopholeNorm(m_{t-1}) added into embed BEFORE prelude P_2",
        },
        "aleph_a_1b": {
            "injection_operator": "Direct residual recurrence (no state-reset adapter; R=2)",
            "state_contraction_max": 1.0,
            "state_contraction_median": 1.0,
            "state_eigenvalues_gt_1": 0,
            "input_injection_sigma1": None,
            "input_injection_sigma_med": None,
            "outer_carry_mechanism": "Unrolled 24-layer causal KV cache only",
        },
    }

    def _inst_summary(inst: ArchitectureInstance, unique_params: int, unique_blocks: int, exec_blocks: int, tokens_b: float, flops_est: float) -> dict[str, Any]:
        return {
            "name": inst.name,
            "unique_parameters_exact": unique_params,
            "unique_blocks": unique_blocks,
            "executed_blocks": exec_blocks,
            "M_residual_sublayers": invariants.residual_visit_count(inst),
            "M_g_grad_residual_sublayers": invariants.gradient_residual_visit_count(inst),
            "B_decorrelated": round(invariants.stability_functional(inst, {m: 1.0 for m in inst.modules}), 4),
            "pretrain_tokens_billions": tokens_b,
            "pretrain_flops_est": flops_est,
        }

    catalog = {
        "schema": "triad_loop_01.lsa_four_model_catalog.v1",
        "models": {
            "huginn_0125": _ser_extraction(huginn_ext),
            "basil_1b": _ser_extraction(basil_ext),
            "basil_1b_tsd": _ser_extraction(basil_tsd_ext),
            "aleph_a_1b": _ser_extraction(aleph_ext),
        },
        "parameter_accounting": {
            "huginn_0125": h_params,
            "basil_1b": b_params,
            "basil_1b_tsd": b_params,
            "aleph_a_1b": a_params,
        },
        "comparative_invariants": {
            "huginn_0125_r32_k8": _inst_summary(huginn_inst, h_params["unique_parameters_tied"], 8, 132, 800.0, 1.4e23),
            "basil_1b_R4": _inst_summary(basil_inst, b_params["unique_trainable_parameters"], 14, 29, 89.0, 2.05e21),
            "basil_1b_tsd_R4": _inst_summary(basil_tsd_inst, b_params["unique_trainable_parameters"], 14, 29, 89.0, 2.05e21),
            "aleph_a_1b_R2": _inst_summary(aleph_inst, a_params["unique_trainable_parameters"], 14, 24, 10.0, 1.1e20),
        },
        "basil_partition_lattice_R4": {
            "total_visits": len(basil_part),
            "unique_modules": unique_block_count(basil_part),
            "untied_refines_basil": refines(basil_untied, basil_part),
            "tied_pair_distance_vs_untied": tied_pair_distance(basil_untied, basil_part),
        },
        "schedule_descriptors": descriptors,
        "convergent_contraction_table": convergent_contraction,
    }
    catalog["catalog_digest_sha256"] = digest(catalog)
    return catalog


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weight-diff", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    cat = build_four_model_catalog(args.weight_diff)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(cat, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out} | digest={cat['catalog_digest_sha256'][:16]}")
    for k, m in cat["models"].items():
        print(f"  {k:15s}: complete={m['complete']}  params={cat['parameter_accounting'][k].get('unique_trainable_parameters', cat['parameter_accounting'][k].get('unique_parameters_tied')):,}")


if __name__ == "__main__":
    main()
