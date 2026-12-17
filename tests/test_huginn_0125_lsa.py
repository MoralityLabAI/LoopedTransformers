"""Unit tests for the source-verified Huginn-0125 LSA analysis."""

from __future__ import annotations

from scripts.lsa_huginn_0125_analysis import (
    build_huginn_instance,
    compute_analysis_payload,
    huginn_extraction,
    huginn_parameter_breakdown,
)
from lsa import invariants
from lsa.instances import ProvenanceStatus


def test_huginn_extraction_complete_and_verified() -> None:
    ext = huginn_extraction()
    assert ext.complete is True
    assert set(ext.cells) == {"S", "Phi", "w", "input", "g", "sigma", "pi", "rho"}
    assert all(cell.provenance.status is ProvenanceStatus.VERIFIED for cell in ext.cells.values())


def test_huginn_safetensors_exact_element_identity() -> None:
    params = huginn_parameter_breakdown()
    assert params["unique_parameters_tied"] == 3_564_976_800
    assert params["freqs_cis_persistent_buffer"] == 393_216
    assert params["reconstructed_safetensors_elements"] == 3_911_400_096
    assert params["safetensors_exact_residual"] == 0


def test_huginn_noncontiguous_gradient_mask_and_b_cap() -> None:
    inst8 = build_huginn_instance(r=8, backprop_depth=8)
    inst32 = build_huginn_instance(r=32, backprop_depth=8)
    inst64 = build_huginn_instance(r=64, backprop_depth=8)

    # Prelude stays gradient-visible even when warmup cycles are inside torch.no_grad().
    grad_rounds_32 = invariants.gradient_rounds(inst32)
    assert grad_rounds_32["P0"] == 1
    assert grad_rounds_32["P1"] == 1
    assert grad_rounds_32["A"] == 8
    assert all(grad_rounds_32[f"R{i}"] == 8 for i in range(4))
    assert grad_rounds_32["C0"] == 1 and grad_rounds_32["C1"] == 1

    # Forward depth grows linearly with r, but M_g and B_decor are capped for all r >= 8.
    assert invariants.residual_visit_count(inst32) == 264
    assert invariants.residual_visit_count(inst64) == 520
    for inst in (inst8, inst32, inst64):
        assert invariants.gradient_residual_visit_count(inst) == 72
        assert invariants.stability_functional(inst, {m: 1.0 for m in inst.modules}) == 72.0


def test_huginn_ln_f_cross_boundary_partition_tie() -> None:
    payload = compute_analysis_payload()
    part = payload["partition_lattice_r32"]
    assert part["unique_modules_tied_ln_f"] == 10
    assert part["unique_modules_decoupled_ln_f"] == 11
    assert part["decoupled_ln_f_refines_huginn"] is True
    assert part["tied_pair_distance_ln_f_tie"] == 1


def test_huginn_npu_mechinterp_receipt_integrity() -> None:
    import hashlib
    import json
    from pathlib import Path

    receipt_path = Path("data/benchmarks/huginn_0125_npu_mechinterp_20261217.json")
    data = json.loads(receipt_path.read_text(encoding="utf-8"))
    recorded_sha = data.pop("payload_sha256")
    computed_sha = hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert computed_sha == recorded_sha
    assert data["gpu_vram_used_mib"] == 0
    # Strict linear Banach contraction in adapter W_s
    assert data["probe1_static_spectral"]["W_s"]["gt_1_count"] == 0
    assert data["probe1_static_spectral"]["W_s"]["sv_1"] < 1.0
    assert data["probe1_static_spectral"]["W_e"]["sv_1"] > 2.0
    # Empirical verification of last_loop_buggy vs fixed read & compress_anchor_4
    for entry in data["probe5_kv_and_carry"].values():
        assert entry["last_loop_buggy"]["exact_seq_match"] is False
        assert entry["last_loop_buggy"]["decode_step1_kl_vs_per_loop"] > 2.0
        assert entry["last_loop_fixed_read"]["decode_step1_kl_vs_per_loop"] < 0.1
        assert entry["compress_anchor_4"]["exact_seq_match"] is True

