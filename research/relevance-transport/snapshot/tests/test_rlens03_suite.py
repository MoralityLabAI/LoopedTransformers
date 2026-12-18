"""Unit and analytical verification tests for LT-RLENS-03 modules."""
from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from research_gym.scripts.rlens03_math_ltb import run_ltb01, run_ltb02, run_ltb03, run_ltb04
from research_gym.scripts.rlens03_dense_scale import (
    Int8WOLinear,
    build_scale_tasks,
    dense_scoped_rules,
    fit_ridge_probe,
)
from research_gym.scripts.rlens03_basil_scale04 import basil_partial_rules
from research_gym.scripts.rlens3050_basil import _import_basil


def test_ltb01_through_ltb04_exact_constructions():
    r1 = run_ltb01()
    assert r1["exact_J_R_separations"]["R_avoids_cancellation_while_J_cancels"]["norm_gJ_bar"] < 1e-13
    assert abs(r1["exact_J_R_separations"]["R_avoids_cancellation_while_J_cancels"]["norm_gR_bar"] - math.sqrt(2.0)) < 1e-12
    assert r1["exact_J_R_separations"]["J_avoids_cancellation_while_R_cancels"]["norm_gR_bar"] < 1e-13
    assert abs(r1["exact_J_R_separations"]["J_avoids_cancellation_while_R_cancels"]["norm_gJ_bar"] - math.sqrt(2.0) / 3.0) < 1e-12

    r2 = run_ltb02()
    assert all(row["err"] < 1e-12 for row in r2["orthogonal_checks"])
    assert len(r2["isotropic_grid"]) == 49

    r3 = run_ltb03()
    xor_row = [c for c in r3["constructions"] if c["construction"] == "quadratic_xor_bilinear_binding"][0]
    assert abs(xor_row["linear_readout_r2"]) < 1e-12
    assert xor_row["quadratic_readout_acc"] == 1.0
    assert xor_row["full_state_mediation_rate"] == 1.0
    dist_row = [c for c in r3["constructions"] if c["construction"] == "distributed_two_token_secret_sharing"][0]
    assert dist_row["single_token1_mutual_info_bits"] == 0.0
    assert dist_row["single_token2_mutual_info_bits"] == 0.0
    assert dist_row["joint_two_token_patch_changed_flip_rate"] == 1.0

    r4 = run_ltb04()
    assert all(c["bound_holds"] for c in r4["telescoping_deviation_bounds"])
    assert abs(r4["stable_unit_norm_zero_explanatory_power"][-1]["op_norm_M_tilde"] - 1.0) < 1e-12
    assert abs(r4["stable_unit_norm_zero_explanatory_power"][-1]["cosine_vs_true"]) < 1e-12


def test_int8_wo_linear_exact_forward_and_backward():
    torch.manual_seed(7)
    lin = nn.Linear(16, 12, bias=True, dtype=torch.float32)
    q_lin = Int8WOLinear(lin, store_device="cpu", compute_dtype=torch.float32)
    # Reference exact dequantized weight
    w_deq = q_lin.q_w.float() * q_lin.scale.float()
    x1 = torch.randn(3, 16, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    y1 = q_lin(x1)
    y2 = F.linear(x2, w_deq, lin.bias)
    assert torch.allclose(y1, y2, atol=1e-6)
    g1, = torch.autograd.grad(y1.square().sum(), x1)
    g2, = torch.autograd.grad(y2.square().sum(), x2)
    assert torch.allclose(g1, g2, atol=1e-6)


def test_scale_tasks_zero_collisions_and_ridge_probe():
    for task in ("register_overwrite", "boolean_two_write", "multi_slot_binding", "two_hop_factual", "pointer_chase", "context_routing"):
        cands, _, prior, rows = build_scale_tasks(task, 202612300000, 48)
        assert len(rows) == 48
        assert len({r["root_id"] for r in rows}) == 48
        assert all(r["answer_idx"] != r["donor_answer_idx"] for r in rows)
        assert isinstance(prior, str) and len(prior) > 5
    # Verify ridge probe recovers linearly separable synthetic data
    rng = np.random.default_rng(0)
    W_true = rng.normal(size=(4, 16))
    H = rng.normal(size=(64, 16)).astype(np.float32)
    y = (H @ W_true.T).argmax(axis=1)
    Wp, bp = fit_ridge_probe(H, y, 4, lam=1.0)
    acc = ((H @ Wp.T + bp).argmax(axis=1) == y).mean()
    assert acc >= 0.90


def test_basil_partial_rules_parity_and_monotonic_alpha():
    BasilConfig, _, BasilModel, _, _, _, _ = _import_basil()
    cfg = BasilConfig(
        vocab_size=32, dim=32, n_layers=6, n_heads=4, cond_dim=16,
        mlp_ratio=2, dropout=0.0, adaLN=True, max_seq_len=32, block_size=4,
        loop_layers=[1, 2], loop_train_max_loops=2, loop_inference_loops=2,
        loop_input_injection="prelude", loop_state_init="input",
    )
    bb = BasilModel(cfg).backbone.eval().requires_grad_(False)
    # Activate zero-initialized adaLN residual gates so both core and coda blocks contribute
    with torch.no_grad():
        for blk in bb.layers.values():
            blk.adaLN_modulation.bias.fill_(0.5)
    torch.manual_seed(11)
    h0 = torch.randn(1, 4, 32, requires_grad=True)
    pos = torch.arange(4).unsqueeze(0)
    cond = torch.randn(1, 4, 16)
    y_nat = bb(h0, pos, cond, attn_mask=None, n_loops=2)
    g_nat, = torch.autograd.grad(y_nat[0, 0, 0], h0)

    grads = {}
    for nm, rtup in [("R", (0.0, 0.0, 0.0, 0.0)), ("coda_only", (1.0, 1.0, 0.0, 0.0)), ("a50_codaR", (0.5, 0.0, 0.0, 0.0))]:
        hx = h0.detach().clone().requires_grad_(True)
        with basil_partial_rules(bb, *rtup):
            y = bb(hx, pos, cond, attn_mask=None, n_loops=2)
        assert torch.equal(y, y_nat), f"forward parity broke for {nm}"
        g, = torch.autograd.grad(y[0, 0, 0], hx)
        grads[nm] = g
    assert not torch.allclose(grads["R"], g_nat)
    assert not torch.allclose(grads["coda_only"], grads["R"])
    assert not torch.allclose(grads["a50_codaR"], grads["R"])
