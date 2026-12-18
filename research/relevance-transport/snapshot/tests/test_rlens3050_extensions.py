"""Unit tests for LT-RLENS-01 matched controls, depth/coda/dense/BPD extensions."""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F

from research_gym.scripts.loopscope_toy import LoopedChase, make_batch
from research_gym.scripts.rlens3050 import ForwardAs, relevance_rules, trace
from research_gym.scripts.rlens3050_models import (
    CodaChase,
    UntiedChase,
    scoped_relevance_rules,
    trace_any,
)


def test_untied_chase_parity_and_hooks():
    torch.manual_seed(11)
    m = UntiedChase(n_nodes=8, d=32, layers=2, heads=4, max_loops=4).eval().requires_grad_(False)
    x, _ = make_batch(8, 2, 12345, 4)
    with torch.no_grad():
        native = m.readout(m(x, 4)[-1])
        yj, sj, _ = trace_any(m, x, 4, relp_scope="none")
        yr, sr, _ = trace_any(m, x, 4, relp_scope="all")
    assert torch.equal(native, yj)
    assert torch.equal(yj, yr)
    assert len(sj) == 4 and all(torch.equal(a, b) for a, b in zip(sj, sr))

    # Gradients differ between J (none) and R (all)
    yj, sj, _ = trace_any(m, x, 4, relp_scope="none", grad=True)
    gj = torch.autograd.grad(yj[:, 0].sum(), sj[0])[0]
    yr, sr, _ = trace_any(m, x, 4, relp_scope="all", grad=True)
    gr = torch.autograd.grad(yr[:, 0].sum(), sr[0])[0]
    assert not torch.allclose(gj, gr)


def test_coda_chase_scoped_relevance_rules_parity_and_separation():
    torch.manual_seed(19)
    m = CodaChase(n_nodes=8, d=32, prelude_layers=1, core_layers=2, coda_layers=2, heads=4).eval().requires_grad_(False)
    x, _ = make_batch(8, 2, 54321, 3)
    with torch.no_grad():
        native = m.readout(m(x, 3)[-1])
        outs = {}
        for scope in ("none", "all", "core_only", "coda_only"):
            y, s, _ = trace_any(m, x, 3, relp_scope=scope)
            assert torch.equal(native, y)
            assert len(s) == 3
            outs[scope] = s

    grads = {}
    for scope in ("none", "all", "core_only", "coda_only"):
        y, s, _ = trace_any(m, x, 3, relp_scope=scope, grad=True)
        g = torch.autograd.grad(y[:, 0].sum(), s[0])[0]
        assert torch.isfinite(g).all()
        grads[scope] = g

    # At loop 1 (before 2 remaining core loops + 2 coda blocks), all 4 scopes produce distinct VJPs
    for a, b in (("none", "all"), ("none", "core_only"), ("none", "coda_only"), ("core_only", "coda_only"), ("core_only", "all"), ("coda_only", "all")):
        assert not torch.allclose(grads[a], grads[b]), f"scopes {a} and {b} unexpectedly identical"

    # At the final core boundary (loop 3 -> only coda + ln_f remain), core_only == none and coda_only == all!
    grads_last = {}
    for scope in ("none", "all", "core_only", "coda_only"):
        y, s, _ = trace_any(m, x, 3, relp_scope=scope, grad=True)
        grads_last[scope] = torch.autograd.grad(y[:, 0].sum(), s[-1])[0]
    assert torch.allclose(grads_last["core_only"], grads_last["none"], atol=1e-6)
    assert torch.allclose(grads_last["coda_only"], grads_last["all"], atol=1e-6)
    assert not torch.allclose(grads_last["none"], grads_last["all"])


def test_trace_any_matches_native_trace_on_looped_chase():
    torch.manual_seed(5)
    m = LoopedChase(8, 32, 2, 4).eval().requires_grad_(False)
    x, _ = make_batch(8, 2, 999, 4)
    y1, s1, _ = trace(m, x, 4, relp=True, grad=True)
    y2, s2, _ = trace_any(m, x, 4, relp_scope="all", grad=True)
    assert torch.equal(y1, y2)
    g1 = torch.autograd.grad(y1[:, 0].sum(), s1[0])[0]
    g2 = torch.autograd.grad(y2[:, 0].sum(), s2[0])[0]
    assert torch.allclose(g1, g2, atol=1e-6)


def test_dense_rmsnorm_and_swiglu_analytical_rules():
    from research_gym.scripts.rlens3050_dense import _relp_rmsnorm, _relp_swiglu_mlp

    class DummyRMSNorm(nn.Module):
        def __init__(self, d, eps=1e-6):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor([1.5, -0.5, 2.0, 0.8]))
            self.variance_epsilon = eps

        def forward(self, x):
            xf = x.float()
            v = xf.pow(2).mean(-1, keepdim=True)
            return (xf * torch.rsqrt(v + self.variance_epsilon)).to(x.dtype) * self.weight

    class DummySwiGLU(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = nn.Linear(4, 3, bias=False)
            self.up_proj = nn.Linear(4, 3, bias=False)
            self.down_proj = nn.Linear(3, 4, bias=False)
            self.act_fn = nn.SiLU()

        def forward(self, x):
            return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

    torch.manual_seed(42)
    rn = DummyRMSNorm(4)
    x = torch.tensor([[1.2, -0.7, 0.4, 2.1]], requires_grad=True)
    v = torch.tensor([[0.5, -1.0, 2.0, 0.3]])
    y_nat = rn(x)
    relp_rn = _relp_rmsnorm(rn, rn.forward)
    y_relp = relp_rn(x)
    assert torch.equal(y_nat, y_relp)
    g_relp = torch.autograd.grad((y_relp * v).sum(), x)[0]
    inv_rms = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + rn.variance_epsilon)
    g_exp = v * rn.weight * inv_rms
    assert torch.allclose(g_relp, g_exp, atol=1e-6)

    # SwiGLU exact half-product + SiLU rule
    mlp = DummySwiGLU()
    y_m_nat = mlp(x)
    relp_mlp = _relp_swiglu_mlp(mlp)
    y_m_relp = relp_mlp(x)
    assert torch.equal(y_m_nat, y_m_relp)
    # Verify exact analytical gradient wrt x:
    # d(v^T W_down (g * u))_RelP / dx = 0.5 * ((W_down^T v) * u * sigmoid(W_g x))^T W_g + 0.5 * ((W_down^T v) * silu(W_g x))^T W_u
    g_mlp = torch.autograd.grad((y_m_relp * v).sum(), x)[0]
    gp = mlp.gate_proj(x)
    u = mlp.up_proj(x)
    g_act = F.silu(gp)
    sig = torch.sigmoid(gp)
    d_prod = v @ mlp.down_proj.weight  # [1, 3]
    g_mlp_exp = (0.5 * d_prod * u * sig) @ mlp.gate_proj.weight + (0.5 * d_prod * g_act) @ mlp.up_proj.weight
    assert torch.allclose(g_mlp, g_mlp_exp, atol=1e-6)


def test_bpd_matched_worlds_invariants():
    from research_gym.scripts.rlens3050_bpd import build_matched_worlds

    worlds = build_matched_worlds(n_nodes=16, k=8, fixed_depth=True, root_base=999000, count=12, seen=set())
    assert len(worlds) == 12
    ids = {w["root_id"] for w in worlds}
    assert len(ids) == 12
    for w in worlds:
        # Check changed_answer alters both hop-1 and terminal answer
        assert w["chg_hop1"] != w["rec_hop1"]
        assert w["chg_ans"] != w["rec_ans"]
        # Check same_answer_diff_intermediate alters hop-1 while preserving terminal answer
        assert w["sam_hop1"] != w["rec_hop1"]
        assert w["sam_ans"] == w["rec_ans"]
        # Check every variant is a valid bijection (permutation of 0..15)
        for key in ("x_rec", "x_chg", "x_sam", "x_irr", "x_wrg"):
            edges = w[key][0, :32].reshape(16, 2)
            assert sorted(edges[:, 0].tolist()) == list(range(16))
            assert sorted(edges[:, 1].tolist()) == list(range(16))


def test_basil_scoped_rules_on_tiny_dit():
    from pathlib import Path
    from research_gym.scripts.rlens3050_basil import BASIL_SRC, _import_basil, basil_relevance_rules

    if not BASIL_SRC.exists():
        return
    *_, DiTBackbone = _import_basil()

    torch.manual_seed(7)
    bb = DiTBackbone(
        vocab_size=32, hidden_size=32, n_layers=6, n_heads=4, cond_dim=16,
        mlp_ratio=2, dropout=0.0, adaLN=True, loop_layers=[1, 2],
        train_max_loops=3, inference_loops=3, loop_input_injection="prelude",
        loop_state_init="input", loophole=False,
    ).eval().requires_grad_(False)
    # Give output head non-zero weights so gradients are non-trivial
    with torch.no_grad():
        bb.output.weight.normal_(0.0, 0.2)
        for blk in bb.layers.values():
            blk.adaLN_modulation.weight.normal_(0.0, 0.1)
    toks = torch.randint(0, 32, (1, 4))
    pos = torch.arange(4).unsqueeze(0)
    cond = bb.conditioning(torch.tensor([[0.5]])).expand(1, 4, -1)

    grads = {}
    outs = {}
    for scope in ("none", "all", "core_only", "coda_only"):
        h_in = bb.tok_embeddings(toks).detach().requires_grad_(True)
        captured = []
        hdl = bb.layers["2"].register_forward_hook(lambda _m, _a, o: (o.retain_grad(), captured.append(o))[1] and None or o)
        try:
            with basil_relevance_rules(bb, scope=scope):
                out = bb(h_in, pos, cond, attn_mask=None)
                y = bb.output(out)[0, 0, 0]
        finally:
            hdl.remove()
        outs[scope] = y.detach()
        g0 = torch.autograd.grad(y, captured[0], retain_graph=True)[0]
        gl = torch.autograd.grad(y, captured[-1])[0]
        grads[scope] = (g0, gl)

    # Exact forward parity across all 4 scopes
    for sc in ("all", "core_only", "coda_only"):
        assert torch.equal(outs["none"], outs[sc])
    # At final core boundary (only coda + final norm remain): core_only == none, coda_only == all
    assert torch.allclose(grads["core_only"][1], grads["none"][1], atol=1e-6)
    assert torch.allclose(grads["coda_only"][1], grads["all"][1], atol=1e-6)
    assert not torch.allclose(grads["none"][1], grads["all"][1])
    # At loop 1 (remaining core + coda): all 4 scopes distinct
    assert not torch.allclose(grads["core_only"][0], grads["none"][0])
    assert not torch.allclose(grads["coda_only"][0], grads["none"][0])
    assert not torch.allclose(grads["core_only"][0], grads["coda_only"][0])


def test_eval_ext_and_bpd_and_figures_cpu_smoke(tmp_path):
    from research_gym.scripts.rlens3050_eval_ext import evaluate_checkpoint
    from research_gym.scripts.rlens3050_bpd import run_bpd_transfer
    from research_gym.scripts.rlens3050_figures import render_grouped_bar_chart, render_line_chart

    torch.manual_seed(3)
    m = LoopedChase(8, 24, 1, 4).eval()
    cfg = {"arch": "LoopedChase", "name": "tiny_smoke", "n_nodes": 8, "d": 24, "layers": 1, "heads": 4,
           "max_train_depth": 3, "loops": 3, "fixed_depth": True, "lam": 0.1, "seed": 3}
    ck_p = tmp_path / "tiny.final.pt"
    torch.save({"model": m.state_dict(), "cfg": cfg}, ck_p)

    res = evaluate_checkpoint(ck_p, tmp_path / "ext_out", device="cpu", fit_n=4, pilot_n=4, batch=2, root_base=10000)
    assert res["forward_parity"] is True
    assert "ctx_vjp" in res["intervention_summary"]["1"]
    assert "R" in res["finite_diff_summary"]["1"]
    assert (tmp_path / "ext_out" / "pilot.json").exists()

    bpd = run_bpd_transfer(ck_p, tmp_path / "bpd_out", device="cpu", fit_n=4, pilot_n=4, batch=2, rank_r=2, site_idx=0, root_base=10000)
    assert bpd["n_worlds"] == 4
    assert "wrong_donor_R" in bpd["changed_answer_matched_dose"]
    assert "full_cursor" in bpd["changed_answer_raw"]
    assert (tmp_path / "bpd_out" / "pilot.json").exists()

    render_grouped_bar_chart(tmp_path / "fig_bar", "Test Bar", "Sub", ["G1", "G2"], [("R", "#d62728", [0.2, 0.3]), ("J", "#1f77b4", [0.1, 0.15])], "Damage")
    render_line_chart(tmp_path / "fig_line", "Test Line", "Sub", ["T2", "T4"], [("R", "#d62728", [0.5, 0.8])], "Acc")
    assert (tmp_path / "fig_bar.png").exists() and (tmp_path / "fig_bar.svg").exists()
    assert (tmp_path / "fig_line.png").exists() and (tmp_path / "fig_line.svg").exists()


