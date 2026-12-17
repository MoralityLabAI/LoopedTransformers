"""Zero-VRAM AMD XDNA2 NPU Mechanistic Interpretability Probe Suite for Huginn-0125.

Executes five deterministic probes against a converted ``huginn-0125-npu`` DeliWeightStore
using ``HuginnNPURunner`` and ``DeliHookBus`` with 0 MiB discrete GPU VRAM:

  1. Static weight spectral audit of ``transformer.adapter.weight`` (split ``[W_s, W_e]``)
     and shared ``ln_f`` / ``SandwichBlock`` RMSNorm gain geometry.
  2. Live XDNA2 loop-trajectory, dynamic ``W_s`` vs ``W_e`` injection balance, per-loop
     coda+head readout staircase, and multi-init contraction curve.
  3. Sphere-preserving ``im(P_head)`` vs ``ker(P_head)`` dark-fiber vs random-tangent sham
     vs pure-radial SandwichBlock control via ``DeliHookBus.make_sphere_preserving_patch``.
  4. LSA-02B Proposition P2 core-block commutator norms and adjacent swap sensitivity
     across ``core_block.{0..3}``.
  5. Horizontal ``KV_{r,i}`` phase-sync audit (``per_loop``, ``last_loop_buggy``,
     ``last_loop_fixed_read``, ``compress_anchor_4``) and ``continuous_compute`` carry test.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import torch
import torch.nn.functional as F

PROMPTS: dict[str, str] = {
    "arith": "Calculate: 84 * 3 / 2 =",
    "math_word": (
        "A store sells apples for $2 each and oranges for $3 each. "
        "If Maria buys 5 apples and 4 oranges, how much does she pay in total? "
        "Answer:"
    ),
    "varchain_2hop": "a = 7\nb = a\nc = b\nWhat is the value of c? c =",
    "code_py": "def factorial(n):\n    if n <= 1:\n        return 1\n    return",
    "factual": "The capital of France is",
    "logic": "All mammals breathe air. Whales are mammals. Therefore, whales",
}


def _resolve_dirs(
    model_dir: Path | None,
    engine_dir: Path | None,
) -> tuple[Path, Path]:
    m_env = os.environ.get("NPU_DELI_MODELS_DIR", "")
    e_env = os.environ.get("NPU_DELI_ENGINE_DIR", "")
    m_path = model_dir or (Path(m_env) / "huginn-0125-npu" if m_env else None)
    e_path = engine_dir or (Path(e_env) if e_env else None)
    if m_path is None or not m_path.exists():
        raise FileNotFoundError(
            "Pass --model-dir or set NPU_DELI_MODELS_DIR pointing to huginn-0125-npu."
        )
    if e_path is None or not e_path.exists():
        raise FileNotFoundError(
            "Pass --engine-dir or set NPU_DELI_ENGINE_DIR pointing to shared/xdna2-deli-engine."
        )
    return m_path, e_path


def _effective_rank(singular_values: torch.Tensor) -> float:
    p = singular_values.double().square()
    total = float(p.sum().item())
    if total <= 0.0:
        return 0.0
    p = (p / total).clamp_min(1e-30)
    entropy = float(-(p * p.log()).sum().item())
    return math.exp(entropy)


def _kl_div_probs(p_ref: torch.Tensor, p_alt: torch.Tensor, eps: float = 1e-10) -> float:
    p = p_ref.double().clamp_min(eps)
    q = p_alt.double().clamp_min(eps)
    return float((p * (p.log() - q.log())).sum().item())


def _js_div_probs(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-10) -> float:
    m = 0.5 * (p.double() + q.double())
    return 0.5 * _kl_div_probs(p, m, eps) + 0.5 * _kl_div_probs(q, m, eps)


def run_static_audit(runner: Any) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor, torch.Tensor]:
    """Probe 1: Static spectral audit of adapter [W_s, W_e], RMSNorms, and P_head SVD."""
    t0 = time.perf_counter()
    d = runner.hidden_size  # 5280
    w_adapter = runner.store.dequant_matrix_cpu("transformer.adapter.weight").float()[:d, : 2 * d]
    assert w_adapter.shape == (d, 2 * d), f"Unexpected adapter shape: {tuple(w_adapter.shape)}"
    w_s = w_adapter[:, :d].contiguous()
    w_e = w_adapter[:, d:].contiguous()

    # Exact SVD of W_s and W_e (5280 x 5280 in float32 -> ~3-5s on CPU)
    u_s, sv_s, _ = torch.linalg.svd(w_s, full_matrices=False)
    u_e, sv_e, _ = torch.linalg.svd(w_e, full_matrices=False)

    frob_s = float(sv_s.square().sum().sqrt().item())
    frob_e = float(sv_e.square().sum().sqrt().item())
    frob_total = math.sqrt(frob_s**2 + frob_e**2)

    # Principal angles & subspace overlap between col(W_s) and col(W_e)
    overlap: dict[str, Any] = {}
    for k in (16, 64, 256):
        m = u_s[:, :k].T @ u_e[:, :k]
        pa_cos = torch.linalg.svdvals(m)
        overlap[f"top_{k}"] = {
            "mean_cos": round(float(pa_cos.mean().item()), 6),
            "max_cos": round(float(pa_cos.max().item()), 6),
            "min_cos": round(float(pa_cos.min().item()), 6),
            "subspace_overlap_fro2_over_k": round(float(pa_cos.square().mean().item()), 6),
        }

    # RMSNorm gain geometry across prelude, core, coda, and dual-role ln_f
    norm_stats: dict[str, Any] = {}
    ln_f = runner._scalars_f32["transformer.ln_f.weight"]
    for key, tensor in sorted(runner._scalars_f32.items()):
        if "norm" in key or "ln_f" in key:
            v = tensor.float().reshape(-1)
            cos_lnf = float(F.cosine_similarity(v.unsqueeze(0), ln_f.unsqueeze(0)).item()) if v.shape == ln_f.shape else None
            norm_stats[key] = {
                "mean": round(float(v.mean().item()), 6),
                "std": round(float(v.std().item()), 6),
                "rms": round(float(v.square().mean().sqrt().item()), 6),
                "min": round(float(v.min().item()), 6),
                "max": round(float(v.max().item()), 6),
                "cos_with_ln_f": round(cos_lnf, 6) if cos_lnf is not None else None,
            }

    # Randomized top-64 right singular basis of lm_head.weight (65536 x 5280) for P_head
    w_head = runner.store.dequant_matrix_cpu("lm_head.weight").float()[: runner.vocab_size, :d]  # [V, D]
    gen = torch.Generator().manual_seed(20261217)
    # Sketch via G @ W_head where G is [128, V] -> [128, D]
    g = torch.randn((128, w_head.shape[0]), generator=gen, dtype=torch.float32) / math.sqrt(128.0)
    sketch = g @ w_head  # [128, D]
    q_basis, _ = torch.linalg.qr(sketch.T)  # [D, 128]
    # One power iteration for sharp top-64 singular vectors of W_head
    y = w_head @ q_basis  # [V, 128]
    z = w_head.T @ y  # [D, 128]
    q_basis, _ = torch.linalg.qr(z)
    b_small = w_head @ q_basis  # [V, 128]
    _, head_sv, head_vh = torch.linalg.svd(b_small, full_matrices=False)
    p_head_basis = (q_basis @ head_vh[:64].T).contiguous()  # [D, 64], orthonormal columns

    # Overlap between col(W_s)/col(W_e) and P_head (does adapter write into head-readable space?)
    ws_head_overlap = float((u_s[:, :64].T @ p_head_basis).square().sum().item() / 64.0)
    we_head_overlap = float((u_e[:, :64].T @ p_head_basis).square().sum().item() / 64.0)

    def _sv_summary(sv: torch.Tensor) -> dict[str, float]:
        return {
            "sv_1": round(float(sv[0].item()), 6),
            "sv_2": round(float(sv[1].item()), 6),
            "sv_10": round(float(sv[9].item()), 6),
            "sv_64": round(float(sv[63].item()), 6),
            "sv_256": round(float(sv[255].item()), 6),
            "sv_1024": round(float(sv[1023].item()), 6),
            "sv_median": round(float(sv[len(sv) // 2].item()), 6),
            "sv_min": round(float(sv[-1].item()), 6),
            "frob_norm": round(float(sv.square().sum().sqrt().item()), 6),
            "effective_rank": round(_effective_rank(sv), 2),
            "top64_energy_share": round(float(sv[:64].square().sum().item() / sv.square().sum().item()), 6),
            "gt_1_count": int((sv > 1.0).sum().item()),
        }

    result = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "adapter_shape": list(w_adapter.shape),
        "W_s": _sv_summary(sv_s),
        "W_e": _sv_summary(sv_e),
        "ratios": {
            "frob_Ws_over_We": round(frob_s / max(frob_e, 1e-12), 6),
            "energy_share_Ws": round((frob_s**2) / (frob_total**2), 6),
            "energy_share_We": round((frob_e**2) / (frob_total**2), 6),
            "sigma1_Ws_over_We": round(float(sv_s[0].item() / sv_e[0].item()), 6),
            "median_sv_Ws_over_We": round(float(sv_s[d // 2].item() / sv_e[d // 2].item()), 6),
        },
        "col_Ws_vs_col_We_principal_angles": overlap,
        "head_subspace_alignment": {
            "lm_head_top64_sv1": round(float(head_sv[0].item()), 4),
            "lm_head_top64_sv64": round(float(head_sv[63].item()), 4),
            "col_Ws_top64_vs_P_head_64": round(ws_head_overlap, 6),
            "col_We_top64_vs_P_head_64": round(we_head_overlap, 6),
        },
        "rmsnorm_stats": norm_stats,
    }
    del w_head, w_adapter
    return result, w_s, w_e, p_head_basis


def _decode_coda_from_latent(
    runner: Any,
    latent_seq: torch.Tensor,
    freqs_cis: torch.Tensor,
    use_npu: bool = True,
) -> torch.Tensor:
    """Run ln_f -> coda(0,1) -> ln_f -> lm_head on a full-sequence latent tensor [1, S, D]."""
    from npu_deli.huginn_runner import _rms_norm

    ln_f_w = runner._scalars_f32["transformer.ln_f.weight"]
    x = _rms_norm(latent_seq.float(), ln_f_w, runner.norm_eps)
    for i in range(runner.n_coda):
        x = runner._run_sandwich_block(
            x, f"transformer.coda.{i}", freqs_cis, ("coda_probe", 0, i), None, use_npu
        )
    x = _rms_norm(x, ln_f_w, runner.norm_eps)
    # Only project last token through lm_head for speed!
    last_h = x[:, -1:, :].contiguous()
    logits = runner._linear("lm_head.weight", last_h, use_npu=use_npu)
    return logits[0, 0].float()


def _forward_custom_core_order(
    runner: Any,
    input_ids: torch.Tensor,
    core_order: tuple[int, int, int, int],
    n_loops: int = 16,
    seed: int = 42,
    use_npu: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run HuginnNPURunner forward with an arbitrary permutation of core_block.{0..3}."""
    from npu_deli.huginn_runner import _rms_norm

    if input_ids.ndim == 1:
        input_ids = input_ids.unsqueeze(0)
    _, seq_len = input_ids.shape
    freqs_cis = runner._get_freqs(0, seq_len)
    gen = torch.Generator().manual_seed(seed)

    e = runner._embed_ids(input_ids)
    if runner.embed_scale != 1.0:
        e = e * runner.embed_scale
    for i in range(runner.n_prelude):
        e = runner._run_sandwich_block(e, f"transformer.prelude.{i}", freqs_cis, ("prelude", 0, i), None, use_npu)

    x = runner.initialize_state(e, init_scale=1.0, generator=gen)
    for _ in range(n_loops):
        x = runner._linear("transformer.adapter.weight", torch.cat([x, e], dim=-1), use_npu=use_npu)
        for i in core_order:
            x = runner._run_sandwich_block(x, f"transformer.core_block.{i}", freqs_cis, ("core", 0, i), None, use_npu)

    ln_f_w = runner._scalars_f32["transformer.ln_f.weight"]
    x = _rms_norm(x, ln_f_w, runner.norm_eps)
    lat_last = x[0, -1].clone()
    for i in range(runner.n_coda):
        x = runner._run_sandwich_block(x, f"transformer.coda.{i}", freqs_cis, ("coda", 0, i), None, use_npu)
    x = _rms_norm(x, ln_f_w, runner.norm_eps)
    logits = runner._linear("lm_head.weight", x[:, -1:, :].contiguous(), use_npu=use_npu)[0, 0].float()
    return logits, lat_last


def _run_block_read_kv(
    runner: Any,
    x: torch.Tensor,
    prefix: str,
    freqs_cis: torch.Tensor,
    kv_key: tuple[str, int, int],
    kv_cache: dict[Any, tuple[torch.Tensor, torch.Tensor]] | None,
    commit_kv: bool,
    use_npu: bool,
) -> torch.Tensor:
    """SandwichBlock variant that ALWAYS reads cached past KV, committing only if commit_kv=True."""
    from npu_deli.huginn_runner import _rms_norm, apply_huginn_rotary

    b, s, e_dim = x.shape
    h1 = _rms_norm(x, runner._scalars_f32[f"{prefix}.norm_1.weight"], runner.norm_eps)
    qkv = runner._linear(f"{prefix}.attn.Wqkv.weight", h1, use_npu=use_npu)
    kv_dim = runner.num_kv_heads * runner.head_dim
    q, k, v = qkv.split([runner.hidden_size, kv_dim, kv_dim], dim=-1)
    q = q.view(b, s, runner.num_heads, runner.head_dim)
    k = k.view(b, s, runner.num_kv_heads, runner.head_dim)
    v = v.view(b, s, runner.num_kv_heads, runner.head_dim)
    if runner.qk_bias_enabled and f"{prefix}.attn.qk_bias" in runner._scalars_f32:
        qkb = runner._scalars_f32[f"{prefix}.attn.qk_bias"]
        q = q + qkb[0]
        k = k + qkb[1]
    q, k = apply_huginn_rotary(q, k, freqs_cis)
    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)

    if kv_cache is not None:
        if kv_key in kv_cache:
            pk, pv = kv_cache[kv_key]
            k_full = torch.cat([pk, k], dim=2)
            v_full = torch.cat([pv, v], dim=2)
        else:
            k_full, v_full = k, v
        if commit_kv:
            kv_cache[kv_key] = (k_full, v_full)
    else:
        k_full, v_full = k, v

    sq, sk = q.shape[2], k_full.shape[2]
    if sq == sk:
        attn_y = F.scaled_dot_product_attention(q, k_full, v_full, is_causal=(sq > 1))
    elif sq == 1:
        attn_y = F.scaled_dot_product_attention(q, k_full, v_full, is_causal=False)
    else:
        past = sk - sq
        mask = torch.ones((sq, sk), dtype=torch.bool)
        mask[:, past:] = torch.tril(torch.ones((sq, sq), dtype=torch.bool))
        attn_y = F.scaled_dot_product_attention(q, k_full, v_full, attn_mask=mask)

    attn_flat = attn_y.transpose(1, 2).contiguous().view(b, s, e_dim)
    attn_out = runner._linear(f"{prefix}.attn.proj.weight", attn_flat, use_npu=use_npu)
    x = _rms_norm(attn_out + x, runner._scalars_f32[f"{prefix}.norm_2.weight"], runner.norm_eps)
    h3 = _rms_norm(x, runner._scalars_f32[f"{prefix}.norm_3.weight"], runner.norm_eps)
    glu = runner._swiglu(f"{prefix}.mlp.gate_proj.weight", f"{prefix}.mlp.up_proj.weight", h3, use_npu=use_npu)
    mlp_out = runner._linear(f"{prefix}.mlp.proj.weight", glu, use_npu=use_npu)
    x = _rms_norm(mlp_out + x, runner._scalars_f32[f"{prefix}.norm_4.weight"], runner.norm_eps)
    return x


def _generate_kv_policy(
    runner: Any,
    input_ids: torch.Tensor,
    *,
    n_loops: int = 8,
    max_new_tokens: int = 8,
    policy: str = "per_loop",
    init_scale: float = 1.0,
    continuous_compute: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare KV cache policies and continuous_compute on live XDNA2 NPU."""
    from npu_deli.huginn_runner import _rms_norm

    if input_ids.ndim == 1:
        input_ids = input_ids.unsqueeze(0)
    gen = torch.Generator().manual_seed(seed)
    kv: dict[Any, tuple[torch.Tensor, torch.Tensor]] = {}
    ln_f_w = runner._scalars_f32["transformer.ln_f.weight"]

    def _step(toks: torch.Tensor, pos_offset: int, carry_state: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        _, s_len = toks.shape
        freqs_cis = runner._get_freqs(pos_offset, s_len)
        e = runner._embed_ids(toks)
        if runner.embed_scale != 1.0:
            e = e * runner.embed_scale
        for i in range(runner.n_prelude):
            e = _run_block_read_kv(runner, e, f"transformer.prelude.{i}", freqs_cis, ("prelude", 0, i), kv, True, True)
        if carry_state is not None:
            x = carry_state.clone().float()
        else:
            x = runner.initialize_state(e, init_scale=init_scale, generator=gen)

        for r in range(n_loops):
            x = runner._linear("transformer.adapter.weight", torch.cat([x, e], dim=-1), use_npu=True)
            if policy == "per_loop":
                kv_key_r, use_kv, commit = r, kv, True
            elif policy == "last_loop_buggy":
                kv_key_r = 0
                use_kv = kv if r == n_loops - 1 else None
                commit = r == n_loops - 1
            elif policy == "last_loop_fixed_read":
                kv_key_r, use_kv, commit = 0, kv, (r == n_loops - 1)
            elif policy == "compress_anchor_4":
                if r < 4:
                    kv_key_r, use_kv, commit = r, kv, True
                else:
                    kv_key_r, use_kv, commit = 4, kv, (r == n_loops - 1)
            else:
                raise ValueError(policy)
            for i in range(runner.n_core):
                x = _run_block_read_kv(
                    runner, x, f"transformer.core_block.{i}", freqs_cis, ("core", kv_key_r, i), use_kv, commit, True
                )
        x = _rms_norm(x, ln_f_w, runner.norm_eps)
        last_latent = x[:, -1:, :].clone()
        for i in range(runner.n_coda):
            x = _run_block_read_kv(runner, x, f"transformer.coda.{i}", freqs_cis, ("coda", 0, i), kv, True, True)
        x = _rms_norm(x, ln_f_w, runner.norm_eps)
        logits = runner._linear("lm_head.weight", x[:, -1:, :].contiguous(), use_npu=True)[0, 0].float()
        return logits, last_latent

    t0 = time.perf_counter()
    logits, carry = _step(input_ids, 0, None)
    out_ids: list[int] = []
    step_logits: list[torch.Tensor] = [logits]
    pos = int(input_ids.shape[1])
    for step in range(max_new_tokens):
        nxt = int(logits.argmax().item())
        out_ids.append(nxt)
        if step + 1 >= max_new_tokens or nxt in {65505, 65508}:
            break
        logits, carry = _step(
            torch.tensor([[nxt]], dtype=torch.long),
            pos,
            carry if continuous_compute else None,
        )
        step_logits.append(logits)
        pos += 1
    return {
        "token_ids": out_ids,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "logits": step_logits,
    }


def run_live_npu_probes(
    runner: Any,
    tokenizer: Any,
    w_s: torch.Tensor,
    w_e: torch.Tensor,
    p_head_basis: torch.Tensor,
) -> dict[str, Any]:
    """Run Probes 2, 3, 4, and 5 live on AMD XDNA2 NPU (0 MiB GPU VRAM)."""
    from npu_deli.deli_hooks import DeliHookBus, SliceSite, make_sphere_preserving_patch
    from npu_deli.huginn_runner import format_huginn_chat

    encoded: dict[str, torch.Tensor] = {}
    for name, prompt in PROMPTS.items():
        ids = tokenizer.encode(prompt, add_special_tokens=True)
        encoded[name] = torch.tensor([ids], dtype=torch.long)

    # ------------------------------------------------------------------
    # PROBE 2A: Loop trajectories, W_s vs W_e dynamic norms, readout staircase (r=0..31)
    # ------------------------------------------------------------------
    t_p2 = time.perf_counter()
    readout_steps = (0, 1, 2, 3, 5, 7, 11, 15, 23, 31)
    probe2_trajectories: dict[str, Any] = {}
    for name, ids in encoded.items():
        bus = DeliHookBus()
        # Capture full sequence at readout_steps and last-token everywhere for velocity
        bus.add_capture(
            lambda site: site.stage == "prelude" and site.layer_idx == 1,
            last_token_only=True,
        )
        bus.add_capture(
            lambda site: site.stage == "core" and site.layer_idx == 3 and site.loop_idx in readout_steps,
            last_token_only=False,
        )
        bus.add_capture(
            lambda site: site.stage == "core" and site.layer_idx == 3 and site.loop_idx not in readout_steps,
            last_token_only=True,
        )
        gen = torch.Generator().manual_seed(42)
        logits_final = runner.forward(ids, n_loops=32, init_scale=1.0, generator=gen, hooks=bus, use_npu=True)
        p_final = F.softmax(logits_final[0, -1].float(), dim=-1)
        top1_final_id = int(p_final.argmax().item())
        top1_final_tok = tokenizer.decode([top1_final_id])

        e_last = bus.captures[SliceSite("prelude", 1, 0, "resid_post")][0].float()
        we_e = w_e @ e_last
        we_e_norm = float(we_e.norm().item())

        s_lasts: list[torch.Tensor] = []
        for r in range(32):
            cap = bus.captures[SliceSite("core", 3, r, "resid_post")]
            s_lasts.append((cap[0, -1] if cap.ndim == 3 else cap[0]).float())
        s_final = s_lasts[-1]

        freqs = runner._get_freqs(0, int(ids.shape[1]))
        loop_rows: list[dict[str, Any]] = []
        tau_lock: int | None = None
        readout_top1s: dict[int, int] = {}
        for r in readout_steps:
            cap_seq = bus.captures[SliceSite("core", 3, r, "resid_post")]
            if r == 31:
                lg = logits_final[0, -1].float()
            else:
                lg = _decode_coda_from_latent(runner, cap_seq, freqs, use_npu=True)
            pr = F.softmax(lg, dim=-1)
            tid = int(pr.argmax().item())
            readout_top1s[r] = tid
            ent = float(-(pr.clamp_min(1e-10) * pr.clamp_min(1e-10).log()).sum().item())
            kl_to_final = _kl_div_probs(pr, p_final)
            sr = s_lasts[r]
            ws_s = w_s @ sr
            ws_norm = float(ws_s.norm().item())
            ws_we_cos = float(F.cosine_similarity(ws_s.unsqueeze(0), we_e.unsqueeze(0)).item())
            vel = float((sr - s_lasts[r - 1]).norm().item() / sr.norm().clamp_min(1e-8).item()) if r > 0 else 1.0
            cos_prev = float(F.cosine_similarity(sr.unsqueeze(0), s_lasts[r - 1].unsqueeze(0)).item()) if r > 0 else 0.0
            cos_final = float(F.cosine_similarity(sr.unsqueeze(0), s_final.unsqueeze(0)).item())
            loop_rows.append(
                {
                    "loop": r + 1,
                    "rms": round(float(sr.square().mean().sqrt().item()), 4),
                    "rel_velocity": round(vel, 5),
                    "cos_prev": round(cos_prev, 6),
                    "cos_final": round(cos_final, 6),
                    "ws_norm": round(ws_norm, 3),
                    "we_norm": round(we_e_norm, 3),
                    "ws_over_we_dyn": round(ws_norm / max(we_e_norm, 1e-8), 4),
                    "cos_Ws_We_dyn": round(ws_we_cos, 5),
                    "entropy": round(ent, 4),
                    "kl_to_r32": round(kl_to_final, 5),
                    "top1_token": tokenizer.decode([tid]),
                    "matches_r32": tid == top1_final_id,
                }
            )
        # Earliest sampled loop from which top1 stays locked to r=32
        for idx_s, r in enumerate(readout_steps):
            if all(readout_top1s[r2] == top1_final_id for r2 in readout_steps[idx_s:]):
                tau_lock = r + 1
                break
        probe2_trajectories[name] = {
            "prompt_tokens": int(ids.shape[1]),
            "final_r32_top1": top1_final_tok,
            "tau_lock_sampled": tau_lock,
            "steps": loop_rows,
        }

    # PROBE 2B: Multi-init contraction on live XDNA2 Q4_1 (k=4 noise seeds + zero-init)
    contraction_prompts = ("arith", "varchain_2hop", "math_word")
    contraction_steps = (0, 1, 3, 7, 15, 31)
    probe2_contraction: dict[str, Any] = {}
    for name in contraction_prompts:
        ids = encoded[name]
        fork_latents: dict[int, list[torch.Tensor]] = {r: [] for r in contraction_steps}
        fork_logits: list[torch.Tensor] = []
        for seed in (101, 202, 303, 404):
            bus = DeliHookBus()
            bus.add_capture(
                lambda site: site.stage == "core" and site.layer_idx == 3 and site.loop_idx in contraction_steps,
                last_token_only=True,
            )
            gen = torch.Generator().manual_seed(seed)
            lg = runner.forward(ids, n_loops=32, init_scale=1.0, generator=gen, hooks=bus, use_npu=True)
            fork_logits.append(F.softmax(lg[0, -1].float(), dim=-1))
            for r in contraction_steps:
                fork_latents[r].append(bus.captures[SliceSite("core", 3, r, "resid_post")][0].float())
        # Zero-init reference
        bus0 = DeliHookBus()
        bus0.add_capture(
            lambda site: site.stage == "core" and site.layer_idx == 3 and site.loop_idx in contraction_steps,
            last_token_only=True,
        )
        lg0 = runner.forward(ids, n_loops=32, init_scale=0.0, hooks=bus0, use_npu=True)
        p0 = F.softmax(lg0[0, -1].float(), dim=-1)
        by_step: dict[str, Any] = {}
        for r in contraction_steps:
            stack = torch.stack(fork_latents[r], dim=0)  # [4, D]
            mean_v = stack.mean(dim=0, keepdim=True)
            var_share = float((stack - mean_v).square().sum(dim=-1).mean().item() / stack.square().sum(dim=-1).mean().clamp_min(1e-12).item())
            cos_pairs = [
                float(F.cosine_similarity(stack[i : i + 1], stack[j : j + 1]).item())
                for i in range(4)
                for j in range(i + 1, 4)
            ]
            z0 = bus0.captures[SliceSite("core", 3, r, "resid_post")][0].float()
            cos_zero = float(F.cosine_similarity(mean_v, z0.unsqueeze(0)).item())
            by_step[str(r + 1)] = {
                "var_share": round(var_share, 6),
                "mean_pair_cos": round(sum(cos_pairs) / len(cos_pairs), 6),
                "cos_mean_vs_zero_init": round(cos_zero, 6),
            }
        top1_agree = sum(int(p.argmax().item()) == int(fork_logits[0].argmax().item()) for p in fork_logits) / 4.0
        zero_kl = _kl_div_probs(fork_logits[0], p0)
        probe2_contraction[name] = {
            "by_loop": by_step,
            "r32_top1_agreement_4forks": top1_agree,
            "r32_kl_noise_vs_zero_init": round(zero_kl, 6),
            "r32_zero_init_top1": tokenizer.decode([int(p0.argmax().item())]),
        }

    p2_elapsed = round(time.perf_counter() - t_p2, 2)

    # ------------------------------------------------------------------
    # PROBE 3: Sphere-preserving im(P_head) vs ker(P_head) vs sham vs radial control
    # ------------------------------------------------------------------
    t_p3 = time.perf_counter()
    patch_prompts = ("arith", "math_word", "varchain_2hop", "logic")
    patch_loops = (1, 5, 11, 14)  # inside n_loops=16 (loops 2, 6, 12, 15 in 1-indexed)
    rel_dose = 0.25
    probe3_rows: list[dict[str, Any]] = []
    for name in patch_prompts:
        ids = encoded[name]
        # Clean r=16 baseline
        bus_clean = DeliHookBus()
        bus_clean.add_capture(
            lambda site: site.stage == "core" and site.layer_idx == 3 and site.loop_idx in set(patch_loops) | {15},
            last_token_only=True,
        )
        gen = torch.Generator().manual_seed(42)
        lg_clean = runner.forward(ids, n_loops=16, init_scale=1.0, generator=gen, hooks=bus_clean, use_npu=True)
        p_clean = F.softmax(lg_clean[0, -1].float(), dim=-1)
        clean_tid = int(p_clean.argmax().item())
        s15_clean = bus_clean.captures[SliceSite("core", 3, 15, "resid_post")][0].float()

        for r_idx in patch_loops:
            sr = bus_clean.captures[SliceSite("core", 3, r_idx, "resid_post")][0].float()
            radius = float(sr.norm().item())
            dose_l2 = rel_dose * radius
            # Construct deterministic unit directions in im(P_head), ker(P_head), and random tangent
            g_dir = torch.Generator().manual_seed(7000 + r_idx * 17 + len(name))
            raw = torch.randn(sr.shape, generator=g_dir)
            d_im = p_head_basis @ (p_head_basis.T @ raw)
            d_im = d_im / d_im.norm().clamp_min(1e-8)
            d_ker = raw - p_head_basis @ (p_head_basis.T @ raw)
            d_ker = d_ker / d_ker.norm().clamp_min(1e-8)
            d_sham = torch.randn(sr.shape, generator=torch.Generator().manual_seed(9000 + r_idx * 31 + len(name)))
            d_sham = d_sham / d_sham.norm().clamp_min(1e-8)

            def _make_radial(dose_val: float):
                def _fn(site: SliceSite, h: torch.Tensor) -> torch.Tensor:
                    out = h.clone()
                    x = out[:, -1, :].float()
                    rad = x.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                    out[:, -1, :] = (x * (1.0 + dose_val / rad)).to(h.dtype)
                    return out

                _fn.__name__ = "radial_scale"
                _fn.requested_l2 = dose_val  # type: ignore[attr-defined]
                return _fn

            treatments = [
                ("im_P_head", make_sphere_preserving_patch(d_im, dose_l2, name="im_P_head")),
                ("ker_P_head_dark", make_sphere_preserving_patch(d_ker, dose_l2, name="ker_P_head_dark")),
                ("tangent_sham", make_sphere_preserving_patch(d_sham, dose_l2, name="tangent_sham")),
                ("pure_radial_ctrl", _make_radial(dose_l2)),
            ]
            cell: dict[str, Any] = {"prompt": name, "patch_loop": r_idx + 1, "dose_l2": round(dose_l2, 4)}
            for label, fn in treatments:
                bus = DeliHookBus()
                bus.add_intervention(
                    lambda site, target_r=r_idx: site.stage == "core" and site.layer_idx == 3 and site.loop_idx == target_r,
                    fn,
                )
                bus.add_capture(
                    lambda site: site.stage == "core" and site.layer_idx == 3 and site.loop_idx == 15,
                    last_token_only=True,
                )
                lg_p = runner.forward(
                    ids, n_loops=16, init_scale=1.0, generator=torch.Generator().manual_seed(42), hooks=bus, use_npu=True
                )
                p_p = F.softmax(lg_p[0, -1].float(), dim=-1)
                s15_p = bus.captures[SliceSite("core", 3, 15, "resid_post")][0].float()
                rcpt = bus.receipts[0]
                rel_s15_shift = float((s15_p - s15_clean).norm().item() / s15_clean.norm().clamp_min(1e-8).item())
                cell[label] = {
                    "delivered_l2": round(rcpt.delivered_l2_mean, 4),
                    "radius_rel_err": round(rcpt.radius_rel_change_max, 6),
                    "r16_latent_rel_shift": round(rel_s15_shift, 6),
                    "kl_clean_to_patch": round(_kl_div_probs(p_clean, p_p), 6),
                    "js_div": round(_js_div_probs(p_clean, p_p), 6),
                    "top1_flipped": int(p_p.argmax().item()) != clean_tid,
                }
            probe3_rows.append(cell)

    # Aggregate Probe 3 by patch_loop
    probe3_summary: dict[str, Any] = {}
    for lp in [r + 1 for r in patch_loops]:
        sub = [row for row in probe3_rows if row["patch_loop"] == lp]
        probe3_summary[f"loop_{lp}"] = {
            arm: {
                "mean_r16_latent_shift": round(sum(r[arm]["r16_latent_rel_shift"] for r in sub) / len(sub), 6),
                "mean_kl": round(sum(r[arm]["kl_clean_to_patch"] for r in sub) / len(sub), 6),
                "mean_js": round(sum(r[arm]["js_div"] for r in sub) / len(sub), 6),
                "flip_rate": round(sum(1 for r in sub if r[arm]["top1_flipped"]) / len(sub), 4),
            }
            for arm in ("im_P_head", "ker_P_head_dark", "tangent_sham", "pure_radial_ctrl")
        }
    p3_elapsed = round(time.perf_counter() - t_p3, 2)

    # ------------------------------------------------------------------
    # PROBE 4: LSA-02B Proposition P2 Core Commutator Norms & Adjacent Swaps
    # ------------------------------------------------------------------
    t_p4 = time.perf_counter()
    orders = {
        "canonical_0123": (0, 1, 2, 3),
        "swap_01_1023": (1, 0, 2, 3),
        "swap_12_0213": (0, 2, 1, 3),
        "swap_23_0132": (0, 1, 3, 2),
        "reverse_3210": (3, 2, 1, 0),
    }
    p4_swap_rows: list[dict[str, Any]] = []
    p4_commutators: dict[str, list[float]] = {"[R0,R1]": [], "[R1,R2]": [], "[R2,R3]": []}
    for name in ("arith", "varchain_2hop", "factual", "logic"):
        ids = encoded[name]
        # 1) Measure single-step commutator norms on live loop-4 state (x entering core)
        bus_mid = DeliHookBus()
        bus_mid.add_capture(
            lambda site: site.stage == "core" and site.layer_idx == 3 and site.loop_idx == 3,
            last_token_only=False,
        )
        runner.forward(ids, n_loops=4, init_scale=1.0, generator=torch.Generator().manual_seed(42), hooks=bus_mid, use_npu=True)
        x_mid = bus_mid.captures[SliceSite("core", 3, 3, "resid_post")].float()
        freqs = runner._get_freqs(0, int(ids.shape[1]))
        for (i, j), label in (((0, 1), "[R0,R1]"), ((1, 2), "[R1,R2]"), ((2, 3), "[R2,R3]")):
            a_then_b = runner._run_sandwich_block(
                runner._run_sandwich_block(x_mid, f"transformer.core_block.{i}", freqs, ("c", 0, i), None, True),
                f"transformer.core_block.{j}",
                freqs,
                ("c", 0, j),
                None,
                True,
            )
            b_then_a = runner._run_sandwich_block(
                runner._run_sandwich_block(x_mid, f"transformer.core_block.{j}", freqs, ("c", 0, j), None, True),
                f"transformer.core_block.{i}",
                freqs,
                ("c", 0, i),
                None,
                True,
            )
            comm_rel = float((a_then_b[0, -1] - b_then_a[0, -1]).norm().item() / x_mid[0, -1].norm().clamp_min(1e-8).item())
            p4_commutators[label].append(comm_rel)

        # 2) Full 16-loop swap comparison
        lg_base, lat_base = _forward_custom_core_order(runner, ids, orders["canonical_0123"], n_loops=16, seed=42)
        p_base = F.softmax(lg_base, dim=-1)
        base_tid = int(p_base.argmax().item())
        row: dict[str, Any] = {"prompt": name, "canonical_top1": tokenizer.decode([base_tid])}
        for oname, perm in orders.items():
            if oname == "canonical_0123":
                continue
            lg_o, lat_o = _forward_custom_core_order(runner, ids, perm, n_loops=16, seed=42)
            p_o = F.softmax(lg_o, dim=-1)
            row[oname] = {
                "kl_from_canonical": round(_kl_div_probs(p_base, p_o), 4),
                "js_div": round(_js_div_probs(p_base, p_o), 4),
                "latent_cos": round(float(F.cosine_similarity(lat_base.unsqueeze(0), lat_o.unsqueeze(0)).item()), 5),
                "top1_token": tokenizer.decode([int(p_o.argmax().item())]),
                "top1_match": int(p_o.argmax().item()) == base_tid,
            }
        p4_swap_rows.append(row)

    p4_comm_summary = {
        k: round(sum(v) / len(v), 5) for k, v in p4_commutators.items()
    }
    p4_swap_summary = {
        oname: {
            "mean_kl": round(sum(r[oname]["kl_from_canonical"] for r in p4_swap_rows) / len(p4_swap_rows), 4),
            "mean_js": round(sum(r[oname]["js_div"] for r in p4_swap_rows) / len(p4_swap_rows), 4),
            "mean_latent_cos": round(sum(r[oname]["latent_cos"] for r in p4_swap_rows) / len(p4_swap_rows), 5),
            "top1_match_rate": round(sum(1 for r in p4_swap_rows if r[oname]["top1_match"]) / len(p4_swap_rows), 4),
        }
        for oname in ("swap_01_1023", "swap_12_0213", "swap_23_0132", "reverse_3210")
    }
    p4_elapsed = round(time.perf_counter() - t_p4, 2)

    # ------------------------------------------------------------------
    # PROBE 5: Horizontal KV_{r,i} Phase-Sync & continuous_compute Carry Audit
    # ------------------------------------------------------------------
    t_p5 = time.perf_counter()
    kv_chat_prompts = {
        "capital_chat": format_huginn_chat("What is the capital of France?"),
        "arith_chat": format_huginn_chat("What is 84 * 3 / 2?"),
        "varchain_chat": format_huginn_chat("a = 7, b = a, c = b. What is the value of c?"),
    }
    probe5_kv: dict[str, Any] = {}
    for cname, text in kv_chat_prompts.items():
        ids = torch.tensor([tokenizer.encode(text, add_special_tokens=False)], dtype=torch.long)
        ref = _generate_kv_policy(runner, ids, n_loops=8, max_new_tokens=8, policy="per_loop", seed=42)
        ref_probs = [F.softmax(lg, dim=-1) for lg in ref["logits"]]
        entry: dict[str, Any] = {
            "per_loop_text": tokenizer.decode(ref["token_ids"]),
            "per_loop_ids": ref["token_ids"],
        }
        for pol in ("last_loop_buggy", "last_loop_fixed_read", "compress_anchor_4"):
            res = _generate_kv_policy(runner, ids, n_loops=8, max_new_tokens=8, policy=pol, seed=42)
            # Token-1 KL (first decode step after prefill -> exact single-token decode test!)
            kl_tok1 = (
                _kl_div_probs(ref_probs[1], F.softmax(res["logits"][1], dim=-1))
                if len(ref_probs) > 1 and len(res["logits"]) > 1
                else 0.0
            )
            entry[pol] = {
                "text": tokenizer.decode(res["token_ids"]),
                "exact_seq_match": res["token_ids"] == ref["token_ids"],
                "token_prefix_match": sum(a == b for a, b in zip(res["token_ids"], ref["token_ids"])),
                "decode_step1_kl_vs_per_loop": round(kl_tok1, 5),
                "elapsed_s": res["elapsed_s"],
            }
        # Continuous compute & zero-init comparison on exact per_loop KV
        cc = _generate_kv_policy(
            runner, ids, n_loops=8, max_new_tokens=8, policy="per_loop", init_scale=1.0, continuous_compute=True, seed=42
        )
        zi = _generate_kv_policy(
            runner, ids, n_loops=8, max_new_tokens=8, policy="per_loop", init_scale=0.0, continuous_compute=False, seed=42
        )
        entry["continuous_compute_per_loop"] = {
            "text": tokenizer.decode(cc["token_ids"]),
            "exact_seq_match": cc["token_ids"] == ref["token_ids"],
            "decode_step1_kl_vs_noise_init": round(
                _kl_div_probs(ref_probs[1], F.softmax(cc["logits"][1], dim=-1))
                if len(ref_probs) > 1 and len(cc["logits"]) > 1
                else 0.0,
                5,
            ),
        }
        entry["zero_init_per_loop"] = {
            "text": tokenizer.decode(zi["token_ids"]),
            "exact_seq_match": zi["token_ids"] == ref["token_ids"],
            "decode_step1_kl_vs_noise_init": round(
                _kl_div_probs(ref_probs[1], F.softmax(zi["logits"][1], dim=-1))
                if len(ref_probs) > 1 and len(zi["logits"]) > 1
                else 0.0,
                5,
            ),
        }
        probe5_kv[cname] = entry
    p5_elapsed = round(time.perf_counter() - t_p5, 2)

    return {
        "probe2_trajectories": probe2_trajectories,
        "probe2_contraction": probe2_contraction,
        "probe2_elapsed_s": p2_elapsed,
        "probe3_dark_fiber_summary": probe3_summary,
        "probe3_dark_fiber_rows": probe3_rows,
        "probe3_elapsed_s": p3_elapsed,
        "probe4_commutator_norms": p4_comm_summary,
        "probe4_swap_summary": p4_swap_summary,
        "probe4_swap_rows": p4_swap_rows,
        "probe4_elapsed_s": p4_elapsed,
        "probe5_kv_and_carry": probe5_kv,
        "probe5_elapsed_s": p5_elapsed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--engine-dir", type=Path, default=None)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/benchmarks/huginn_0125_npu_mechinterp_20261217.json"),
    )
    parser.add_argument("--static-only", action="store_true")
    parser.add_argument("--reuse-static-json", type=Path, default=None)
    args = parser.parse_args()

    model_dir, engine_dir = _resolve_dirs(args.model_dir, args.engine_dir)
    if str(engine_dir) not in sys.path:
        sys.path.insert(0, str(engine_dir))

    from tokenizers import Tokenizer  # type: ignore
    from npu_deli.huginn_runner import HuginnNPURunner

    t_all = time.perf_counter()
    runner = HuginnNPURunner(model_dir, use_npu=not args.static_only, fast_mode=True)
    try:
        if args.reuse_static_json is not None and args.reuse_static_json.exists():
            prev = json.loads(args.reuse_static_json.read_text(encoding="utf-8"))
            static_res = prev["probe1_static_spectral"]
            d = runner.hidden_size
            w_adapter = runner.store.dequant_matrix_cpu("transformer.adapter.weight").float()[:d, : 2 * d]
            w_s = w_adapter[:, :d].contiguous()
            w_e = w_adapter[:, d:].contiguous()
            w_head = runner.store.dequant_matrix_cpu("lm_head.weight").float()[: runner.vocab_size, :d]
            gen = torch.Generator().manual_seed(20261217)
            g = torch.randn((128, w_head.shape[0]), generator=gen, dtype=torch.float32) / math.sqrt(128.0)
            q_basis, _ = torch.linalg.qr((g @ w_head).T)
            q_basis, _ = torch.linalg.qr(w_head.T @ (w_head @ q_basis))
            _, _, head_vh = torch.linalg.svd(w_head @ q_basis, full_matrices=False)
            p_head_basis = (q_basis @ head_vh[:64].T).contiguous()
            del w_head, w_adapter
        else:
            static_res, w_s, w_e, p_head_basis = run_static_audit(runner)
        payload: dict[str, Any] = {
            "schema": "lsa.huginn_0125_npu_mechinterp.v1",
            "model": "tomg-group-umd/huginn-0125",
            "quantization": "Q4_1 weights / Q8_0 embeddings (AMD XDNA2 aie2p DeliWeightStore)",
            "gpu_vram_used_mib": 0,
            "probe1_static_spectral": static_res,
        }
        if not args.static_only:
            tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))

            class _TokWrap:
                def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
                    ids = tok.encode(text).ids
                    if add_special_tokens and (not ids or ids[0] != 65504):
                        return [65504] + ids
                    return ids

                def decode(self, ids: list[int]) -> str:
                    return tok.decode(ids, skip_special_tokens=False)

            live_res = run_live_npu_probes(runner, _TokWrap(), w_s, w_e, p_head_basis)
            payload.update(live_res)
        payload["total_elapsed_s"] = round(time.perf_counter() - t_all, 2)
    finally:
        runner.close()

    canonical_bytes = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["payload_sha256"] = hashlib.sha256(canonical_bytes).hexdigest()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out} in {payload['total_elapsed_s']}s (sha256={payload['payload_sha256']})")


if __name__ == "__main__":
    main()
