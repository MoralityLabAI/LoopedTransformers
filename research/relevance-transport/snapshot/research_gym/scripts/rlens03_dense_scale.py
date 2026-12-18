"""LT-RLENS-03 Unified Dense Scaling Engine (SCALE-01, SCALE-02, SCALE-03).

Supports LlamaForCausalLM (SmolLM2-135M/360M/1.7B), Qwen3ForCausalLM (Qwen3-0.6B/1.7B/4B),
and SmolLM3ForCausalLM (SmolLM3-3B) strictly inside the RTX 3050 4 GiB VRAM ceiling via:
  - Native BF16/FP32 (`--quant none`) for <= 0.6B models
  - GPU weight-only per-row INT8 (`--quant int8_wo_gpu`) for ~1.7B models (~2.1 GiB VRAM)
  - CPU-streamed weight-only per-row INT8 (`--quant int8_wo_cpu`) for 3B-4B models (~0.9 GiB VRAM)
with exact native-vs-modified bitwise forward parity inside each numerical representation
and separate quantized-vs-BF16 reference forward & gradient error auditing.

Measures all three independent interpretability axes separately:
  - Axis A: Semantic accessibility (answer & intermediate readout across J, R, hybrid, logit, ridge, R_shuf, prior)
  - Axis B: Local causal sensitivity (equal-dose margin damage across J, R, hybrid, logit, ridge, ctx_vjp, ctx_relp, sham0/1)
  - Axis C: Causal mediation (matched donor/recipient activation patching + irrelevant-edit & wrong-donor controls)
Plus:
  - SCALE-02: Conditional lens banks K in {1, 2, 4, 8, 16} (structure, activation k-means, random partition)
  - SCALE-03: Subspace transport retention & causal damage across r in {2, 4, 8, 16, 32, 64}
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
import gc
import hashlib
import json
import math
from pathlib import Path
import random
import time
from unittest.mock import patch

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from research_gym.scripts.rlens3050 import ForwardAs, dump, rank
from research_gym.scripts.rlens3050_eval_ext import nvidia_smi_mem_mib


# ============================================================================
# Architecture-Specific Relevance Rules (RMSNorm + SiLU + SwiGLU Half-Product)
# Attention strictly untouched; bitwise forward parity enforced via ForwardAs.
# ============================================================================

def _relp_rmsnorm(mod: nn.Module, orig_forward):
    eps = getattr(mod, "variance_epsilon", getattr(mod, "eps", 1e-6))

    def fwd(hidden_states: torch.Tensor) -> torch.Tensor:
        val = orig_forward(hidden_states)
        x_f = hidden_states.float()
        inv_rms = (x_f.pow(2).mean(-1, keepdim=True) + eps).rsqrt().detach()
        proxy = (x_f * inv_rms).to(hidden_states.dtype) * mod.weight
        return ForwardAs.apply(val.detach(), proxy)

    return fwd


def _relp_swiglu_mlp(mlp: nn.Module):
    def fwd(x: torch.Tensor) -> torch.Tensor:
        g_in = mlp.gate_proj(x)
        u = mlp.up_proj(x)
        g_val = mlp.act_fn(g_in)
        sig = torch.sigmoid(g_in.float()).to(g_in.dtype).detach()
        g_proxy = ForwardAs.apply(g_val.detach(), g_in * sig)
        prod_val = g_val * u
        prod_proxy = 0.5 * (g_proxy * u.detach() + g_val.detach() * u)
        prod = ForwardAs.apply(prod_val.detach(), prod_proxy)
        return mlp.down_proj(prod)

    return fwd


@contextmanager
def dense_scoped_rules(model: nn.Module, scope: str = "none"):
    """Apply RMSNorm + SiLU + SwiGLU half-product rules with scope in {'none', 'all', 'hybrid'}."""
    if scope == "none":
        yield
        return
    layers = model.model.layers
    n_layers = len(layers)
    if scope == "all":
        target_indices = range(n_layers)
    elif scope == "hybrid":
        # Tail-only RelP: ordinary exact VJP in first 2/3 of layers, RelP in final 1/3 + final norm
        start_tail = (2 * n_layers) // 3
        target_indices = range(start_tail, n_layers)
    else:
        raise ValueError(f"unsupported dense scope: {scope}")

    with ExitStack() as stack:
        for idx in target_indices:
            layer = layers[idx]
            stack.enter_context(patch.object(layer.input_layernorm, "forward", _relp_rmsnorm(layer.input_layernorm, layer.input_layernorm.forward)))
            stack.enter_context(patch.object(layer.post_attention_layernorm, "forward", _relp_rmsnorm(layer.post_attention_layernorm, layer.post_attention_layernorm.forward)))
            stack.enter_context(patch.object(layer.mlp, "forward", _relp_swiglu_mlp(layer.mlp)))
        final_norm = model.model.norm
        stack.enter_context(patch.object(final_norm, "forward", _relp_rmsnorm(final_norm, final_norm.forward)))
        yield


# ============================================================================
# Weight-Only Per-Row Symmetric INT8 Linear (GPU-Resident or CPU-Streamed)
# Zero saved dequantized weight matrices in autograd graph!
# ============================================================================

class _Int8WOLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, q_w: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor | None):
        ctx.save_for_backward(q_w, scale)
        w_deq = q_w.to(device=x.device, dtype=x.dtype, non_blocking=True) * scale.to(device=x.device, dtype=x.dtype, non_blocking=True)
        return F.linear(x, w_deq, bias)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        q_w, scale = ctx.saved_tensors
        w_deq = q_w.to(device=grad_out.device, dtype=grad_out.dtype, non_blocking=True) * scale.to(device=grad_out.device, dtype=grad_out.dtype, non_blocking=True)
        return grad_out @ w_deq, None, None, None


class Int8WOLinear(nn.Module):
    """Drop-in frozen weight-only symmetric per-row INT8 linear module with exact dequant backward."""

    def __init__(self, lin: nn.Linear, store_device: str, compute_dtype: torch.dtype):
        super().__init__()
        w = lin.weight.detach().cpu().float()
        scale = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 127.0
        q = torch.round(w / scale).clamp(-127, 127).to(torch.int8)
        q_t = q.to(store_device)
        s_t = scale.to(dtype=compute_dtype, device=store_device)
        if store_device == "cpu" and torch.cuda.is_available():
            q_t = q_t.pin_memory()
            s_t = s_t.pin_memory()
        self.register_buffer("q_w", q_t)
        self.register_buffer("scale", s_t)
        if lin.bias is not None:
            self.register_buffer("bias_buf", lin.bias.detach().to(dtype=compute_dtype))
        else:
            self.bias_buf = None
        self.in_features = lin.in_features
        self.out_features = lin.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = None if self.bias_buf is None else self.bias_buf.to(device=x.device, dtype=x.dtype)
        return _Int8WOLinearFn.apply(x, self.q_w, self.scale, b)


def quantize_model_int8_wo(model: nn.Module, store_device: str, compute_device: str, compute_dtype: torch.dtype) -> int:
    """Replace all transformer-block nn.Linear layers (and lm_head if CPU-streamed) with Int8WOLinear."""
    n_replaced = 0
    for layer in model.model.layers:
        for parent, names in [
            (layer.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj")),
            (layer.mlp, ("gate_proj", "up_proj", "down_proj")),
        ]:
            for nm in names:
                if hasattr(parent, nm) and isinstance(getattr(parent, nm), nn.Linear):
                    mod = getattr(parent, nm)
                    setattr(parent, nm, Int8WOLinear(mod, store_device=store_device, compute_dtype=compute_dtype))
                    n_replaced += 1
    # Keep embed_tokens on compute_device (small or CPU-indexed); quantize lm_head too for CPU-streamed 3B/4B
    if store_device == "cpu" and isinstance(model.lm_head, nn.Linear):
        model.lm_head = Int8WOLinear(model.lm_head, store_device="cpu", compute_dtype=compute_dtype)
        n_replaced += 1
    # Move remaining small modules (norms, embeddings, q_norm/k_norm) to compute_device
    model.model.embed_tokens.to(device=compute_device, dtype=compute_dtype)
    model.model.norm.to(device=compute_device, dtype=compute_dtype)
    if hasattr(model.model, "rotary_emb"):
        model.model.rotary_emb.to(device=compute_device)
    if isinstance(model.lm_head, nn.Linear):
        model.lm_head.to(device=compute_device, dtype=compute_dtype)
    for layer in model.model.layers:
        layer.input_layernorm.to(device=compute_device, dtype=compute_dtype)
        layer.post_attention_layernorm.to(device=compute_device, dtype=compute_dtype)
        for qkn in ("q_norm", "k_norm"):
            if hasattr(layer.self_attn, qkn):
                getattr(layer.self_attn, qkn).to(device=compute_device, dtype=compute_dtype)
    gc.collect()
    if compute_device.startswith("cuda"):
        torch.cuda.empty_cache()
    return n_replaced


def get_candidate_unembed_weights(model: nn.Module, cand_ids: torch.Tensor) -> torch.Tensor:
    """Extract [C, d] float32 candidate unembedding rows for both nn.Linear and Int8WOLinear lm_head."""
    head = model.lm_head
    if isinstance(head, Int8WOLinear):
        idx_cpu = cand_ids.detach().cpu()
        w = head.q_w.index_select(0, idx_cpu).float() * head.scale.index_select(0, idx_cpu).float()
        return w.to(cand_ids.device)
    return head.weight.detach().index_select(0, cand_ids).float()


def apply_lm_head_candidates(model: nn.Module, h_normed: torch.Tensor, cand_ids: torch.Tensor) -> torch.Tensor:
    """Compute candidate logits [B, C] directly without materializing full [B, S, V] vocab logits."""
    head = model.lm_head
    if isinstance(head, Int8WOLinear):
        idx = cand_ids.to(head.q_w.device)
        q_sub = head.q_w.index_select(0, idx)
        s_sub = head.scale.index_select(0, idx)
        b_sub = None if head.bias_buf is None else head.bias_buf.index_select(0, cand_ids.to(head.bias_buf.device)).to(device=h_normed.device, dtype=h_normed.dtype)
        return _Int8WOLinearFn.apply(h_normed, q_sub, s_sub, b_sub).float()
    w_sub = head.weight.index_select(0, cand_ids)
    b_sub = None if head.bias is None else head.bias.index_select(0, cand_ids)
    return F.linear(h_normed, w_sub, b_sub).float()


# ============================================================================
# Six Matched Exact-Answer Task Families (Zero Collisions + Donor Controls)
# ============================================================================

FACTUAL_WORLD_BANK = [
    # (entity, country_inter_idx, capital_ans_idx)
    # 0: France/Paris, 1: Japan/Tokyo, 2: Italy/Rome, 3: Egypt/Cairo, 4: Britain/London, 5: Germany/Berlin
    ("The Eiffel Tower", 0, 0), ("The Louvre Museum", 0, 0), ("Notre-Dame Cathedral", 0, 0),
    ("Palace of Versailles", 0, 0), ("Mont Saint-Michel", 0, 0), ("Marseille", 0, 0),
    ("Lyon", 0, 0), ("Bordeaux", 0, 0), ("Nice", 0, 0), ("Strasbourg", 0, 0),
    ("Toulouse", 0, 0), ("Normandy", 0, 0), ("Champagne region", 0, 0), ("Provence", 0, 0),
    ("Arc de Triomphe", 0, 0), ("Champs-Elysees", 0, 0),
    ("Mount Fuji", 1, 1), ("Kyoto", 1, 1), ("Osaka", 1, 1), ("Hiroshima", 1, 1),
    ("Hokkaido", 1, 1), ("Nagasaki", 1, 1), ("Yokohama", 1, 1), ("Okinawa", 1, 1),
    ("Sapporo", 1, 1), ("Nara", 1, 1), ("Kobe", 1, 1), ("Fukuoka", 1, 1),
    ("Shibuya", 1, 1), ("Nagoya", 1, 1), ("Sendai", 1, 1), ("Shinkansen railway", 1, 1),
    ("The Colosseum", 2, 2), ("Venice", 2, 2), ("Milan", 2, 2), ("Florence", 2, 2),
    ("Naples", 2, 2), ("Sicily", 2, 2), ("Tuscany", 2, 2), ("Leaning Tower of Pisa", 2, 2),
    ("Pompeii", 2, 2), ("Turin", 2, 2), ("Verona", 2, 2), ("Genoa", 2, 2),
    ("Bologna", 2, 2), ("Sardinia", 2, 2), ("Mount Vesuvius", 2, 2), ("Amalfi Coast", 2, 2),
    ("The Great Pyramid of Giza", 3, 3), ("The Great Sphinx", 3, 3), ("Luxor", 3, 3),
    ("Alexandria", 3, 3), ("Aswan", 3, 3), ("Valley of the Kings", 3, 3), ("Suez Canal", 3, 3),
    ("Karnak Temple", 3, 3), ("Sinai Peninsula", 3, 3), ("Abu Simbel", 3, 3),
    ("Memphis ruins", 3, 3), ("Nile Delta", 3, 3), ("Sharm El Sheikh", 3, 3), ("Hurghada", 3, 3),
    ("Giza Plateau", 3, 3), ("Saqqara", 3, 3),
    ("Big Ben", 4, 4), ("Stonehenge", 4, 4), ("Manchester", 4, 4), ("Liverpool", 4, 4),
    ("Edinburgh", 4, 4), ("Oxford University", 4, 4), ("Cambridge University", 4, 4),
    ("Birmingham", 4, 4), ("Glasgow", 4, 4), ("Bristol", 4, 4), ("York Minster", 4, 4),
    ("Buckingham Palace", 4, 4), ("Tower of London", 4, 4), ("Cornwall", 4, 4),
    ("Lake District", 4, 4), ("Cardiff", 4, 4),
    ("Munich", 5, 5), ("Hamburg", 5, 5), ("Frankfurt", 5, 5), ("Cologne Cathedral", 5, 5),
    ("Brandenburg Gate", 5, 5), ("Bavaria", 5, 5), ("Stuttgart", 5, 5), ("Dresden", 5, 5),
    ("Leipzig", 5, 5), ("Nuremberg", 5, 5), ("Black Forest", 5, 5), ("Neuschwanstein Castle", 5, 5),
    ("Heidelberg", 5, 5), ("Dusseldorf", 5, 5), ("Bremen", 5, 5), ("Hannover", 5, 5),
]


def build_scale_tasks(task: str, seed_start: int, count: int) -> tuple[list[str], list[str] | None, str, list[dict]]:
    """Build collision-free exact-answer tasks with matched donor/irrelevant prompts and structure buckets.

    Returns: (answer_cands, intermediate_cands_or_None, prior_prompt, rows)
    """
    rng = random.Random(seed_start)
    seen: set[str] = set()

    if task == "register_overwrite":
        cands = [" A", " B", " C", " D", " E", " F"]
        syms = ["A", "B", "C", "D", "E", "F"]
        regs = ["R1", "R2", "R3", "R4"]
        fewshot = (
            "Track the final value stored in the asked register.\n"
            "R1 = B; R2 = D; R1 = F. Value of R1: F\n"
            "R1 = C; R2 = A; R2 = E. Value of R2: E\n"
            "R3 = F; R4 = A; R3 = C. Value of R3: C\n"
        )
        prior_prompt = f"{fewshot}Value of R1:"
        rows = []
        while len(rows) < count:
            v_old, v_other, v_new, v_alt, v_irrel = rng.sample(range(6), 5)
            t_reg, o_reg = rng.sample(regs, 2)
            flip = rng.randrange(2)
            def _mk(vo, vot, vn):
                if flip == 0:
                    return f"{t_reg} = {syms[vo]}; {o_reg} = {syms[vot]}; {t_reg} = {syms[vn]}."
                return f"{o_reg} = {syms[vot]}; {t_reg} = {syms[vo]}; {t_reg} = {syms[vn]}."
            stmt = _mk(v_old, v_other, v_new)
            rid = hashlib.sha256(f"{task}|{stmt}|{t_reg}".encode()).hexdigest()
            if rid in seen:
                continue
            seen.add(rid)
            rows.append({
                "root_id": rid, "seed": seed_start + len(rows),
                "prompt": f"{fewshot}{stmt} Value of {t_reg}:",
                "donor_prompt": f"{fewshot}{_mk(v_old, v_other, v_alt)} Value of {t_reg}:",
                "irrel_prompt": f"{fewshot}{_mk(v_old, v_irrel, v_new)} Value of {t_reg}:",
                "answer_idx": v_new, "donor_answer_idx": v_alt, "intermediate_idx": v_old,
                "struct_bucket": regs.index(t_reg) * 2 + flip,
            })
        return cands, cands, prior_prompt, rows

    if task == "boolean_two_write":
        cands = [" True", " False"]
        names = ["True", "False"]
        fewshot = (
            "Compute the final Boolean value of the asked variable.\n"
            "X = True; Y = False; X = not Y. Final X: True\n"
            "X = False; Y = True; X = not Y. Final X: False\n"
            "X = True; Y = True; X = X and Y. Final X: True\n"
            "X = False; Y = False; X = X or Y. Final X: False\n"
        )
        prior_prompt = f"{fewshot}Final X:"
        var_pairs = [
            ("P", "Q"), ("U", "V"), ("M", "N"), ("A", "B"), ("S", "T"), ("K", "L"),
            ("C", "D"), ("E", "F"), ("G", "H"), ("J", "W"), ("R", "Z"), ("Q", "P"),
            ("V", "U"), ("N", "M"), ("B", "A"), ("T", "S"), ("L", "K"), ("D", "C"),
            ("F", "E"), ("H", "G"), ("W", "J"), ("Z", "R"), ("X1", "Y1"), ("X2", "Y2"),
            ("P1", "Q1"), ("P2", "Q2"), ("A1", "B1"), ("A2", "B2"), ("M1", "N1"), ("U1", "V1"),
        ]
        ops = ["not_b", "eq_b", "and_ab", "or_ab"]
        def _eval_bool(op, x0, y0):
            bx, by = (x0 == 0), (y0 == 0)
            if op == "not_b": return 0 if (not by) else 1
            if op == "eq_b": return 0 if by else 1
            if op == "and_ab": return 0 if (bx and by) else 1
            return 0 if (bx or by) else 1
        rows = []
        while len(rows) < count:
            va, vb = rng.choice(var_pairs)
            op = rng.choice(ops)
            x0, y0 = rng.randrange(2), rng.randrange(2)
            ans = _eval_bool(op, x0, y0)
            # Construct donor by flipping y0 (or x0 if y0 doesn't change answer)
            dx0, dy0 = x0, 1 - y0
            if _eval_bool(op, dx0, dy0) == ans:
                dx0, dy0 = 1 - x0, 1 - y0
            d_ans = _eval_bool(op, dx0, dy0)
            if d_ans == ans:
                continue
            def _mk_expr(o):
                if o == "not_b": return f"{va} = not {vb}"
                if o == "eq_b": return f"{va} = {vb}"
                if o == "and_ab": return f"{va} = {va} and {vb}"
                return f"{va} = {va} or {vb}"
            expr = _mk_expr(op)
            stmt = f"{va} = {names[x0]}; {vb} = {names[y0]}; {expr}."
            rid = hashlib.sha256(f"{task}|{stmt}".encode()).hexdigest()
            if rid in seen:
                continue
            seen.add(rid)
            d_stmt = f"{va} = {names[dx0]}; {vb} = {names[dy0]}; {expr}."
            # Irrelevant edit: flip x0 when op ignores x0 (not_b / eq_b), else keep identical statement with renamed unused var
            if op in ("not_b", "eq_b"):
                ir_stmt = f"{va} = {names[1 - x0]}; {vb} = {names[y0]}; {expr}."
            else:
                ir_stmt = stmt
            rows.append({
                "root_id": rid, "seed": seed_start + len(rows),
                "prompt": f"{fewshot}{stmt} Final {va}:",
                "donor_prompt": f"{fewshot}{d_stmt} Final {va}:",
                "irrel_prompt": f"{fewshot}{ir_stmt} Final {va}:",
                "answer_idx": ans, "donor_answer_idx": d_ans, "intermediate_idx": x0,
                "struct_bucket": ops.index(op) * 2 + y0,
            })
        return cands, cands, prior_prompt, rows

    if task == "multi_slot_binding":
        cands = [" A", " B", " C", " D", " E", " F"]
        syms = ["A", "B", "C", "D", "E", "F"]
        slots = ["K1", "K2", "K3", "K4"]
        fewshot = (
            "Return the letter bound to the requested slot.\n"
            "K1 = D, K2 = A, K3 = F, K4 = B. Slot K3: F\n"
            "K1 = C, K2 = E, K3 = A, K4 = D. Slot K2: E\n"
            "K1 = F, K2 = B, K3 = C, K4 = A. Slot K4: A\n"
        )
        prior_prompt = f"{fewshot}Slot K1:"
        rows = []
        while len(rows) < count:
            vals = rng.sample(range(6), 6)  # 4 slot values + 2 unused alternates
            s_vals = vals[:4]
            alt_ans, alt_irrel = vals[4], vals[5]
            q_idx = rng.randrange(4)
            ir_idx = (q_idx + 1) % 4
            def _mk_s(vs):
                return ", ".join(f"{slots[i]} = {syms[vs[i]]}" for i in range(4))
            stmt = _mk_s(s_vals)
            rid = hashlib.sha256(f"{task}|{stmt}|{q_idx}".encode()).hexdigest()
            if rid in seen:
                continue
            seen.add(rid)
            d_vals = list(s_vals); d_vals[q_idx] = alt_ans
            ir_vals = list(s_vals); ir_vals[ir_idx] = alt_irrel
            rows.append({
                "root_id": rid, "seed": seed_start + len(rows),
                "prompt": f"{fewshot}{stmt}. Slot {slots[q_idx]}:",
                "donor_prompt": f"{fewshot}{_mk_s(d_vals)}. Slot {slots[q_idx]}:",
                "irrel_prompt": f"{fewshot}{_mk_s(ir_vals)}. Slot {slots[q_idx]}:",
                "answer_idx": s_vals[q_idx], "donor_answer_idx": alt_ans, "intermediate_idx": s_vals[ir_idx],
                "struct_bucket": q_idx,
            })
        return cands, cands, prior_prompt, rows

    if task == "two_hop_factual":
        cands = [" Paris", " Tokyo", " Rome", " Cairo", " London", " Berlin"]
        inter_cands = [" France", " Japan", " Italy", " Egypt", " Britain", " Germany"]
        fewshot = (
            "Answer with the capital city of the country where the landmark or city is located.\n"
            "Fact: The Prado Museum is in Spain. Capital of that country: Madrid\n"
            "Fact: The CN Tower is in Canada. Capital of that country: Ottawa\n"
            "Fact: The Acropolis is in Greece. Capital of that country: Athens\n"
        )
        prior_prompt = f"{fewshot}Question: Capital of that country:"
        # Shuffle deterministically without replacement across all 96 distinct landmarks
        bank = list(FACTUAL_WORLD_BANK)
        rng.shuffle(bank)
        assert count <= len(bank), f"two_hop_factual supports up to {len(bank)} unique items, got {count}"
        # Group by country for donor & irrelevant swaps
        by_country = {c: [b for b in bank if b[1] == c] for c in range(6)}
        rows = []
        for idx, (ent, c_idx, a_idx) in enumerate(bank[:count]):
            d_c = (c_idx + 1 + rng.randrange(5)) % 6
            d_ent = rng.choice(by_country[d_c])[0]
            same_c_others = [b[0] for b in by_country[c_idx] if b[0] != ent]
            ir_ent = rng.choice(same_c_others)
            prompt = f"{fewshot}Question: {ent} is in a country. Capital of that country:"
            rid = hashlib.sha256(f"{task}|{ent}".encode()).hexdigest()
            rows.append({
                "root_id": rid, "seed": seed_start + idx,
                "prompt": prompt,
                "donor_prompt": f"{fewshot}Question: {d_ent} is in a country. Capital of that country:",
                "irrel_prompt": f"{fewshot}Question: {ir_ent} is in a country. Capital of that country:",
                "answer_idx": a_idx, "donor_answer_idx": d_c, "intermediate_idx": c_idx,
                "struct_bucket": c_idx,
            })
        return cands, inter_cands, prior_prompt, rows

    if task == "pointer_chase":
        cands = [" A", " B", " C", " D", " E", " F"]
        syms = ["A", "B", "C", "D", "E", "F"]
        fewshot = (
            "Follow two arrows from the start letter.\n"
            "Map: A->C, B->E, C->D, D->F, E->A, F->B. Start: A. Two steps: D\n"
            "Map: A->F, B->A, C->E, D->B, E->C, F->D. Start: B. Two steps: F\n"
            "Map: A->D, B->C, C->A, D->E, E->F, F->B. Start: E. Two steps: B\n"
        )
        prior_prompt = f"{fewshot}Start: A. Two steps:"
        rows = []
        while len(rows) < count:
            perm = list(range(6))
            rng.shuffle(perm)
            start = rng.randrange(6)
            h1 = perm[start]
            h2 = perm[h1]
            if h1 == start or h1 == h2 or h2 == start:
                continue
            order = list(range(6))
            rng.shuffle(order)
            m_str = ", ".join(f"{syms[s]}->{syms[perm[s]]}" for s in order)
            rid = hashlib.sha256(f"{task}|{m_str}|{start}".encode()).hexdigest()
            if rid in seen:
                continue
            seen.add(rid)
            # Donor: swap destinations of h1 and an unused node u to change h2 while preserving bijection
            unused = [u for u in range(6) if u not in (start, h1)]
            u_swap = rng.choice(unused)
            d_perm = list(perm); d_perm[h1], d_perm[u_swap] = d_perm[u_swap], d_perm[h1]
            d_h2 = d_perm[d_perm[start]]
            if d_h2 == h2:
                continue
            # Irrelevant: swap two edges NOT touching start or h1
            ir_nodes = [u for u in range(6) if u not in (start, h1)]
            ir_perm = list(perm)
            if len(ir_nodes) >= 2:
                a0, b0 = ir_nodes[0], ir_nodes[1]
                ir_perm[a0], ir_perm[b0] = ir_perm[b0], ir_perm[a0]
            dm_str = ", ".join(f"{syms[s]}->{syms[d_perm[s]]}" for s in order)
            irm_str = ", ".join(f"{syms[s]}->{syms[ir_perm[s]]}" for s in order)
            rows.append({
                "root_id": rid, "seed": seed_start + len(rows),
                "prompt": f"{fewshot}Map: {m_str}. Start: {syms[start]}. Two steps:",
                "donor_prompt": f"{fewshot}Map: {dm_str}. Start: {syms[start]}. Two steps:",
                "irrel_prompt": f"{fewshot}Map: {irm_str}. Start: {syms[start]}. Two steps:",
                "answer_idx": h2, "donor_answer_idx": d_h2, "intermediate_idx": h1,
                "struct_bucket": start,
            })
        return cands, cands, prior_prompt, rows

    if task == "context_routing":
        # Real-LLM test of LTB-01 Context Cancellation & SCALE-02 Conditional Lenses!
        # Mode FIRST returns Slot1; Mode SECOND returns Slot2; Mode THIRD returns Slot3; Mode FOURTH returns Slot4.
        # Same pair of active slots have opposing routing modes across contexts!
        cands = [" A", " B", " C", " D", " E", " F"]
        syms = ["A", "B", "C", "D", "E", "F"]
        modes = ["FIRST", "SECOND", "THIRD", "FOURTH"]
        fewshot = (
            "Follow the routing mode to choose the exact letter from the four slots.\n"
            "Slots: [C, F, A, D]. Mode: FIRST. Output: C\n"
            "Slots: [E, B, D, A]. Mode: SECOND. Output: B\n"
            "Slots: [A, D, F, C]. Mode: THIRD. Output: F\n"
            "Slots: [B, E, C, F]. Mode: FOURTH. Output: F\n"
        )
        prior_prompt = f"{fewshot}Mode: FIRST. Output:"
        rows = []
        while len(rows) < count:
            vals = rng.sample(range(6), 6)
            s_vals = vals[:4]
            alt_ans, alt_irrel = vals[4], vals[5]
            m_idx = rng.randrange(4)
            other_m = (m_idx + 1) % 4
            def _mk_r(vs, mi):
                return f"Slots: [{', '.join(syms[v] for v in vs)}]. Mode: {modes[mi]}."
            stmt = _mk_r(s_vals, m_idx)
            rid = hashlib.sha256(f"{task}|{stmt}".encode()).hexdigest()
            if rid in seen:
                continue
            seen.add(rid)
            # Donor switches the Mode flag (context-routing flip!) while keeping slots identical!
            d_stmt = _mk_r(s_vals, other_m)
            # Irrelevant edits an unchosen slot
            ir_vals = list(s_vals); ir_vals[(m_idx + 2) % 4] = alt_irrel
            ir_stmt = _mk_r(ir_vals, m_idx)
            rows.append({
                "root_id": rid, "seed": seed_start + len(rows),
                "prompt": f"{fewshot}{stmt} Output:",
                "donor_prompt": f"{fewshot}{d_stmt} Output:",
                "irrel_prompt": f"{fewshot}{ir_stmt} Output:",
                "answer_idx": s_vals[m_idx], "donor_answer_idx": s_vals[other_m],
                "intermediate_idx": s_vals[other_m],
                "struct_bucket": m_idx,
            })
        return cands, cands, prior_prompt, rows

    raise ValueError(f"unknown task: {task}")


# ============================================================================
# Forward Tracing, Quantized-vs-BF16 Audit, Ridge Probes, SCALE-02 & SCALE-03
# ============================================================================

def trace_model(
    model: nn.Module,
    input_ids: torch.Tensor,
    site_layers: list[int],
    cand_ids: torch.Tensor,
    scope: str = "none",
    grad: bool = False,
    shift: tuple[int, torch.Tensor] | None = None,
):
    """Run forward pass capturing residual stream at `site_layers`; computes only candidate logits."""
    captured: dict[int, torch.Tensor] = {}
    delivered: list[torch.Tensor] = []

    def make_hook(l_idx: int):
        def hook(_mod, _args, out):
            is_tup = isinstance(out, tuple)
            h = out[0] if is_tup else out
            if shift is not None and l_idx == shift[0]:
                y = h.clone()
                delta = shift[1].to(dtype=y.dtype, device=y.device)
                if delta.ndim == 1:
                    y[:, -1] = y[:, -1] + delta
                    delivered.append((y[:, -1].float() - h[:, -1].float()).norm(dim=-1))
                else:
                    y = y + delta
                    delivered.append((y.float() - h.float()).flatten(1).norm(dim=-1))
                h = y
            if grad:
                if not h.requires_grad:
                    h.requires_grad_(True)
                h.retain_grad()
            captured[l_idx] = h
            return (h,) + out[1:] if is_tup else h
        return hook

    def embed_hook(_mod, _args, out):
        if grad and not out.requires_grad:
            return out.detach().requires_grad_(True)
        return out

    handles = [model.model.layers[l].register_forward_hook(make_hook(l)) for l in site_layers]
    if grad:
        handles.append(model.model.embed_tokens.register_forward_hook(embed_hook))
    try:
        with dense_scoped_rules(model, scope=scope):
            base_out = model.model(input_ids=input_ids, use_cache=False)
            h_final = base_out.last_hidden_state[:, -1, :]  # [B, d] (already passed through model.model.norm!)
            cand_logits = apply_lm_head_candidates(model, h_final, cand_ids)  # [B, C]
    finally:
        for hd in handles:
            hd.remove()

    states = [captured[l] for l in site_layers]
    return cand_logits, states, delivered


def fit_ridge_probe(H_fit: np.ndarray, y_fit: np.ndarray, n_classes: int, lam: float = 10.0) -> tuple[np.ndarray, np.ndarray]:
    """Fit L2-regularized multi-class linear ridge probe (fit-only!) returning W [C, d], b [C]."""
    n, d = H_fit.shape
    Y = np.eye(n_classes, dtype=np.float64)[y_fit]  # [N, C]
    mu = H_fit.mean(axis=0, keepdims=True)
    Hc = (H_fit - mu).astype(np.float64)
    # Dual ridge (N x N solve since N << d!): W = Y^T (Hc Hc^T + lam I)^{-1} Hc
    K = Hc @ Hc.T + lam * np.eye(n, dtype=np.float64)
    alpha = np.linalg.solve(K, Y - Y.mean(axis=0, keepdims=True))  # [N, C]
    W = (alpha.T @ Hc).astype(np.float32)  # [C, d]
    b = (Y.mean(axis=0) - (mu[0] @ W.T)).astype(np.float32)
    return W, b


def _kmeans_assign(H_fit: np.ndarray, K: int, seed: int = 1234) -> np.ndarray:
    """Spherical k-means on fit hidden states (100% label-free routing!), returning unit centroids [K, d]."""
    rng = np.random.default_rng(seed)
    X = H_fit.astype(np.float64)
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    n, d = X.shape
    K_eff = min(K, n)
    idx = rng.choice(n, size=K_eff, replace=False)
    C = X[idx].copy()
    lbl = np.zeros(n, dtype=int)
    for it in range(20):
        new_lbl = np.argmax(X @ C.T, axis=1)
        if np.array_equal(new_lbl, lbl) and it > 0:
            break
        lbl = new_lbl
        for j in range(K_eff):
            m = lbl == j
            if m.any():
                c = X[m].mean(axis=0)
                C[j] = c / max(np.linalg.norm(c), 1e-12)
    return C.astype(np.float32)


def _orthonormal_basis_from_rows(rows: np.ndarray, rank_k: int) -> np.ndarray:
    """Return orthonormal basis Q [d, r] spanning top-r right singular vectors of `rows` [M, d]."""
    _, _, vt = np.linalg.svd(rows.astype(np.float64), full_matrices=False)
    r = min(rank_k, vt.shape[0])
    return vt[:r].T.astype(np.float32)  # [d, r]


def run_quantized_reference_audit(
    model_path: str,
    model_q: nn.Module,
    sample_ids: torch.Tensor,
    site_layers: list[int],
    cand_ids: torch.Tensor,
    quant_mode: str,
    compute_dtype: torch.dtype,
    device: str,
) -> dict:
    """Separate quantized-vs-BF16 reference forward & gradient error audit (CPU BF16/FP32 ref for >=3B)."""
    if quant_mode == "none":
        return {"quant_mode": "none", "status": "NATIVE_UNQUANTIZED_REFERENCE"}

    # Capture quantized model logits & loop-0/mid J & R gradients
    with torch.no_grad():
        yq_clean, _, _ = trace_model(model_q, sample_ids, site_layers, cand_ids, scope="none", grad=False)
    yq_j, stq_j, _ = trace_model(model_q, sample_ids, site_layers, cand_ids, scope="none", grad=True)
    gq_j = torch.autograd.grad(yq_j[0, 0] - yq_j[0, 1], [stq_j[0], stq_j[len(site_layers) // 2]])
    gq_j = [g[0, -1].detach().float().cpu() for g in gq_j]
    del yq_j, stq_j
    yq_r, stq_r, _ = trace_model(model_q, sample_ids, site_layers, cand_ids, scope="all", grad=True)
    gq_r = torch.autograd.grad(yq_r[0, 0] - yq_r[0, 1], [stq_r[0], stq_r[len(site_layers) // 2]])
    gq_r = [g[0, -1].detach().float().cpu() for g in gq_r]
    q_fwd_parity = float((yq_clean.cpu() - yq_r.detach().cpu()).abs().max())
    del yq_r, stq_r
    torch.cuda.empty_cache()

    # Load BF16 reference on CPU (avoids exceeding 4 GiB VRAM while comparing exact BF16 reference!)
    ref_model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16, low_cpu_mem_usage=True)
    ref_model.eval().requires_grad_(False)
    ids_cpu = sample_ids.cpu()
    cids_cpu = cand_ids.cpu()
    yr_j, str_j, _ = trace_model(ref_model, ids_cpu, site_layers, cids_cpu, scope="none", grad=True)
    gr_j = torch.autograd.grad(yr_j[0, 0] - yr_j[0, 1], [str_j[0], str_j[len(site_layers) // 2]])
    gr_j = [g[0, -1].detach().float().cpu() for g in gr_j]
    yr_clean = yr_j.detach().cpu()
    del yr_j, str_j
    yr_r, str_r, _ = trace_model(ref_model, ids_cpu, site_layers, cids_cpu, scope="all", grad=True)
    gr_r = torch.autograd.grad(yr_r[0, 0] - yr_r[0, 1], [str_r[0], str_r[len(site_layers) // 2]])
    gr_r = [g[0, -1].detach().float().cpu() for g in gr_r]
    del yr_r, str_r, ref_model
    gc.collect()

    def _cmp(a: torch.Tensor, b: torch.Tensor) -> dict:
        cos = float((a @ b) / (a.norm() * b.norm()).clamp_min(1e-12))
        abs_e = float((a - b).norm())
        rel_e = float(abs_e / b.norm().clamp_min(1e-12))
        return {
            "cosine_vs_bf16_ref": round(cos, 6),
            "abs_l2_err": round(abs_e, 6),
            "rel_l2_err": round(rel_e, 6),
            "quant_norm": round(float(a.norm()), 6),
            "ref_norm": round(float(b.norm()), 6),
        }

    return {
        "quant_mode": quant_mode,
        "reference": "cpu_bf16_exact",
        "quant_internal_J_vs_R_forward_parity_max_diff": q_fwd_parity,
        "quant_vs_ref_logit_max_abs_err": round(float((yq_clean.cpu() - yr_clean).abs().max()), 6),
        "quant_vs_ref_logit_rms_err": round(float((yq_clean.cpu() - yr_clean).pow(2).mean().sqrt()), 6),
        "early_site_J": _cmp(gq_j[0], gr_j[0]),
        "early_site_R": _cmp(gq_r[0], gr_r[0]),
        "mid_site_J": _cmp(gq_j[1], gr_j[1]),
        "mid_site_R": _cmp(gq_r[1], gr_r[1]),
    }


def run_dense_scale(args) -> dict:
    device = args.device
    dtype = torch.float32 if args.dtype == "fp32" else torch.bfloat16
    if device.startswith("cuda"):
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        torch.cuda.reset_peak_memory_stats()

    t_load0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    load_dtype = dtype
    model = AutoModelForCausalLM.from_pretrained(args.model_path, dtype=load_dtype, low_cpu_mem_usage=True)
    model.eval().requires_grad_(False)
    n_params = sum(p.numel() for p in model.parameters())
    n_layers = len(model.model.layers)
    d_model = int(model.config.hidden_size)
    arch_name = model.__class__.__name__

    n_quant_replaced = 0
    if args.quant == "none":
        model.to(device)
    elif args.quant == "int8_wo_gpu":
        n_quant_replaced = quantize_model_int8_wo(model, store_device=device, compute_device=device, compute_dtype=dtype)
    elif args.quant == "int8_wo_cpu":
        n_quant_replaced = quantize_model_int8_wo(model, store_device="cpu", compute_device=device, compute_dtype=dtype)
    else:
        raise ValueError(f"unknown quant mode: {args.quant}")
    load_sec = time.perf_counter() - t_load0

    # Pick 6 evenly spaced layers (~10%, 25%, 40%, 55%, 72%, 88% of depth)
    fracs = [0.08, 0.24, 0.40, 0.56, 0.72, 0.88]
    site_layers = sorted(set(max(0, min(n_layers - 1, int(round(f * (n_layers - 1))))) for f in fracs))
    early_idx = 0
    mid_idx = len(site_layers) // 2
    med_idx = min(len(site_layers) - 1, 4)  # ~72% depth where dense copy/routing heads write to last token!
    early_layer = site_layers[early_idx]
    mid_layer = site_layers[mid_idx]
    med_layer = site_layers[med_idx]

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    all_summaries = {}
    quant_audit = None

    for t_idx, task in enumerate(tasks):
        t0 = time.perf_counter()
        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()

        cands, inter_cands, prior_prompt, all_rows = build_scale_tasks(task, args.root_base + t_idx * 100_000, args.fit + args.dev)
        fit_rows = all_rows[:args.fit]
        dev_rows = all_rows[args.fit:]
        assert len({r["root_id"] for r in all_rows}) == args.fit + args.dev, "fit/dev collision!"

        cand_id_lists = [tokenizer.encode(c, add_special_tokens=False) for c in cands]
        assert all(len(ids) == 1 for ids in cand_id_lists), f"multi-token candidate in {task}: {cand_id_lists}"
        cand_ids = torch.tensor([ids[0] for ids in cand_id_lists], dtype=torch.long, device=device)
        n_cands = len(cands)

        # Intermediate candidate ids (distinct for two_hop_factual: country names!)
        if inter_cands is not None and inter_cands != cands:
            ic_lists = [tokenizer.encode(c, add_special_tokens=False) for c in inter_cands]
            assert all(len(ids) == 1 for ids in ic_lists), f"multi-token intermediate in {task}: {ic_lists}"
            inter_cand_ids = torch.tensor([ids[0] for ids in ic_lists], dtype=torch.long, device=device)
        else:
            inter_cand_ids = cand_ids

        fit_toks = [tokenizer(r["prompt"], return_tensors="pt")["input_ids"] for r in fit_rows]
        dev_toks = [tokenizer(r["prompt"], return_tensors="pt")["input_ids"] for r in dev_rows]
        prior_tok = tokenizer(prior_prompt, return_tensors="pt")["input_ids"].to(device)

        # 1. Exact bitwise forward parity check across none / all / hybrid
        with torch.no_grad():
            x0 = fit_toks[0].to(device)
            y_j0, st_j0, _ = trace_model(model, x0, site_layers, cand_ids, scope="none")
            y_r0, st_r0, _ = trace_model(model, x0, site_layers, cand_ids, scope="all")
            y_h0, st_h0, _ = trace_model(model, x0, site_layers, cand_ids, scope="hybrid")
            fwd_parity = (
                torch.equal(y_j0, y_r0)
                and torch.equal(y_j0, y_h0)
                and all(torch.equal(a, b) for a, b in zip(st_j0, st_r0))
                and all(torch.equal(a, b) for a, b in zip(st_j0, st_h0))
            )
            max_fwd_diff = max(float((y_j0 - y_r0).abs().max()), float((y_j0 - y_h0).abs().max()))
            assert fwd_parity, f"forward parity failed on {args.model_label}/{task}: diff={max_fwd_diff}"
            # Prompt-only prior logits
            prior_logits, _, _ = trace_model(model, prior_tok, [site_layers[-1]], cand_ids, scope="none")
            prior_pred = int(prior_logits[0].argmax().item())

        # Optional quantized-vs-BF16 reference audit once per model load
        if quant_audit is None and args.quant_audit:
            quant_audit = run_quantized_reference_audit(
                args.model_path, model, x0, site_layers, cand_ids, args.quant, dtype, device
            )
            dump(out_dir / "quantized_gradient_audit.json", quant_audit)

        # 2. Fit J, R, hybrid candidate-token maps + store per-root fit hidden states & per-root VJPs for SCALE-02/03!
        t_fit0 = time.perf_counter()
        n_sites = len(site_layers)
        # Keep per-root fit hidden states [N_fit, n_sites, d] and per-root early/mid VJPs [N_fit, C, d] on CPU
        H_fit = np.zeros((args.fit, n_sites, d_model), dtype=np.float32)
        G_fit_early = {sc: np.zeros((args.fit, n_cands, d_model), dtype=np.float32) for sc in ("J", "R", "hybrid")}
        G_fit_mid = {sc: np.zeros((args.fit, n_cands, d_model), dtype=np.float32) for sc in ("J", "R", "hybrid")}

        maps = {}
        coherence = {}
        rms_norms = {}
        fit_state_norms_ref = None
        for sc_flag, nm in (("none", "J"), ("all", "R"), ("hybrid", "hybrid")):
            total = torch.zeros((n_sites, n_cands, d_model), dtype=torch.float64)
            sq_sum = torch.zeros((n_sites, n_cands), dtype=torch.float64)
            s_norms = [[] for _ in range(n_sites)]
            for fi, x_cpu in enumerate(fit_toks):
                x = x_cpu.to(device)
                y, states, _ = trace_model(model, x, site_layers, cand_ids, scope=sc_flag, grad=True)
                for c in range(n_cands):
                    gs = torch.autograd.grad(y[:, c].sum(), states, retain_graph=(c + 1 < n_cands))
                    g_last = torch.stack([g[0, -1].detach().double().cpu() for g in gs])  # [n_sites, d]
                    total[:, c] += g_last
                    sq_sum[:, c] += g_last.square().sum(dim=-1)
                    G_fit_early[nm][fi, c] = g_last[early_idx].float().numpy()
                    G_fit_mid[nm][fi, c] = g_last[mid_idx].float().numpy()
                for si, st in enumerate(states):
                    vec = st[0, -1].detach().float().cpu()
                    s_norms[si].append(float(vec.norm()))
                    if nm == "J":
                        H_fit[fi, si] = vec.numpy()
                del y, states, gs
            maps[nm] = (total / args.fit).float()  # [n_sites, C, d]
            coherence[nm] = ((total / args.fit).square().sum(dim=-1) / (sq_sum / args.fit).clamp_min(1e-30)).mean(dim=-1).float().tolist()
            rms_norms[nm] = (sq_sum / args.fit).mean(dim=-1).sqrt().float().tolist()
            med = torch.tensor([float(np.median(ns)) for ns in s_norms], dtype=torch.float32)
            if fit_state_norms_ref is None:
                fit_state_norms_ref = med
            else:
                assert torch.allclose(fit_state_norms_ref, med, atol=1e-4)
        fit_sec = time.perf_counter() - t_fit0
        doses = 0.1 * fit_state_norms_ref  # [n_sites]

        # Fit supervised ridge probes on H_fit (fit-only!) for BOTH answer AND intermediate labels!
        y_fit_ans = np.array([r["answer_idx"] for r in fit_rows], dtype=np.int64)
        y_fit_int = np.array([r["intermediate_idx"] for r in fit_rows], dtype=np.int64)
        ridge_ans_W = []
        ridge_ans_b = []
        ridge_int_W = []
        ridge_int_b = []
        for si in range(n_sites):
            wa, ba = fit_ridge_probe(H_fit[:, si, :], y_fit_ans, n_cands, lam=10.0)
            wi, bi = fit_ridge_probe(H_fit[:, si, :], y_fit_int, len(inter_cand_ids), lam=10.0)
            ridge_ans_W.append(torch.from_numpy(wa))
            ridge_ans_b.append(torch.from_numpy(ba))
            ridge_int_W.append(torch.from_numpy(wi))
            ridge_int_b.append(torch.from_numpy(bi))
        maps["ridge"] = torch.stack(ridge_ans_W, dim=0)  # [n_sites, C, d]

        # Shuffled-label control on R
        perm_rng = torch.Generator().manual_seed(args.root_base + t_idx + 31415)
        shuf = torch.randperm(n_cands, generator=perm_rng)
        if n_cands == 2:
            shuf = torch.tensor([1, 0])
        elif torch.equal(shuf, torch.arange(n_cands)):
            shuf = torch.roll(shuf, 1)
        maps["R_shuf"] = maps["R"][:, shuf, :]

        # Candidate unembedding weights [C, d]
        head_w = get_candidate_unembed_weights(model, cand_ids).cpu()  # [C, d]

        # 3. Pre-fit SCALE-02 Conditional Lens Banks (K = 1, 2, 4, 8, 16) on FIT ONLY at early_idx!
        scale02_banks = {}
        fit_buckets = np.array([r["struct_bucket"] for r in fit_rows], dtype=np.int64)
        if args.run_scale02:
            for K in (1, 2, 4, 8, 16):
                if K > args.fit:
                    continue
                # (a) Activation-geometry k-means (100% label-free!)
                cents_act = _kmeans_assign(H_fit[:, early_idx, :], K, seed=args.root_base + K * 97 + t_idx)
                H_unit = H_fit[:, early_idx, :] / np.maximum(np.linalg.norm(H_fit[:, early_idx, :], axis=1, keepdims=True), 1e-12)
                lbl_act = np.argmax(H_unit @ cents_act.T, axis=1)
                # (b) Random partition (matched K control)
                rng_rp = np.random.default_rng(args.root_base + K * 131 + t_idx)
                lbl_rand = rng_rp.integers(0, K, size=args.fit)
                # (c) Structure-bucket routing (modulo K)
                lbl_struct = fit_buckets % K

                bank_k = {"act_centroids": cents_act}
                for route_nm, lbls in (("act", lbl_act), ("rand", lbl_rand), ("struct", lbl_struct)):
                    bank_k[route_nm] = {}
                    for arm_nm in ("J", "R", "hybrid"):
                        G_arr = G_fit_early[arm_nm]  # [N_fit, C, d]
                        c_maps = np.zeros((K, n_cands, d_model), dtype=np.float32)
                        c_cohs = []
                        for j in range(K):
                            msk = lbls == j
                            if msk.any():
                                sub = G_arr[msk]
                                m_j = sub.mean(axis=0)
                                c_maps[j] = m_j
                                sq_m = float((m_j ** 2).sum(axis=-1).mean())
                                sq_e = float((sub ** 2).sum(axis=-1).mean())
                                c_cohs.append(sq_m / max(sq_e, 1e-30))
                            else:
                                c_maps[j] = maps[arm_nm][early_idx].numpy()
                        bank_k[route_nm][arm_nm] = {"maps": c_maps, "mean_within_coherence": float(np.mean(c_cohs)) if c_cohs else 0.0}
                scale02_banks[K] = bank_k

        # 4. Pre-fit SCALE-03 Orthonormal Subspaces at early_idx & mid_idx for ranks r in {2,4,8,16,32,64}
        scale03_bases = {}
        if args.run_scale03:
            s3_ranks = [r for r in (2, 4, 8, 16, 32, 64) if r < d_model]
            Q_unemb = _orthonormal_basis_from_rows(head_w.numpy(), n_cands)  # [d, C]
            for site_tag, s_i, G_src in (("early", early_idx, G_fit_early["J"]), ("mid", mid_idx, G_fit_mid["J"])):
                flat_g = G_src.reshape(-1, d_model)
                Q_act_full = _orthonormal_basis_from_rows(H_fit[:, s_i, :], max(s3_ranks))
                Q_grad_full = _orthonormal_basis_from_rows(flat_g, max(s3_ranks))
                Q_ridge_full = _orthonormal_basis_from_rows(ridge_ans_W[s_i].numpy(), n_cands)
                rng_s3 = np.random.default_rng(args.root_base + s_i * 701 + t_idx)
                Q_rand_full, _ = np.linalg.qr(rng_s3.normal(size=(d_model, max(s3_ranks))))
                Q_rand_full = Q_rand_full.astype(np.float32)
                scale03_bases[site_tag] = {
                    "ranks": s3_ranks,
                    "unemb": Q_unemb,
                    "ridge": Q_ridge_full,
                    "act_full": Q_act_full,
                    "grad_full": Q_grad_full,
                    "rand_full": Q_rand_full,
                }

        # 5. Evaluate fresh DEV roots across ALL THREE AXES + SCALE-02 + SCALE-03!
        task_dir = out_dir / task
        task_dir.mkdir(parents=True, exist_ok=True)
        dev_records = []
        scale02_eval = {K: {rn: {an: {"dmg": [], "top1": []} for an in ("J", "R", "hybrid")} for rn in ("act", "rand", "struct")} for K in scale02_banks}
        scale03_ret = {
            st: {
                "unemb": {"norm_J": [], "norm_R": [], "dmg_ratio": []},
                "ridge": {"norm_J": [], "norm_R": [], "dmg_ratio": []},
                **{f"{fam}_r{r}": {"norm_J": [], "norm_R": [], "dmg_ratio": []} for fam in ("act", "grad", "rand") for r in scale03_bases[st]["ranks"]},
            }
            for st in scale03_bases
        }
        med_records = []
        n_med = min(args.med_roots, args.dev)

        # Precompute rank-min(4, C) subspaces at med_idx (~72% depth) for Axis C Causal Mediation
        med_rank = min(4, n_cands)
        med_bases = {
            "J": torch.from_numpy(_orthonormal_basis_from_rows(maps["J"][med_idx].numpy(), med_rank)).to(device),
            "R": torch.from_numpy(_orthonormal_basis_from_rows(maps["R"][med_idx].numpy(), med_rank)).to(device),
            "hybrid": torch.from_numpy(_orthonormal_basis_from_rows(maps["hybrid"][med_idx].numpy(), med_rank)).to(device),
            "logit": torch.from_numpy(_orthonormal_basis_from_rows(head_w.numpy(), med_rank)).to(device),
            "ridge": torch.from_numpy(_orthonormal_basis_from_rows(maps["ridge"][med_idx].numpy(), med_rank)).to(device),
        }
        rng_mb = np.random.default_rng(args.root_base + 9901 + t_idx)
        q_shm, _ = np.linalg.qr(rng_mb.normal(size=(d_model, med_rank)))
        med_bases["sham0"] = torch.from_numpy(q_shm.astype(np.float32)).to(device)

        with (task_dir / "cases.jsonl").open("w", encoding="utf-8") as cf, (task_dir / "fsi_cases.jsonl").open("w", encoding="utf-8") as bf:
            for di, (row, x_cpu) in enumerate(zip(dev_rows, dev_toks)):
                x = x_cpu.to(device)
                ans = row["answer_idx"]
                inter = row["intermediate_idx"]
                g_rng = torch.Generator().manual_seed(row["seed"] + 8888888)
                foil = (1 - ans) if n_cands == 2 else (ans + int(torch.randint(1, n_cands, (), generator=g_rng))) % n_cands
                m_fn = lambda y: float(y[0, ans] - y[0, foil])

                with torch.no_grad():
                    clean_c, states, _ = trace_model(model, x, site_layers, cand_ids, scope="none")
                clean_margin = m_fn(clean_c)
                clean_ok = int(clean_c.argmax(-1).item() == ans)
                prior_ok = int(prior_pred == ans)

                # Context-specific ordinary VJP & context-specific RelP at early and mid layers
                yc_j, st_j, _ = trace_model(model, x, [early_layer, mid_layer], cand_ids, scope="none", grad=True)
                gj_e, gj_m = torch.autograd.grad(yc_j[0, ans] - yc_j[0, foil], st_j)
                ctx_vjp = {early_layer: gj_e[0, -1].detach().float(), mid_layer: gj_m[0, -1].detach().float()}
                del yc_j, st_j, gj_e, gj_m

                yc_r, st_r, _ = trace_model(model, x, [early_layer, mid_layer], cand_ids, scope="all", grad=True)
                gr_e, gr_m = torch.autograd.grad(yc_r[0, ans] - yc_r[0, foil], st_r)
                ctx_relp = {early_layer: gr_e[0, -1].detach().float(), mid_layer: gr_m[0, -1].detach().float()}
                del yc_r, st_r, gr_e, gr_m

                # --- AXIS A: Semantic Accessibility across all sites ---
                readouts = []
                with torch.no_grad():
                    for si, st in enumerate(states):
                        h = st[0, -1].float()  # [d] on device
                        h_n = model.model.norm(st[:, -1:, :]).squeeze(1)  # [1, d]
                        sc_map = {
                            "J": maps["J"][si].to(h) @ h,
                            "R": maps["R"][si].to(h) @ h,
                            "hybrid": maps["hybrid"][si].to(h) @ h,
                            "R_shuf": maps["R_shuf"][si].to(h) @ h,
                            "ridge": ridge_ans_W[si].to(h) @ h + ridge_ans_b[si].to(h),
                            "logit": apply_lm_head_candidates(model, h_n, cand_ids)[0],
                        }
                        # Intermediate readout (uses inter_cand_ids for two_hop_factual country tokens!)
                        inter_logit = apply_lm_head_candidates(model, h_n, inter_cand_ids)[0]
                        inter_ridge = ridge_int_W[si].to(h) @ h + ridge_int_b[si].to(h)
                        site_ro = {}
                        for nm, v in sc_map.items():
                            site_ro[nm] = {
                                "answer_rank": rank(v, ans),
                                "answer_top1": int(v.argmax().item() == ans),
                                "intermediate_rank": rank(inter_logit, inter) if nm == "logit" else (rank(inter_ridge, inter) if nm == "ridge" else rank(v, inter)),
                                "intermediate_top1": int((inter_logit if nm == "logit" else (inter_ridge if nm == "ridge" else v)).argmax().item() == inter),
                            }
                        readouts.append(site_ro)

                # --- AXIS B: Local Causal Sensitivity at early (all roots) & mid (all roots unless fast_eval) ---
                interventions = {}
                b_sites = [(early_idx, early_layer)] if args.fast_eval else [(early_idx, early_layer), (mid_idx, mid_layer)]
                with torch.no_grad():
                    for s_idx, l_id in b_sites:
                        dose = float(doses[s_idx])
                        dirs = {
                            "J": (maps["J"][s_idx, ans] - maps["J"][s_idx, foil]).to(device),
                            "R": (maps["R"][s_idx, ans] - maps["R"][s_idx, foil]).to(device),
                            "hybrid": (maps["hybrid"][s_idx, ans] - maps["hybrid"][s_idx, foil]).to(device),
                            "R_shuf": (maps["R_shuf"][s_idx, ans] - maps["R_shuf"][s_idx, foil]).to(device),
                            "ridge": (maps["ridge"][s_idx, ans] - maps["ridge"][s_idx, foil]).to(device),
                            "logit": (head_w[ans] - head_w[foil]).to(device),
                            "ctx_vjp": ctx_vjp[l_id],
                            "ctx_relp": ctx_relp[l_id],
                            "sham0": torch.randn(d_model, generator=torch.Generator().manual_seed(row["seed"] + l_id * 97 + 1)).to(device),
                            "sham1": torch.randn(d_model, generator=torch.Generator().manual_seed(row["seed"] + l_id * 97 + 2)).to(device),
                        }
                        l_res = {}
                        for nm, vec in dirs.items():
                            vn = float(vec.norm())
                            if vn < 1e-12:
                                l_res[nm] = {"margin_damage": 0.0, "bounded_damage": 0.0, "correct": clean_ok, "delivered_norm": 0.0}
                                continue
                            y_p, _, deliv = trace_model(model, x, [l_id], cand_ids, scope="none", shift=(l_id, -dose * vec / vn))
                            dmg = clean_margin - m_fn(y_p)
                            l_res[nm] = {
                                "margin_damage": dmg,
                                "bounded_damage": math.tanh(dmg / 2.0),
                                "correct": int(y_p.argmax(-1).item() == ans),
                                "delivered_norm": float(deliv[0].item()),
                            }
                        interventions[f"L{l_id}"] = l_res

                # --- SCALE-02: Evaluate conditional lens banks on this fresh dev root (early_layer) ---
                s2_causal_n = min(8 if args.fast_eval else 32, args.dev)
                if scale02_banks:
                    h_e = states[early_idx][0, -1].float().cpu().numpy()
                    h_e_u = h_e / max(float(np.linalg.norm(h_e)), 1e-12)
                    dose_e = float(doses[early_idx])
                    with torch.no_grad():
                        for K, bk in scale02_banks.items():
                            c_act = int(np.argmax(h_e_u @ bk["act_centroids"].T))
                            c_struct = int(row["struct_bucket"] % K)
                            c_rand = int((row["seed"] * 17 + K) % K)
                            for rn, cid in (("act", c_act), ("struct", c_struct), ("rand", c_rand)):
                                for an in ("J", "R", "hybrid"):
                                    M_c = bk[rn][an]["maps"][cid]  # [C, d]
                                    scores_c = M_c @ h_e
                                    scale02_eval[K][rn][an]["top1"].append(int(np.argmax(scores_c) == ans))
                                    if di < s2_causal_n:
                                        if K == 1 and f"L{early_layer}" in interventions:
                                            scale02_eval[K][rn][an]["dmg"].append(interventions[f"L{early_layer}"][an]["margin_damage"])
                                        else:
                                            v_c = torch.from_numpy(M_c[ans] - M_c[foil]).to(device)
                                            vn = float(v_c.norm())
                                            if vn > 1e-12:
                                                yp, _, _ = trace_model(model, x, [early_layer], cand_ids, scope="none", shift=(early_layer, -dose_e * v_c / vn))
                                                scale02_eval[K][rn][an]["dmg"].append(clean_margin - m_fn(yp))
                                            else:
                                                scale02_eval[K][rn][an]["dmg"].append(0.0)

                # --- SCALE-03: Subspace transport retention & projected causal sensitivity ---
                s3_causal_n = min(6 if args.fast_eval else 16, args.dev)
                if scale03_bases:
                    for site_tag, s_i, l_id in (("early", early_idx, early_layer), ("mid", mid_idx, mid_layer)):
                        gj_np = ctx_vjp[l_id].cpu().numpy()
                        gr_np = ctx_relp[l_id].cpu().numpy()
                        nj = max(float(np.linalg.norm(gj_np)), 1e-12)
                        nr = max(float(np.linalg.norm(gr_np)), 1e-12)
                        dose_s = float(doses[s_i])
                        full_dmg = interventions[f"L{l_id}"]["ctx_vjp"]["margin_damage"] if f"L{l_id}" in interventions else 0.0
                        sb = scale03_bases[site_tag]

                        def _eval_sub(key: str, Q: np.ndarray, do_causal: bool):
                            pj = Q @ (Q.T @ gj_np)
                            pr = Q @ (Q.T @ gr_np)
                            scale03_ret[site_tag][key]["norm_J"].append(float(np.linalg.norm(pj)) / nj)
                            scale03_ret[site_tag][key]["norm_R"].append(float(np.linalg.norm(pr)) / nr)
                            if do_causal:
                                p_t = torch.from_numpy(pj).to(device)
                                pn = float(p_t.norm())
                                if pn > 1e-12 and abs(full_dmg) > 1e-4:
                                    with torch.no_grad():
                                        yp, _, _ = trace_model(model, x, [l_id], cand_ids, scope="none", shift=(l_id, -dose_s * p_t / pn))
                                    scale03_ret[site_tag][key]["dmg_ratio"].append((clean_margin - m_fn(yp)) / full_dmg)

                        do_c = (di < s3_causal_n) and (f"L{l_id}" in interventions)
                        _eval_sub("unemb", sb["unemb"], do_c)
                        _eval_sub("ridge", sb["ridge"], do_c)
                        for r in sb["ranks"]:
                            _eval_sub(f"act_r{r}", sb["act_full"][:, :r], do_c)
                            _eval_sub(f"grad_r{r}", sb["grad_full"][:, :r], do_c)
                            _eval_sub(f"rand_r{r}", sb["rand_full"][:, :r], do_c)

                # --- AXIS C: Causal Mediation at med_layer (~72% depth) + full_sequence ceiling ---
                if di < n_med:
                    d_tok = tokenizer(row["donor_prompt"], return_tensors="pt")["input_ids"].to(device)
                    ir_tok = tokenizer(row["irrel_prompt"], return_tensors="pt")["input_ids"].to(device)
                    wd_row = dev_rows[(di + 1) % args.dev]
                    wd_tok = tokenizer(wd_row["donor_prompt"], return_tensors="pt")["input_ids"].to(device)
                    d_ans = row["donor_answer_idx"]
                    with torch.no_grad():
                        d_log, d_st, _ = trace_model(model, d_tok, [med_layer], cand_ids, scope="none")
                        ir_log, ir_st, _ = trace_model(model, ir_tok, [med_layer], cand_ids, scope="none")
                        _, wd_st, _ = trace_model(model, wd_tok, [med_layer], cand_ids, scope="none")
                        h_rec = states[med_idx][0, -1].float()
                        h_don = d_st[0][0, -1].float()
                        h_ir = ir_st[0][0, -1].float()
                        h_wd = wd_st[0][0, -1].float()
                        delta_d = h_don - h_rec
                        delta_ir = h_ir - h_rec
                        delta_wd = h_wd - h_rec
                        m_item = {
                            "clean_rec_ok": clean_ok,
                            "clean_don_ok": int(d_log.argmax(-1).item() == d_ans),
                            "clean_ir_ok": int(ir_log.argmax(-1).item() == ans),
                            "arms": {},
                        }
                        for nm, Q in med_bases.items():
                            p_d = Q @ (Q.T @ delta_d)
                            p_ir = Q @ (Q.T @ delta_ir)
                            p_wd = Q @ (Q.T @ delta_wd)
                            yp_d, _, _ = trace_model(model, x, [med_layer], cand_ids, scope="none", shift=(med_layer, p_d))
                            yp_ir, _, _ = trace_model(model, x, [med_layer], cand_ids, scope="none", shift=(med_layer, p_ir))
                            yp_wd, _, _ = trace_model(model, x, [med_layer], cand_ids, scope="none", shift=(med_layer, p_wd))
                            m_item["arms"][nm] = {
                                "donor_flip": int(yp_d.argmax(-1).item() == d_ans),
                                "donor_margin_shift": float((yp_d[0, d_ans] - yp_d[0, ans]) - (clean_c[0, d_ans] - clean_c[0, ans])),
                                "irrel_offtarget": int(yp_ir.argmax(-1).item() != ans) if clean_ok else 0,
                                "wrong_donor_flip_to_intended": int(yp_wd.argmax(-1).item() == d_ans),
                            }
                        # Full last-token patch ceiling at med_layer
                        yp_fc, _, _ = trace_model(model, x, [med_layer], cand_ids, scope="none", shift=(med_layer, delta_d))
                        yp_fc_ir, _, _ = trace_model(model, x, [med_layer], cand_ids, scope="none", shift=(med_layer, delta_ir))
                        m_item["arms"]["full_last_token"] = {
                            "donor_flip": int(yp_fc.argmax(-1).item() == d_ans),
                            "donor_margin_shift": float((yp_fc[0, d_ans] - yp_fc[0, ans]) - (clean_c[0, d_ans] - clean_c[0, ans])),
                            "irrel_offtarget": int(yp_fc_ir.argmax(-1).item() != ans) if clean_ok else 0,
                        }
                        # Full all-token sequence patch ceiling (when donor/recipient have identical token length)
                        if d_st[0].shape == states[med_idx].shape:
                            delta_seq = (d_st[0].float() - states[med_idx].float())
                            yp_fs, _, _ = trace_model(model, x, [med_layer], cand_ids, scope="none", shift=(med_layer, delta_seq))
                            m_item["arms"]["full_sequence"] = {
                                "donor_flip": int(yp_fs.argmax(-1).item() == d_ans),
                                "donor_margin_shift": float((yp_fs[0, d_ans] - yp_fs[0, ans]) - (clean_c[0, d_ans] - clean_c[0, ans])),
                                "irrel_offtarget": 0,
                            }
                        else:
                            m_item["arms"]["full_sequence"] = {
                                "donor_flip": int(yp_fc.argmax(-1).item() == d_ans),
                                "donor_margin_shift": float((yp_fc[0, d_ans] - yp_fc[0, ans]) - (clean_c[0, d_ans] - clean_c[0, ans])),
                                "irrel_offtarget": 0,
                            }
                        med_records.append(m_item)

                rec = {
                    "root_id": row["root_id"], "seed": row["seed"],
                    "answer_idx": ans, "intermediate_idx": inter, "foil_idx": foil,
                    "clean_correct": clean_ok, "prior_correct": prior_ok, "clean_margin": clean_margin,
                    "readouts": readouts, "interventions": interventions,
                }
                dev_records.append(rec)
                cf.write(json.dumps(rec, allow_nan=False) + "\n")
                a_e = interventions[f"L{early_layer}"]
                ev = lambda nm: clean_ok * (1 - a_e[nm]["correct"])
                bf.write(json.dumps({
                    "case_id": row["root_id"], "root_id": row["root_id"],
                    "candidate_correct": ev("R"), "control_correct": ev("J"),
                }) + "\n")

        # Emit EvalMath pilot.json for primary R-vs-J AND secondary hybrid-vs-J at early_layer
        def _emit_pilot(path: Path, exp_id: str, cand_arm: str):
            entries = []
            for rec in dev_records:
                ae = rec["interventions"][f"L{early_layer}"]
                entries.append({
                    "unit_id": rec["root_id"],
                    "paired_effect": str((ae[cand_arm]["bounded_damage"] - ae["J"]["bounded_damage"]) / 2.0),
                    "sham_effects": [str((ae["sham0"]["bounded_damage"] - ae["sham1"]["bounded_damage"]) / 2.0)],
                })
            dump(path, {
                "schema_version": 1, "experiment_id": exp_id,
                "independent_unit": f"fresh synthetic {task} prompt root, conditional on frozen {args.model_label}",
                "alpha": "0.05", "scientific_min_effect": "0.05", "target_effect": "0.15",
                "measurement_resolution": "0.001", "sham_quantile": "0.95", "sham_confidence": "0.95",
                "planned_comparisons": len(tasks), "confirm_units_planned": 256,
                "pilot_from_development_only": True, "heldout_sealed": False, "units_independent": True,
                "pilot": entries,
            })
            return float(np.mean([float(e["paired_effect"]) for e in entries]))

        prim_rj = _emit_pilot(task_dir / "pilot.json", f"SCALE01-{args.model_label}-{task}-R-vs-J-L{early_layer}", "R")
        sec_hj = _emit_pilot(task_dir / "pilot_hybrid.json", f"SCALE01-{args.model_label}-{task}-hybrid-vs-J-L{early_layer}", "hybrid")
        dump(task_dir / "fsi_registration.json", {
            "schema_version": 1, "experiment_id": f"SCALE01-bin-{args.model_label}-{task}-L{early_layer}",
            "target_population": f"synthetic {task} roots on frozen {args.model_label}",
            "evaluation_mode": "sampled", "alpha": "0.05", "minimum_effect": "0.05",
            "planned_comparisons": len(tasks), "hypothesis_preregistered": True,
            "sealed_readout": False, "clusters_independent": True, "exchangeable_pair_labels": False,
        })

        # Aggregate Axis A, B, C, SCALE-02, SCALE-03 summaries
        def _agg_ro(subset):
            if not subset:
                return {}
            out_r = {}
            for nm in ("J", "R", "hybrid", "logit", "ridge", "R_shuf"):
                out_r[nm] = {
                    "answer_top1_by_site": [float(np.mean([r["readouts"][si][nm]["answer_top1"] for r in subset])) for si in range(n_sites)],
                    "intermediate_top1_by_site": [float(np.mean([r["readouts"][si][nm]["intermediate_top1"] for r in subset])) for si in range(n_sites)],
                    "answer_mean_rank_by_site": [float(np.mean([r["readouts"][si][nm]["answer_rank"] for r in subset])) for si in range(n_sites)],
                }
            return out_r

        cap_subset = [r for r in dev_records if r["clean_correct"] == 1]
        interv_agg = {}
        for l_id in (early_layer, mid_layer):
            lk = f"L{l_id}"
            if lk not in dev_records[0]["interventions"]:
                continue
            interv_agg[lk] = {
                nm: {
                    "mean_margin_damage": float(np.mean([r["interventions"][lk][nm]["margin_damage"] for r in dev_records])),
                    "mean_bounded_damage": float(np.mean([r["interventions"][lk][nm]["bounded_damage"] for r in dev_records])),
                    "perturbed_accuracy": float(np.mean([r["interventions"][lk][nm]["correct"] for r in dev_records])),
                    "clean_to_wrong_rate": float(np.mean([r["clean_correct"] * (1 - r["interventions"][lk][nm]["correct"]) for r in dev_records])),
                }
                for nm in ("J", "R", "hybrid", "logit", "ridge", "R_shuf", "ctx_vjp", "ctx_relp", "sham0", "sham1")
            }

        # Map geometry: cos(R,J), cos(hybrid,J), effective ranks, Frobenius norms
        def _eff_rank(mat: torch.Tensor) -> float:
            sv = torch.linalg.svdvals(mat.double())
            p = sv.square()
            p = p / p.sum().clamp_min(1e-30)
            return float(torch.exp(-(p * p.clamp_min(1e-30).log()).sum()))

        cos_rj, cos_hj, eff_j, eff_r = [], [], [], []
        for si in range(n_sites):
            uj = maps["J"][si] / maps["J"][si].norm(dim=-1, keepdim=True).clamp_min(1e-12)
            ur = maps["R"][si] / maps["R"][si].norm(dim=-1, keepdim=True).clamp_min(1e-12)
            uh = maps["hybrid"][si] / maps["hybrid"][si].norm(dim=-1, keepdim=True).clamp_min(1e-12)
            cos_rj.append(float((uj * ur).sum(dim=-1).mean()))
            cos_hj.append(float((uj * uh).sum(dim=-1).mean()))
            eff_j.append(_eff_rank(maps["J"][si]))
            eff_r.append(_eff_rank(maps["R"][si]))

        # Aggregate Axis C mediation
        med_agg = {}
        if med_records:
            med_agg["n_pairs"] = len(med_records)
            med_agg["clean_rec_acc"] = float(np.mean([m["clean_rec_ok"] for m in med_records]))
            med_agg["clean_don_acc"] = float(np.mean([m["clean_don_ok"] for m in med_records]))
            med_agg["med_layer"] = med_layer
            med_agg["arms"] = {}
            for nm in list(med_bases.keys()) + ["full_last_token", "full_sequence"]:
                med_agg["arms"][nm] = {
                    "donor_flip_rate": float(np.mean([m["arms"][nm]["donor_flip"] for m in med_records])),
                    "mean_donor_margin_shift": float(np.mean([m["arms"][nm]["donor_margin_shift"] for m in med_records])),
                    "irrel_offtarget_rate": float(np.mean([m["arms"][nm]["irrel_offtarget"] for m in med_records])),
                }
                if "wrong_donor_flip_to_intended" in med_records[0]["arms"][nm]:
                    med_agg["arms"][nm]["wrong_donor_flip_rate"] = float(np.mean([m["arms"][nm]["wrong_donor_flip_to_intended"] for m in med_records]))

        # Aggregate SCALE-02
        scale02_summary = {}
        for K in sorted(scale02_eval.keys()):
            scale02_summary[str(K)] = {}
            for rn in ("act", "struct", "rand"):
                scale02_summary[str(K)][rn] = {
                    an: {
                        "mean_margin_damage": float(np.mean(scale02_eval[K][rn][an]["dmg"])) if scale02_eval[K][rn][an]["dmg"] else None,
                        "answer_top1": float(np.mean(scale02_eval[K][rn][an]["top1"])),
                        "within_cluster_coherence": scale02_banks[K][rn][an]["mean_within_coherence"],
                    }
                    for an in ("J", "R", "hybrid")
                }

        # Aggregate SCALE-03 + minimal explanatory dimension r_80 with bootstrap CI
        scale03_summary = {}
        for st in scale03_ret:
            scale03_summary[st] = {}
            for k, d_v in scale03_ret[st].items():
                scale03_summary[st][k] = {
                    "mean_norm_retained_J": float(np.mean(d_v["norm_J"])) if d_v["norm_J"] else None,
                    "mean_norm_retained_R": float(np.mean(d_v["norm_R"])) if d_v["norm_R"] else None,
                    "mean_causal_dmg_ratio": float(np.mean(d_v["dmg_ratio"])) if d_v["dmg_ratio"] else None,
                }
            # Bootstrap minimal rank r where grad_r retains >= 80% of norm_J
            ranks_avail = scale03_bases[st]["ranks"]
            rng_b = np.random.default_rng(20261230)
            boot_r80 = []
            n_pts = len(scale03_ret[st]["unemb"]["norm_J"])
            if n_pts > 0:
                for _ in range(200):
                    bidx = rng_b.integers(0, n_pts, size=n_pts)
                    found = ranks_avail[-1]
                    for r in ranks_avail:
                        vals = np.array(scale03_ret[st][f"grad_r{r}"]["norm_J"])[bidx]
                        if float(vals.mean()) >= 0.80:
                            found = r
                            break
                    boot_r80.append(found)
                scale03_summary[st]["min_grad_rank_80pct_norm_median"] = float(np.median(boot_r80))
                scale03_summary[st]["min_grad_rank_80pct_norm_ci95"] = [float(np.percentile(boot_r80, 2.5)), float(np.percentile(boot_r80, 97.5))]

        wall = time.perf_counter() - t0
        summary = {
            "model_label": args.model_label, "model_path": args.model_path,
            "architecture": arch_name, "quant_mode": args.quant, "n_quant_layers": n_quant_replaced,
            "dtype": args.dtype, "n_params": n_params, "n_layers": n_layers, "d_model": d_model,
            "site_layers": site_layers, "early_layer": early_layer, "mid_layer": mid_layer,
            "task": task, "n_candidates": n_cands, "candidates": cands,
            "n_fit": args.fit, "n_dev": args.dev,
            "forward_parity_exact": fwd_parity, "max_fwd_diff": max_fwd_diff,
            "clean_accuracy": float(np.mean([r["clean_correct"] for r in dev_records])),
            "prior_prompt_only_accuracy": float(np.mean([r["prior_correct"] for r in dev_records])),
            "chance_floor": 1.0 / n_cands,
            "n_clean_correct": len(cap_subset),
            "primary_pilot_mean_R_minus_J": prim_rj,
            "secondary_pilot_mean_hybrid_minus_J": sec_hj,
            "cos_R_J_by_site": cos_rj,
            "cos_hybrid_J_by_site": cos_hj,
            "effective_rank_J_by_site": eff_j,
            "effective_rank_R_by_site": eff_r,
            "fit_coherence_by_arm": coherence,
            "rms_grad_norm_by_arm": rms_norms,
            "map_frob_by_arm": {nm: [float(maps[nm][si].norm()) for si in range(n_sites)] for nm in ("J", "R", "hybrid")},
            "axis_a_readout_unconditional": _agg_ro(dev_records),
            "axis_a_readout_capability_conditioned": _agg_ro(cap_subset),
            "axis_b_interventions": interv_agg,
            "axis_c_mediation": med_agg,
            "scale02_conditional_lenses": scale02_summary,
            "scale03_subspaces": scale03_summary,
            "resources": {
                "load_seconds": round(load_sec, 3),
                "fit_seconds": round(fit_sec, 3),
                "total_seconds": round(wall, 3),
                "ms_per_dev_root": round(wall * 1000.0 / max(1, args.dev), 2),
                "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 3) if device.startswith("cuda") else 0.0,
                "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20, 3) if device.startswith("cuda") else 0.0,
                "nvidia_smi": nvidia_smi_mem_mib() if device.startswith("cuda") else {},
            },
        }
        dump(task_dir / "summary.json", summary)
        all_summaries[task] = summary
        print(
            f"[{args.model_label}/{task}] acc={summary['clean_accuracy']:.3f} prior={summary['prior_prompt_only_accuracy']:.3f} "
            f"R-J={prim_rj:+.4f} H-J={sec_hj:+.4f} cohJ0={coherence['J'][0]:.3f} "
            f"peak_res={summary['resources']['peak_reserved_mib']:.0f} MiB ({wall:.1f}s)",
            flush=True,
        )

    dump(out_dir / "model_summary.json", {"model_label": args.model_label, "quant_audit": quant_audit, "tasks": all_summaries})
    return all_summaries


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path", required=True)
    p.add_argument("--model-label", required=True)
    p.add_argument("--tasks", default="register_overwrite,boolean_two_write,multi_slot_binding,two_hop_factual,pointer_chase,context_routing")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dtype", choices=["fp32", "bf16"], default="bf16")
    p.add_argument("--quant", choices=["none", "int8_wo_gpu", "int8_wo_cpu"], default="none")
    p.add_argument("--quant-audit", action="store_true")
    p.add_argument("--fit", type=int, default=32)
    p.add_argument("--dev", type=int, default=64)
    p.add_argument("--med-roots", type=int, default=32)
    p.add_argument("--root-base", type=int, default=202612300000)
    p.add_argument("--run-scale02", action="store_true", default=True)
    p.add_argument("--no-scale02", dest="run_scale02", action="store_false")
    p.add_argument("--run-scale03", action="store_true", default=True)
    p.add_argument("--no-scale03", dest="run_scale03", action="store_false")
    p.add_argument("--fast-eval", action="store_true", help="Streamlined secondary arms for 3B-4B CPU-streamed models (full 64-root primary preserved)")
    p.add_argument("--out", required=True)
    run_dense_scale(p.parse_args())


if __name__ == "__main__":
    main()
