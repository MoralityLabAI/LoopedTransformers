"""Phase E (LT-RLENS-01): Basil-1B (P2 C5^4 D7) recurrent coda relevance decomposition.

Evaluates locally cached `Rhine-AI/basil-1b` (`1,000,251,648` params, BF16 CUDA)
using the native upstream `basil_infer` backbone (`2-layer prelude`, `5-layer core`
looped 4x with `DiagonalWrite` prelude injection, `7-layer coda`, centered
`LayerNorm` + `GELU(approximate='tanh')` + `adaLN`).

Compares all five Phase E arms under matched deterministic `s_0` noise and
candidate-token VJPs:
  1. Terminal J-lens (`terminal_J`: ordinary VJP through core + coda)
  2. Terminal R-lens (`terminal_R`: RelP in core + coda + final norm)
  3. Core-only relevance (`core_only_R`: RelP in layers 2..6 only; ordinary VJP in coda 7..13 + final norm)
  4. Coda-only relevance (`coda_only_R`: ordinary VJP in core 2..6; RelP in coda 7..13 + final norm)
  5. Next-recurrence lens (`next_rec_J`, `next_rec_R`: 1-loop-ahead readout target + local-to-terminal composition)

Also runs an explicit quantized-gradient verification arm (weight-only per-row
INT8 vs native BF16) and records blocked architectures (`Inkling-2-Mini`, etc.).
No model weights or raw generated text traces are committed.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time
from unittest.mock import patch

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from research_gym.scripts.rlens3050 import ForwardAs, dump, rank
from research_gym.scripts.rlens3050_eval_ext import nvidia_smi_mem_mib

BASIL_SRC = Path(r"C:\Users\patri\.gemini\antigravity\scratch\basil\src")
DEFAULT_BASIL_SNAPSHOT = Path(
    r"D:\Research_Engine\hf_cache\hub\models--Rhine-AI--basil-1b\snapshots\4a6f256d268118832c62fa6e27aa2df9c3d3bd75"
)


def _import_basil():
    """Import pure-PyTorch basil_infer submodules without triggering Triton batched_engine in __init__."""
    import importlib.util
    import types

    pkg_dir = BASIL_SRC / "basil_infer"
    if "basil_infer" not in sys.modules:
        pkg = types.ModuleType("basil_infer")
        pkg.__path__ = [str(pkg_dir)]
        sys.modules["basil_infer"] = pkg

    def _load(sub: str):
        fq = f"basil_infer.{sub}"
        if fq in sys.modules:
            return sys.modules[fq]
        spec = importlib.util.spec_from_file_location(fq, pkg_dir / f"{sub}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[fq] = mod
        spec.loader.exec_module(mod)
        return mod

    dit_mod = _load("dit")
    fmt_mod = _load("formatting")
    mdl_mod = _load("model")
    from safetensors.torch import load_file
    return mdl_mod.BasilConfig, mdl_mod.BasilInference, mdl_mod.BasilModel, mdl_mod.X0KVCache, fmt_mod.ChatTokenizer, load_file, dit_mod.DiTBackbone


def _relp_basil_ln(ln_mod: nn.Module):
    dim = ln_mod.dim

    def fwd(x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            val = F.layer_norm(x, [dim], ln_mod.weight.to(x.dtype))
            xf = x.float()
            z = xf - xf.mean(-1, keepdim=True)
            scale = (z.square().mean(-1, keepdim=True) + 1e-5).rsqrt().detach()
            proxy = (z * scale).to(x.dtype) * ln_mod.weight.to(x.dtype)
            return ForwardAs.apply(val.detach(), proxy)

    return fwd


def _relp_gelu_tanh(orig_forward):
    def fwd(x: torch.Tensor) -> torch.Tensor:
        val = orig_forward(x)
        xf = x.float()
        fac = 0.5 * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (xf + 0.044715 * xf.pow(3))))
        proxy = x * fac.to(x.dtype).detach()
        return ForwardAs.apply(val.detach(), proxy)

    return fwd


@contextmanager
def basil_relevance_rules(backbone: nn.Module, scope: str = "all"):
    """Apply centered LayerNorm + GELU(tanh) RelP rules to all/core_only/coda_only/none."""
    if scope == "none":
        yield
        return
    if scope not in ("all", "core_only", "coda_only"):
        raise ValueError(f"unsupported Basil scope: {scope}")

    loop_set = set(backbone.loop_layers or [])
    n_layers = len(backbone.layers)
    coda_set = set(range(max(loop_set) + 1, n_layers)) if loop_set else set()

    if scope == "all":
        target_layers = set(range(n_layers))
        patch_final = True
    elif scope == "core_only":
        target_layers = loop_set
        patch_final = False
    else:  # coda_only
        target_layers = coda_set
        patch_final = True

    with ExitStack() as stack:
        for idx in sorted(target_layers):
            blk = backbone.layers[str(idx)]
            stack.enter_context(patch.object(blk.norm1, "forward", _relp_basil_ln(blk.norm1)))
            stack.enter_context(patch.object(blk.norm2, "forward", _relp_basil_ln(blk.norm2)))
            gelu_mod = blk.mlp[1]
            stack.enter_context(patch.object(gelu_mod, "forward", _relp_gelu_tanh(gelu_mod.forward)))
        if patch_final:
            fn = backbone.norm.norm_final
            stack.enter_context(patch.object(fn, "forward", _relp_basil_ln(fn)))
        yield


def build_basil_tasks(task: str, seed_start: int, count: int) -> tuple[list[str], list[dict]]:
    """Build concise direct-answer tasks formatted for Basil no-think 1-block prediction with zero collisions."""
    rng = random.Random(seed_start)
    seen: set[str] = set()

    if task == "register_overwrite":
        cands = ["A", "B", "C", "D", "E", "F"]
        regs = ["R1", "R2", "R3", "R4"]
        rows = []
        while len(rows) < count:
            v_old, v_other, v_new = rng.sample(range(len(cands)), 3)
            t_reg, o_reg = rng.sample(regs, 2)
            order_flip = rng.randrange(2)
            if order_flip == 0:
                init_s = f"{t_reg}={cands[v_old]}, {o_reg}={cands[v_other]}"
            else:
                init_s = f"{o_reg}={cands[v_other]}, {t_reg}={cands[v_old]}"
            prompt = (
                f"Respond with only a single uppercase letter (A-F).\n"
                f"Initial: {init_s}. "
                f"Update: {t_reg}={cands[v_new]}. "
                f"What is the final value of {t_reg}?"
            )
            rid = hashlib.sha256(f"basil|{task}|{prompt}".encode()).hexdigest()
            if rid in seen:
                continue
            seen.add(rid)
            idx = len(rows)
            rows.append({
                "root_id": rid, "seed": seed_start + idx, "prompt": prompt,
                "answer_idx": v_new, "intermediate_idx": v_old,
            })
        return cands, rows

    if task == "boolean_two_write":
        cands = ["True", "False"]
        var_pairs = [
            ("P", "Q"), ("U", "V"), ("M", "N"), ("A", "B"), ("S", "T"), ("K", "L"),
            ("C", "D"), ("E", "F"), ("G", "H"), ("J", "W"), ("R", "Z"), ("Q", "P"),
            ("V", "U"), ("N", "M"), ("B", "A"), ("T", "S"), ("L", "K"), ("D", "C"),
            ("F", "E"), ("H", "G"), ("W", "J"), ("Z", "R"), ("X1", "Y1"), ("X2", "Y2"),
            ("P1", "Q1"), ("P2", "Q2"), ("A1", "B1"), ("A2", "B2"), ("M1", "N1"), ("U1", "V1"),
            ("S1", "T1"), ("K1", "L1"),
        ]
        rows = []
        while len(rows) < count:
            va, vb = rng.choice(var_pairs)
            x0 = rng.randrange(2)
            y0 = rng.randrange(2)
            bx, by = (x0 == 0), (y0 == 0)
            op = rng.choice(["not_b", "eq_b", "and", "or"])
            if op == "not_b":
                expr = f"{va} = not {vb}"
                ans_b = not by
            elif op == "eq_b":
                expr = f"{va} = {vb}"
                ans_b = by
            elif op == "and":
                expr = f"{va} = {va} and {vb}"
                ans_b = bx and by
            else:
                expr = f"{va} = {va} or {vb}"
                ans_b = bx or by
            ans_idx = 0 if ans_b else 1
            prompt = (
                f"Respond with only True or False.\n"
                f"Start: {va}={cands[x0]}, {vb}={cands[y0]}. Then set {expr}. "
                f"What is the final value of {va}?"
            )
            rid = hashlib.sha256(f"basil|{task}|{prompt}".encode()).hexdigest()
            if rid in seen:
                continue
            seen.add(rid)
            idx = len(rows)
            rows.append({
                "root_id": rid, "seed": seed_start + idx, "prompt": prompt,
                "answer_idx": ans_idx, "intermediate_idx": x0,
            })
        return cands, rows

    if task == "pointer_chase":
        cands = ["A", "B", "C", "D", "E", "F"]
        rows = []
        while len(rows) < count:
            perm = list(range(len(cands)))
            rng.shuffle(perm)
            start = rng.randrange(len(cands))
            h1 = perm[start]
            h2 = perm[h1]
            if h1 == start or h1 == h2 or h2 == start:
                continue
            order = list(range(len(cands)))
            rng.shuffle(order)
            m_str = ", ".join(f"{cands[s]}->{cands[perm[s]]}" for s in order)
            prompt = (
                f"Respond with only a single uppercase letter (A-F).\n"
                f"Follow two arrows: {m_str}. Start at {cands[start]}. "
                f"After 2 arrows, what letter do you reach?"
            )
            rid = hashlib.sha256(f"basil|{task}|{prompt}".encode()).hexdigest()
            if rid in seen:
                continue
            seen.add(rid)
            idx = len(rows)
            rows.append({
                "root_id": rid, "seed": seed_start + idx, "prompt": prompt,
                "answer_idx": h2, "intermediate_idx": h1,
            })
        return cands, rows

    raise ValueError(f"unknown basil task: {task}")


def prepare_basil_root(inf, X0KVCache, prompt: str, seed: int, device: str):
    """Build aligned no-think prefix KV cache and deterministic noisy target block."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    prompt_ids = inf.build_prompt(prompt, reserve=inf.block_size, think=False)
    p_len = len(prompt_ids)
    assert p_len % inf.block_size == 0, f"unaligned prompt length {p_len}"
    x0 = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    cache = X0KVCache()
    inf.extend_x0_cache(x0, p_len, cache)
    block_idx = p_len // inf.block_size
    g_xt = torch.Generator(device="cpu").manual_seed(seed + 424242)
    xt = torch.randint(2, inf.vocab_size, (1, inf.block_size), generator=g_xt).to(device)
    alpha_t = inf.noise.alpha_t(torch.tensor([[1.0]], device=device))
    return {
        "prompt_len": p_len,
        "block_idx": block_idx,
        "past_kvs": cache.past(),
        "xt": xt,
        "alpha_t": alpha_t,
        "noise_seed": seed + 999111,
    }


def trace_basil_block(
    inf,
    prepared: dict,
    cand_ids: torch.Tensor,
    scope: str = "none",
    grad: bool = False,
    shift: tuple[int, torch.Tensor] | None = None,
    n_loops: int | None = None,
):
    """Run one Basil noisy-block forward with deterministic s_0 noise, capturing all core boundary states."""
    backbone = inf.model.backbone
    loops = backbone.inference_loops if n_loops is None else n_loops
    last_core_idx = str(backbone.loop_layers[-1])
    core_states: list[torch.Tensor] = []
    delivered: list[torch.Tensor] = []

    def hook(_mod, _args, out):
        is_tup = isinstance(out, tuple)
        h = out[0] if is_tup else out
        if shift is not None and len(core_states) == shift[0]:
            y = h.clone()
            delta = shift[1].to(dtype=y.dtype, device=y.device)
            y[:, 0] = y[:, 0] + delta
            delivered.append((y[:, 0].float() - h[:, 0].float()).norm(dim=-1))
            h = y
        if grad:
            if not h.requires_grad:
                h.requires_grad_(True)
            h.retain_grad()
        core_states.append(h)
        return (h,) + out[1:] if is_tup else h

    xt = prepared["xt"]
    lo = prepared["block_idx"] * inf.block_size
    length = xt.shape[1]
    positions = torch.arange(lo, lo + length, device=inf.device).unsqueeze(0)
    sigma = -torch.log(prepared["alpha_t"].clamp(min=1e-12)).reshape(())

    # Deterministic s_0 noise across every arm and intervention!
    torch.manual_seed(prepared["noise_seed"])
    torch.cuda.manual_seed_all(prepared["noise_seed"])

    handle = backbone.layers[last_core_idx].register_forward_hook(hook)
    try:
        with basil_relevance_rules(backbone, scope=scope):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                hidden = backbone.tok_embeddings(xt)
                if grad:
                    hidden = hidden.detach().requires_grad_(True)
                cond = inf._cond_tokens(sigma, 1, length)
                out_normed = backbone(
                    hidden,
                    positions,
                    cond,
                    attn_mask=None,
                    cond_index=None,
                    past_kvs=prepared["past_kvs"],
                    collect_kvs=False,
                    return_latent=False,
                    n_loops=loops,
                )
                logits_full = backbone.output(out_normed[:, 0:1, :]).float()  # [1, 1, V]
                cand_logits = logits_full[:, 0, :].index_select(-1, cand_ids)  # [1, C]
    finally:
        handle.remove()

    if len(core_states) != loops or (shift is not None and len(delivered) != 1):
        raise RuntimeError(f"Basil core hook contract violated: got {len(core_states)} states for {loops} loops")
    return cand_logits, core_states, delivered, cond


class _Int8WOLinearFn(torch.autograd.Function):
    """Exact linear forward/backward with on-the-fly INT8 weight dequantization (zero saved w_deq VRAM)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, q_cpu: torch.Tensor, scale_cpu: torch.Tensor, bias: torch.Tensor | None):
        ctx.save_for_backward(q_cpu, scale_cpu)
        w_deq = q_cpu.to(device=x.device, dtype=x.dtype) * scale_cpu.to(device=x.device, dtype=x.dtype)
        return F.linear(x, w_deq, bias)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        q_cpu, scale_cpu = ctx.saved_tensors
        w_deq = q_cpu.to(device=grad_out.device, dtype=grad_out.dtype) * scale_cpu.to(device=grad_out.device, dtype=grad_out.dtype)
        return grad_out @ w_deq, None, None, None


def verify_quantized_gradients(inf, prepared: dict, cand_ids: torch.Tensor) -> dict:
    """Explicit quantized-gradient audit: compare weight-only per-row INT8 vs native BF16 gradients."""
    backbone = inf.model.backbone
    # Reference native BF16 gradients (J and R)
    y_j, st_j, _, _ = trace_basil_block(inf, prepared, cand_ids, scope="none", grad=True)
    gj_ref = torch.autograd.grad(y_j[0, 0] - y_j[0, 1], st_j[0])[0][0, 0].detach().float().cpu()
    del y_j, st_j
    y_r, st_r, _, _ = trace_basil_block(inf, prepared, cand_ids, scope="all", grad=True)
    gr_ref = torch.autograd.grad(y_r[0, 0] - y_r[0, 1], st_r[0])[0][0, 0].detach().float().cpu()
    del y_r, st_r
    torch.cuda.empty_cache()

    # Weight-only per-row symmetric INT8 eager-dequant wrapper keeping INT8 buffers on CPU (zero VRAM bloat)
    class Int8WOLinearForward:
        def __init__(self, lin: nn.Linear):
            w = lin.weight.detach().cpu().float()
            scale = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 127.0
            self.q_cpu = torch.round(w / scale).clamp(-127, 127).to(torch.int8)
            self.scale_cpu = scale.to(torch.bfloat16)
            self.bias = lin.bias

        def __call__(self, x: torch.Tensor) -> torch.Tensor:
            return _Int8WOLinearFn.apply(x, self.q_cpu, self.scale_cpu, self.bias)

    # Patch linear modules in core (layers 2..6) and coda (layers 7..13)
    with ExitStack() as stack:
        for idx in range(2, len(backbone.layers)):
            blk = backbone.layers[str(idx)]
            for lin in (blk.attn_qkv, blk.attn_out, blk.mlp[0], blk.mlp[2]):
                stack.enter_context(patch.object(lin, "forward", Int8WOLinearForward(lin)))
        yq_j, sq_j, _, _ = trace_basil_block(inf, prepared, cand_ids, scope="none", grad=True)
        gj_q = torch.autograd.grad(yq_j[0, 0] - yq_j[0, 1], sq_j[0])[0][0, 0].detach().float().cpu()
        del yq_j, sq_j
        yq_r, sq_r, _, _ = trace_basil_block(inf, prepared, cand_ids, scope="all", grad=True)
        gr_q = torch.autograd.grad(yq_r[0, 0] - yq_r[0, 1], sq_r[0])[0][0, 0].detach().float().cpu()
        with torch.no_grad():
            yq_j0, _, _, _ = trace_basil_block(inf, prepared, cand_ids, scope="none", grad=False)
            logit_diff_q = float((yq_j0.detach().cpu() - yq_r.detach().cpu()).abs().max())
        del yq_r, sq_r, yq_j0
    torch.cuda.empty_cache()

    # Also test a broken integer-round-activation STE-less op to prove hard-quantized activations fail gradients
    x_test = torch.randn(4, device=inf.device, requires_grad=True)
    y_int_broken = x_test.to(torch.int8).float().sum()
    broken_grad_exists = y_int_broken.requires_grad

    def cos_err(a, b):
        cos = float((a @ b) / (a.norm() * b.norm()).clamp_min(1e-12))
        rel = float((a - b).norm() / a.norm().clamp_min(1e-12))
        return {"cosine_vs_bf16": round(cos, 6), "rel_l2_err_vs_bf16": round(rel, 6),
                "finite": bool(torch.isfinite(b).all()), "norm": round(float(b.norm()), 6)}

    return {
        "int8_weight_only_eager_dequant": {
            "differentiable_wrt_hidden": True,
            "forward_parity_J_vs_R_max_diff": logit_diff_q,
            "J_grad_loop1": cos_err(gj_ref, gj_q),
            "R_grad_loop1": cos_err(gr_ref, gr_q),
            "bf16_J_norm": round(float(gj_ref.norm()), 6),
            "bf16_R_norm": round(float(gr_ref.norm()), 6),
        },
        "int8_activation_cast_without_ste": {
            "differentiable_wrt_hidden": bool(broken_grad_exists),
            "verdict": "BLOCKED_NON_DIFFERENTIABLE" if not broken_grad_exists else "UNEXPECTED",
        },
    }


def run_basil_experiment(
    snapshot_dir: Path,
    out_dir: Path,
    tasks: list[str],
    device: str = "cuda:0",
    fit_n: int = 24,
    dev_n: int = 64,
    root_base: int = 202612130000,
) -> dict:
    BasilConfig, BasilInference, BasilModel, X0KVCache, ChatTokenizer, load_file, _ = _import_basil()
    torch.set_num_threads(2)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    t_load0 = time.perf_counter()
    cfg = BasilConfig.from_json(snapshot_dir / "config.json")
    tok_path = snapshot_dir / "tokenizer" if (snapshot_dir / "tokenizer").exists() else snapshot_dir / "tokenizer.json"
    tokenizer = ChatTokenizer(tok_path, cfg.special_tokens)
    model = BasilModel(cfg)
    sd = load_file(str(snapshot_dir / "model.safetensors"))
    model.load_state_dict(sd, strict=True)
    model.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
    inf = BasilInference(model, tokenizer, device=device)
    load_sec = time.perf_counter() - t_load0

    backbone = model.backbone
    n_loops = backbone.inference_loops  # 4
    d_model = cfg.dim  # 2048
    out_dir.mkdir(parents=True, exist_ok=True)

    # Blocked architectures ledger
    blocked_ledger = {
        "ThinkingMachines/Inkling-2-Mini": {
            "status": "BLOCKED",
            "reason": "~10B (~20 GB GGUF) exceeds RTX 3050 4 GiB VRAM; API-only interface lacks native autograd gradients.",
        },
        "DataGoblin/Aleph-1B": {
            "status": "BLOCKED",
            "reason": "No locally resident qualified checkpoint (untrained 10M pilot only).",
        },
    }

    quant_audit = None
    all_results = {}
    scopes = ("none", "all", "core_only", "coda_only")
    scope_names = {"none": "terminal_J", "all": "terminal_R", "core_only": "core_only_R", "coda_only": "coda_only_R"}

    for t_idx, task in enumerate(tasks):
        t0 = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        cands, all_rows = build_basil_tasks(task, root_base + 700_000 + t_idx * 100_000, fit_n + dev_n)
        fit_rows = all_rows[:fit_n]
        dev_rows = all_rows[fit_n:]
        assert len({r["root_id"] for r in all_rows}) == fit_n + dev_n, "Basil fit/dev prompt collision!"

        cand_id_lists = [tokenizer.encode_text(c) for c in cands]
        assert all(len(ids) == 1 for ids in cand_id_lists), f"multi-token basil candidate: {cand_id_lists}"
        cand_ids = torch.tensor([ids[0] for ids in cand_id_lists], dtype=torch.long, device=device)
        n_cands = len(cands)
        head_w = backbone.output.weight.detach().index_select(0, cand_ids).float()  # [C, d]

        # Prepare roots (clean KV cache offloaded to CPU to keep RTX 3050 <= 3.3 GiB)
        def _move_prep(pr: dict, dst: str) -> dict:
            return {
                "prompt_len": pr["prompt_len"],
                "block_idx": pr["block_idx"],
                "past_kvs": [(k.to(dst, non_blocking=True), v.to(dst, non_blocking=True)) for k, v in pr["past_kvs"]],
                "xt": pr["xt"].to(dst, non_blocking=True),
                "alpha_t": pr["alpha_t"].to(dst, non_blocking=True),
                "noise_seed": pr["noise_seed"],
            }

        fit_prep_cpu = [_move_prep(prepare_basil_root(inf, X0KVCache, r["prompt"], r["seed"], device), "cpu") for r in fit_rows]
        torch.cuda.empty_cache()

        # 1. Bitwise forward parity check across all 4 scopes
        prep0 = _move_prep(fit_prep_cpu[0], device)
        with torch.no_grad():
            y_ref, s_ref, _, _ = trace_basil_block(inf, prep0, cand_ids, scope="none")
            parity_ok = True
            for sc in scopes[1:]:
                y_sc, s_sc, _, _ = trace_basil_block(inf, prep0, cand_ids, scope=sc)
                if not torch.equal(y_ref, y_sc) or not all(torch.equal(a, b) for a, b in zip(s_ref, s_sc)):
                    parity_ok = False
            assert parity_ok, "Basil forward parity failed across scopes!"

        # Run quantized-gradient verification once on first task
        if quant_audit is None:
            quant_audit = verify_quantized_gradients(inf, prep0, cand_ids)
            dump(out_dir / "quantized_gradient_audit.json", quant_audit)
        del prep0
        torch.cuda.empty_cache()

        # 2. Fit all 4 terminal scopes (terminal_J, terminal_R, core_only_R, coda_only_R)
        #    PLUS next-recurrence lens (next_rec_J, next_rec_R) AND local-to-terminal composition!
        maps: dict[str, torch.Tensor] = {}
        coherences: dict[str, list[float]] = {}
        norms_ref = None
        for sc in scopes:
            nm = scope_names[sc]
            total = None
            sq_sum = None
            norms_all = [[] for _ in range(n_loops)]
            for prep_c in fit_prep_cpu:
                prep = _move_prep(prep_c, device)
                y, states, _, _ = trace_basil_block(inf, prep, cand_ids, scope=sc, grad=True)
                cols, cols_sq = [], []
                for c in range(n_cands):
                    grads = torch.autograd.grad(y[:, c].sum(), states, retain_graph=(c + 1 < n_cands))
                    g_pos0 = torch.stack([g[0, 0].detach().double().cpu() for g in grads])
                    cols.append(g_pos0)
                    cols_sq.append(g_pos0.square().sum(dim=-1))
                a = torch.stack(cols, dim=1)
                a_sq = torch.stack(cols_sq, dim=1)
                total = a if total is None else total + a
                sq_sum = a_sq if sq_sum is None else sq_sum + a_sq
                for r_i, st in enumerate(states):
                    norms_all[r_i].append(float(st[0, 0].detach().float().norm().cpu()))
                del y, states, grads, prep
            maps[nm] = (total / len(fit_prep_cpu)).float()
            coherences[nm] = ((total / len(fit_prep_cpu)).square().sum(dim=-1) / (sq_sum / len(fit_prep_cpu)).clamp_min(1e-30)).mean(dim=-1).float().tolist()
            med = torch.tensor([float(np.median(ns)) for ns in norms_all], dtype=torch.float32)
            if norms_ref is None:
                norms_ref = med
            else:
                assert torch.allclose(norms_ref, med, atol=1e-4)

        # 3. Fit Next-Recurrence Lens (target = readout(norm(h^{(r+1)})) wrt h^{(r)}, r=0..n_loops-2)
        #    plus direct local-to-terminal composition test on a small probe subset (8 fit roots)!
        for sc_nr, nm_nr in (("none", "next_rec_J"), ("all", "next_rec_R")):
            total_nr = torch.zeros((n_loops, n_cands, d_model), dtype=torch.float64)
            for prep_c in fit_prep_cpu:
                prep = _move_prep(prep_c, device)
                _, states, _, cond = trace_basil_block(inf, prep, cand_ids, scope=sc_nr, grad=True)
                # For r in 0..n_loops-2, target = output(norm(states[r+1]))[:, 0, cand_ids] wrt states[r]
                # For final loop r = n_loops-1, target = output(norm(states[-1])) (no coda, direct head)
                with basil_relevance_rules(backbone, scope=sc_nr):
                    for r_i in range(n_loops - 1):
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            next_out = backbone.output(backbone.norm(states[r_i + 1][:, 0:1, :], F.silu(cond[:, 0:1, :]), None)).float()
                            next_c = next_out[:, 0, :].index_select(-1, cand_ids)
                        for c in range(n_cands):
                            g_r = torch.autograd.grad(next_c[:, c].sum(), states[r_i], retain_graph=True)[0]
                            total_nr[r_i, c] += g_r[0, 0].detach().double().cpu()
                    # Last loop: direct final norm + output (no coda)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        last_out = backbone.output(backbone.norm(states[-1][:, 0:1, :], F.silu(cond[:, 0:1, :]), None)).float()
                        last_c = last_out[:, 0, :].index_select(-1, cand_ids)
                    for c in range(n_cands):
                        g_last = torch.autograd.grad(last_c[:, c].sum(), states[-1], retain_graph=(c + 1 < n_cands))[0]
                        total_nr[-1, c] += g_last[0, 0].detach().double().cpu()
                del states, prep
            maps[nm_nr] = (total_nr / len(fit_prep_cpu)).float()

        # 4. Local-to-terminal composition check on first 8 fit roots:
        # Compare mean(direct terminal VJP at loop 1) vs product of mean local transition projections
        # Using candidate readout basis Q_cand [d, C] (orthonormalized head_w)
        q_cand, _ = torch.linalg.qr(head_w.double().cpu().T, mode="reduced")  # [d, C] on CPU
        q_cand_dev = q_cand.to(device=device, dtype=torch.bfloat16)
        comp_stats = {}
        for sc_c, lbl_c in (("none", "J"), ("all", "R")):
            # Compute local C x C transition matrices M_r = Q^T (d h_{r+1} / d h_r) Q and terminal coda map M_coda
            M_local_sum = [torch.zeros((n_cands, n_cands), dtype=torch.float64) for _ in range(n_loops - 1)]
            M_coda_sum = torch.zeros((n_cands, n_cands), dtype=torch.float64)
            prod_direct_sum = torch.zeros((n_cands, n_cands), dtype=torch.float64)
            direct_term_sum = torch.zeros((n_cands, n_cands), dtype=torch.float64)
            n_comp = min(8, len(fit_prep_cpu))
            for prep_c in fit_prep_cpu[:n_comp]:
                prep = _move_prep(prep_c, device)
                y, states, _, _ = trace_basil_block(inf, prep, cand_ids, scope=sc_c, grad=True)
                # Direct terminal projected onto Q_cand at loop 0: [C_out, C_in]
                dt_rows = []
                mc_rows = []
                for c in range(n_cands):
                    g0, gl = torch.autograd.grad(y[:, c].sum(), (states[0], states[-1]), retain_graph=True)
                    dt_rows.append((g0[0, 0].detach().double().cpu() @ q_cand))
                    mc_rows.append((gl[0, 0].detach().double().cpu() @ q_cand))
                dt_mat = torch.stack(dt_rows)  # [C, C]
                mc_mat = torch.stack(mc_rows)  # [C, C]
                direct_term_sum += dt_mat
                M_coda_sum += mc_mat
                # Local core steps r -> r+1 projected onto Q_cand
                step_mats = []
                for r_i in range(n_loops - 1):
                    proj_next = (states[r_i + 1][0, 0].to(torch.bfloat16) @ q_cand_dev).float()  # [C]
                    s_rows = []
                    for c in range(n_cands):
                        gr = torch.autograd.grad(proj_next[c], states[r_i], retain_graph=True)[0]
                        s_rows.append(gr[0, 0].detach().double().cpu() @ q_cand)
                    sm = torch.stack(s_rows)
                    M_local_sum[r_i] += sm
                    step_mats.append(sm)
                # Product of local projections for THIS root: M_coda @ M_{2->3} @ M_{1->2} @ M_{0->1}
                p_cur = mc_mat
                for sm in reversed(step_mats):
                    p_cur = p_cur @ sm
                prod_direct_sum += p_cur
                del y, states, prep
            mean_direct = direct_term_sum / n_comp
            mean_of_prods = prod_direct_sum / n_comp
            prod_of_means = M_coda_sum / n_comp
            for ms in reversed(M_local_sum):
                prod_of_means = prod_of_means @ (ms / n_comp)
            def mat_cos(A, B):
                return float((A * B).sum() / (A.norm() * B.norm()).clamp_min(1e-12))
            comp_stats[lbl_c] = {
                "cos_mean_of_prods_vs_prod_of_means": round(mat_cos(mean_of_prods, prod_of_means), 5),
                "cos_mean_of_prods_vs_direct_terminal": round(mat_cos(mean_of_prods, mean_direct), 5),
                "cos_prod_of_means_vs_direct_terminal": round(mat_cos(prod_of_means, mean_direct), 5),
                "norm_direct_terminal": round(float(mean_direct.norm()), 5),
                "norm_mean_of_prods": round(float(mean_of_prods.norm()), 5),
                "norm_prod_of_means": round(float(prod_of_means.norm()), 5),
            }

        # Free fit_prep_cpu KV caches before dev scoring
        del fit_prep_cpu
        torch.cuda.empty_cache()

        # 5. Score dev roots (64 independent roots) across ALL FIVE arms + logit + ctx_vjp + sham0/1
        doses = 0.1 * norms_ref
        task_dir = out_dir / task
        task_dir.mkdir(parents=True, exist_ok=True)
        dev_records = []
        interv_sites = [0, n_loops - 2]  # loop 1 and loop 3 (penultimate core exit)
        arm_order = ["terminal_J", "terminal_R", "core_only_R", "coda_only_R", "next_rec_J", "next_rec_R", "logit", "ctx_vjp", "sham0", "sham1"]

        with (task_dir / "cases.jsonl").open("w", encoding="utf-8") as cf, (task_dir / "fsi_cases.jsonl").open("w", encoding="utf-8") as bf:
            for row in dev_rows:
                prep = prepare_basil_root(inf, X0KVCache, row["prompt"], row["seed"], device)
                with torch.no_grad():
                    clean_c, states, _, cond = trace_basil_block(inf, prep, cand_ids, scope="none")
                ans = row["answer_idx"]
                inter = row["intermediate_idx"]
                g = torch.Generator().manual_seed(row["seed"] + 7777777)
                foil = (1 - ans) if n_cands == 2 else (ans + int(torch.randint(1, n_cands, (), generator=g))) % n_cands
                m_fn = lambda y: float(y[0, ans] - y[0, foil])
                clean_margin = m_fn(clean_c)
                clean_ok = int(clean_c.argmax(-1).item() == ans)

                # Context-specific ordinary VJP at interv_sites
                yc, sc_list, _, _ = trace_basil_block(inf, prep, cand_ids, scope="none", grad=True)
                g_ctx = torch.autograd.grad(yc[0, ans] - yc[0, foil], [sc_list[si] for si in interv_sites])
                ctx_vjp = {si: gc[0, 0].detach().float() for si, gc in zip(interv_sites, g_ctx)}
                del yc, sc_list, g_ctx

                rec = {
                    "root_id": row["root_id"], "seed": row["seed"],
                    "answer_idx": ans, "intermediate_idx": inter, "foil_idx": foil,
                    "clean_correct": clean_ok, "clean_margin": clean_margin,
                    "readouts": [], "interventions": {},
                }
                with torch.no_grad():
                    for r_i, st in enumerate(states):
                        h = st[0, 0].float()
                        sc_dict = {nm: a[r_i].to(h) @ h for nm, a in maps.items()}
                        # Native logit lens: apply FinalNorm + output head to core state
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            h_n = backbone.norm(st[:, 0:1, :], F.silu(cond[:, 0:1, :]), None)
                            sc_dict["logit"] = backbone.output(h_n)[0, 0].float().index_select(-1, cand_ids)
                        rec["readouts"].append({
                            nm: {
                                "answer_rank": rank(v, ans), "intermediate_rank": rank(v, inter),
                                "answer_top1": int(rank(v, ans) == 1), "intermediate_top1": int(rank(v, inter) == 1),
                            }
                            for nm, v in sc_dict.items()
                        })

                    for si in interv_sites:
                        dose = float(doses[si])
                        dirs = {nm: (a[si, ans] - a[si, foil]).to(device) for nm, a in maps.items()}
                        dirs["logit"] = (head_w[ans] - head_w[foil]).to(device)
                        dirs["ctx_vjp"] = ctx_vjp[si].to(device)
                        dirs["sham0"] = torch.randn((d_model,), generator=g).to(device)
                        dirs["sham1"] = torch.randn((d_model,), generator=g).to(device)
                        arm_res = {}
                        for nm in arm_order:
                            v = dirs[nm]
                            vn = float(v.norm())
                            if not math.isfinite(vn) or vn < 1e-12:
                                arm_res[nm] = {"margin_damage": 0.0, "bounded_damage": 0.0, "correct": clean_ok, "delivered_norm": 0.0}
                                continue
                            y_p, _, deliv, _ = trace_basil_block(inf, prep, cand_ids, scope="none", shift=(si, -dose * v / vn))
                            dmg = clean_margin - m_fn(y_p)
                            arm_res[nm] = {
                                "margin_damage": dmg,
                                "bounded_damage": math.tanh(dmg / 2.0),
                                "correct": int(y_p.argmax(-1).item() == ans),
                                "delivered_norm": float(deliv[0].item()),
                            }
                        rec["interventions"][f"r{si+1}"] = arm_res

                dev_records.append(rec)
                cf.write(json.dumps(rec, allow_nan=False) + "\n")
                a1 = rec["interventions"]["r1"]
                ev = lambda nm: rec["clean_correct"] * (1 - a1[nm]["correct"])
                bf.write(json.dumps({
                    "case_id": row["root_id"], "root_id": row["root_id"],
                    "candidate_correct": ev("terminal_R"), "control_correct": ev("terminal_J"),
                }) + "\n")
                del prep

        # Emit EvalMath pilot.json for Basil terminal_R vs terminal_J at loop 1
        pilot_entries = []
        for rec in dev_records:
            a1 = rec["interventions"]["r1"]
            pilot_entries.append({
                "unit_id": rec["root_id"],
                "paired_effect": str((a1["terminal_R"]["bounded_damage"] - a1["terminal_J"]["bounded_damage"]) / 2.0),
                "sham_effects": [str((a1["sham0"]["bounded_damage"] - a1["sham1"]["bounded_damage"]) / 2.0)],
            })
        dump(task_dir / "pilot.json", {
            "schema_version": 1,
            "experiment_id": f"LT-RLENS-01-BASIL-{task}-r1",
            "independent_unit": "fresh synthetic prompt root, conditional on frozen Basil-1B",
            "alpha": "0.05", "scientific_min_effect": "0.05", "target_effect": "0.15",
            "measurement_resolution": "0.001", "sham_quantile": "0.95", "sham_confidence": "0.95",
            "planned_comparisons": len(tasks), "confirm_units_planned": 256,
            "pilot_from_development_only": True, "heldout_sealed": False, "units_independent": True,
            "pilot": pilot_entries,
        })
        dump(task_dir / "fsi_registration.json", {
            "schema_version": 1, "experiment_id": f"LT-RLENS-01-BASIL-bin-{task}-r1",
            "target_population": f"synthetic {task} roots on frozen Basil-1B",
            "evaluation_mode": "sampled", "alpha": "0.05", "minimum_effect": "0.05",
            "planned_comparisons": len(tasks), "hypothesis_preregistered": True,
            "sealed_readout": False, "clusters_independent": True, "exchangeable_pair_labels": False,
        })

        mean_fn = lambda vs: float(sum(vs) / len(vs)) if vs else None
        readout_agg = {}
        for nm in list(maps.keys()) + ["logit"]:
            readout_agg[nm] = {
                "answer_top1_by_loop": [mean_fn([r["readouts"][ri][nm]["answer_top1"] for r in dev_records]) for ri in range(n_loops)],
                "intermediate_top1_by_loop": [mean_fn([r["readouts"][ri][nm]["intermediate_top1"] for r in dev_records]) for ri in range(n_loops)],
                "answer_mean_rank_by_loop": [mean_fn([r["readouts"][ri][nm]["answer_rank"] for r in dev_records]) for ri in range(n_loops)],
            }
        interv_agg = {}
        for rk in ("r1", f"r{n_loops-1}"):
            interv_agg[rk] = {
                nm: {
                    "mean_margin_damage": mean_fn([r["interventions"][rk][nm]["margin_damage"] for r in dev_records]),
                    "mean_bounded_damage": mean_fn([r["interventions"][rk][nm]["bounded_damage"] for r in dev_records]),
                    "perturbed_accuracy": mean_fn([r["interventions"][rk][nm]["correct"] for r in dev_records]),
                    "clean_to_wrong_rate": mean_fn([r["clean_correct"] * (1 - r["interventions"][rk][nm]["correct"]) for r in dev_records]),
                }
                for nm in arm_order
            }

        # Map cosine matrix across arms at loop 1 and loop 3
        arm_cos = {}
        for rk_idx in (0, n_loops - 2):
            cmat = {}
            for a_nm in maps:
                cmat[a_nm] = {}
                ua = maps[a_nm][rk_idx] / maps[a_nm][rk_idx].norm(dim=-1, keepdim=True).clamp_min(1e-12)
                for b_nm in maps:
                    ub = maps[b_nm][rk_idx] / maps[b_nm][rk_idx].norm(dim=-1, keepdim=True).clamp_min(1e-12)
                    cmat[a_nm][b_nm] = round(float((ua * ub).sum(dim=-1).mean()), 5)
            arm_cos[f"r{rk_idx+1}"] = cmat

        wall = time.perf_counter() - t0
        summary = {
            "model_id": "Rhine-AI/basil-1b",
            "revision": snapshot_dir.name,
            "architecture": "P2 C5^4 D7 (14 unique layers, 29 executed blocks/pass, dim=2048, centered LN + GELU-tanh + adaLN)",
            "precision": "bf16_cuda",
            "task": task,
            "n_candidates": n_cands,
            "n_fit": fit_n, "n_dev": dev_n,
            "forward_parity_exact": parity_ok,
            "clean_accuracy": mean_fn([r["clean_correct"] for r in dev_records]),
            "primary_pilot_mean_termR_minus_termJ": mean_fn([float(p["paired_effect"]) for p in pilot_entries]),
            "map_frob_by_arm_and_loop": {nm: [round(float(maps[nm][ri].norm()), 4) for ri in range(n_loops)] for nm in maps},
            "fit_coherence_by_arm": coherences,
            "arm_direction_cosine": arm_cos,
            "local_to_terminal_composition": comp_stats,
            "readout_summary": readout_agg,
            "intervention_summary": interv_agg,
            "resources": {
                "load_seconds": round(load_sec, 3),
                "wall_seconds": round(wall, 3),
                "ms_per_dev_root": round(wall * 1000.0 / max(1, dev_n), 2),
                "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 3),
                "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20, 3),
                "nvidia_smi": nvidia_smi_mem_mib(),
            },
        }
        dump(task_dir / "summary.json", summary)
        all_results[task] = summary
        print(f"[Basil-1B/{task}] clean_acc={summary['clean_accuracy']:.3f} termR-termJ={summary['primary_pilot_mean_termR_minus_termJ']:+.4f} peak_res={summary['resources']['peak_reserved_mib']} MiB ({wall:.1f}s)", flush=True)

    dump(out_dir / "basil_summary.json", {"tasks": all_results, "quantized_gradient_audit": quant_audit, "blocked_architectures": blocked_ledger})
    return all_results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot", type=Path, default=DEFAULT_BASIL_SNAPSHOT)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tasks", default="register_overwrite,boolean_two_write,pointer_chase")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--fit", type=int, default=24)
    p.add_argument("--dev", type=int, default=64)
    p.add_argument("--root-base", type=int, default=202612130000)
    a = p.parse_args()
    run_basil_experiment(a.snapshot, a.out, [t.strip() for t in a.tasks.split(",") if t.strip()], a.device, a.fit, a.dev, a.root_base)


if __name__ == "__main__":
    main()
