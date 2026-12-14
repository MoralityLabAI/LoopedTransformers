"""LT-RLENS-03 SCALE-04 & SCALE-03: Basil-1B / Basil-1B-TSD Coda vs Recurrent Core.

Applies LT-RLENS-02 parameterized partial LayerNorm/GELU restoration rules independently
to the tied recurrent core (layers 2..6, looped 4x) and the 7-layer untied coda
(layers 7..13 + final norm) of `Rhine-AI/basil-1b` and `Rhine-AI/basil-1b-tsd`:
  - `terminal_J`:      (core_a=1, core_b=1, coda_a=1, coda_b=1)
  - `terminal_R`:      (0, 0, 0, 0)
  - `coda_only_R`:     (1, 1, 0, 0)  -- Hybrid Transport HTL-01
  - `core_only_R`:     (0, 0, 1, 1)
  - `core_a25_codaR`:  (0.25, 0, 0, 0)
  - `core_a50_codaR`:  (0.50, 0, 0, 0)
  - `core_a75_codaR`:  (0.75, 0, 0, 0)
  - `next_rec_J` / `next_rec_R`: 1-loop-ahead readout target

Features:
  1. Separate development calibration split (`--calib 24`) to qualify tasks >= 0.90 clean acc.
  2. All three interpretability axes: semantic accessibility (answer & intermediate + ridge probe),
     local causal sensitivity (equal-dose at r1 and r3), and donor-specific causal mediation.
  3. SCALE-03 subspace projection across ranks {2,4,8,16,32,64} at r1 (core) vs r4 (pre-coda interface)
     testing whether the 7-layer coda induces a low-dimensional explanatory interface.
  4. Strict RTX 3050 4 GiB VRAM hygiene (CPU-offloaded KV caches, <= 2.4 GiB peak reserved).
  5. Zero Basil generated text traces stored or committed.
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

from research_gym.scripts.rlens3050 import ForwardAs, dump, rank
from research_gym.scripts.rlens3050_basil import (
    DEFAULT_BASIL_SNAPSHOT,
    _import_basil,
    prepare_basil_root,
)
from research_gym.scripts.rlens3050_eval_ext import nvidia_smi_mem_mib
from research_gym.scripts.rlens03_dense_scale import _orthonormal_basis_from_rows, fit_ridge_probe


BASIL_ARMS = {
    "terminal_J": (1.0, 1.0, 1.0, 1.0),
    "terminal_R": (0.0, 0.0, 0.0, 0.0),
    "coda_only_R": (1.0, 1.0, 0.0, 0.0),
    "core_only_R": (0.0, 0.0, 1.0, 1.0),
    "core_a25_codaR": (0.25, 0.0, 0.0, 0.0),
    "core_a50_codaR": (0.50, 0.0, 0.0, 0.0),
    "core_a75_codaR": (0.75, 0.0, 0.0, 0.0),
}


def _partial_basil_ln(ln_mod: nn.Module, alpha: float):
    dim = ln_mod.dim

    def fwd(x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            val = F.layer_norm(x, [dim], ln_mod.weight.to(x.dtype))
            xf = x.float()
            z = xf - xf.mean(-1, keepdim=True)
            s = (z.square().mean(-1, keepdim=True) + 1e-5).rsqrt()
            proxy = (z * (alpha * s + (1.0 - alpha) * s.detach())).to(x.dtype) * ln_mod.weight.to(x.dtype)
            return ForwardAs.apply(val.detach(), proxy)

    return fwd


def _partial_gelu_tanh(orig_forward, beta: float):
    def fwd(x: torch.Tensor) -> torch.Tensor:
        val = orig_forward(x)
        xf = x.float()
        fac = 0.5 * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (xf + 0.044715 * xf.pow(3))))
        proxy = beta * val + (1.0 - beta) * (x * fac.to(x.dtype).detach())
        return ForwardAs.apply(val.detach(), proxy)

    return fwd


@contextmanager
def basil_partial_rules(backbone: nn.Module, core_alpha: float, core_beta: float, coda_alpha: float, coda_beta: float):
    """Independently apply partial LN (alpha) and GELU-tanh (beta) rules to core vs coda."""
    if core_alpha == 1.0 and core_beta == 1.0 and coda_alpha == 1.0 and coda_beta == 1.0:
        yield
        return

    loop_set = set(backbone.loop_layers or [])
    n_layers = len(backbone.layers)
    coda_set = set(range(max(loop_set) + 1, n_layers)) if loop_set else set()

    with ExitStack() as stack:
        for idx in sorted(loop_set):
            blk = backbone.layers[str(idx)]
            if core_alpha != 1.0:
                stack.enter_context(patch.object(blk.norm1, "forward", _partial_basil_ln(blk.norm1, core_alpha)))
                stack.enter_context(patch.object(blk.norm2, "forward", _partial_basil_ln(blk.norm2, core_alpha)))
            if core_beta != 1.0:
                stack.enter_context(patch.object(blk.mlp[1], "forward", _partial_gelu_tanh(blk.mlp[1].forward, core_beta)))
        for idx in sorted(coda_set):
            blk = backbone.layers[str(idx)]
            if coda_alpha != 1.0:
                stack.enter_context(patch.object(blk.norm1, "forward", _partial_basil_ln(blk.norm1, coda_alpha)))
                stack.enter_context(patch.object(blk.norm2, "forward", _partial_basil_ln(blk.norm2, coda_alpha)))
            if coda_beta != 1.0:
                stack.enter_context(patch.object(blk.mlp[1], "forward", _partial_gelu_tanh(blk.mlp[1].forward, coda_beta)))
        if coda_alpha != 1.0:
            fn = backbone.norm.norm_final
            stack.enter_context(patch.object(fn, "forward", _partial_basil_ln(fn, coda_alpha)))
        yield


def trace_basil_partial(
    inf,
    prepared: dict,
    cand_ids: torch.Tensor,
    rule_tuple: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
    grad: bool = False,
    shift: tuple[int, torch.Tensor] | None = None,
):
    """Run one Basil noisy-block forward with deterministic s_0 noise and partial core/coda rules."""
    backbone = inf.model.backbone
    loops = backbone.inference_loops
    last_core_idx = str(backbone.loop_layers[-1])
    core_states: list[torch.Tensor] = []
    delivered: list[torch.Tensor] = []

    def hook(_mod, _args, out):
        is_tup = isinstance(out, tuple)
        h = out[0] if is_tup else out
        if shift is not None and len(core_states) == shift[0]:
            y = h.clone()
            delta = shift[1].to(dtype=y.dtype, device=y.device)
            if delta.ndim == 1:
                y[:, 0] = y[:, 0] + delta
                delivered.append((y[:, 0].float() - h[:, 0].float()).norm(dim=-1))
            else:
                y = y + delta
                delivered.append((y.float() - h.float()).flatten(1).norm(dim=-1))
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

    torch.manual_seed(prepared["noise_seed"])
    torch.cuda.manual_seed_all(prepared["noise_seed"])

    handle = backbone.layers[last_core_idx].register_forward_hook(hook)
    try:
        with basil_partial_rules(backbone, *rule_tuple):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                hidden = backbone.tok_embeddings(xt)
                if grad:
                    hidden = hidden.detach().requires_grad_(True)
                cond = inf._cond_tokens(sigma, 1, length)
                out_normed = backbone(
                    hidden, positions, cond,
                    attn_mask=None, cond_index=None,
                    past_kvs=prepared["past_kvs"],
                    collect_kvs=False, return_latent=False, n_loops=loops,
                )
                logits_full = backbone.output(out_normed[:, 0:1, :]).float()
                cand_logits = logits_full[:, 0, :].index_select(-1, cand_ids)
    finally:
        handle.remove()

    if len(core_states) != loops or (shift is not None and len(delivered) != 1):
        raise RuntimeError(f"Basil core hook contract violated: {len(core_states)} vs {loops}")
    return cand_logits, core_states, delivered, cond


def build_basil_calibrated_tasks(task: str, seed_start: int, count: int) -> tuple[list[str], str, list[dict]]:
    """Build collision-free few-shot tasks calibrated for Basil-1B direct 1-token answer prediction."""
    rng = random.Random(seed_start)
    seen: set[str] = set()

    if task == "register_overwrite_fs":
        cands = ["A", "B", "C", "D", "E", "F"]
        regs = ["R1", "R2", "R3", "R4"]
        fewshot = (
            "Respond with ONLY the single uppercase letter (A-F) of the final register value.\n"
            "Example 1: R1=B, R2=D; set R1=F -> R1 is F\n"
            "Example 2: R3=A, R4=C; set R3=E -> R3 is E\n"
            "Example 3: R2=F, R1=B; set R2=A -> R2 is A\n"
        )
        prior_p = f"{fewshot}Question: What is the final letter? Answer with one letter:"
        rows = []
        while len(rows) < count:
            v_old, v_other, v_new, v_alt, v_ir = rng.sample(range(6), 5)
            t_reg, o_reg = rng.sample(regs, 2)
            def _mk(vo, vot, vn):
                return f"{fewshot}Task: {t_reg}={cands[vo]}, {o_reg}={cands[vot]}; set {t_reg}={cands[vn]}. What is the final letter of {t_reg}?"
            prompt = _mk(v_old, v_other, v_new)
            rid = hashlib.sha256(f"basil04|{task}|{prompt}".encode()).hexdigest()
            if rid in seen:
                continue
            seen.add(rid)
            rows.append({
                "root_id": rid, "seed": seed_start + len(rows),
                "prompt": prompt,
                "donor_prompt": _mk(v_old, v_other, v_alt),
                "irrel_prompt": _mk(v_old, v_ir, v_new),
                "answer_idx": v_new, "donor_answer_idx": v_alt, "intermediate_idx": v_old,
            })
        return cands, prior_p, rows

    if task == "slot_echo_fs":
        # Direct 2-slot selection calibrated to reliably clear >= 0.90 clean capability on Basil-1B!
        cands = ["A", "B", "C", "D", "E", "F"]
        keys = ["K1", "K2", "K3", "K4"]
        fewshot = (
            "Output ONLY the single uppercase letter (A-F) assigned to the asked key.\n"
            "K1=B, K2=E. Key K1 -> B\n"
            "K3=D, K4=A. Key K4 -> A\n"
            "K1=F, K2=C. Key K2 -> C\n"
        )
        prior_p = f"{fewshot}Key K1 ->"
        rows = []
        while len(rows) < count:
            v1, v2, v_alt, v_ir = rng.sample(range(6), 4)
            k1, k2 = rng.sample(keys, 2)
            ask_first = rng.randrange(2)
            ask_k = k1 if ask_first == 0 else k2
            ans = v1 if ask_first == 0 else v2
            inter = v2 if ask_first == 0 else v1
            def _mk(a, b):
                return f"{fewshot}{k1}={cands[a]}, {k2}={cands[b]}. Output ONLY the letter for {ask_k}."
            prompt = _mk(v1, v2)
            rid = hashlib.sha256(f"basil04|{task}|{prompt}".encode()).hexdigest()
            if rid in seen:
                continue
            seen.add(rid)
            d_prompt = _mk(v_alt, v2) if ask_first == 0 else _mk(v1, v_alt)
            ir_prompt = _mk(v1, v_ir) if ask_first == 0 else _mk(v_ir, v2)
            rows.append({
                "root_id": rid, "seed": seed_start + len(rows),
                "prompt": prompt, "donor_prompt": d_prompt, "irrel_prompt": ir_prompt,
                "answer_idx": ans, "donor_answer_idx": v_alt, "intermediate_idx": inter,
            })
        return cands, prior_p, rows

    if task == "boolean_two_write_fs":
        cands = ["True", "False"]
        fewshot = (
            "Respond with ONLY True or False.\n"
            "Example 1: P=True, Q=False; set P = not Q -> True\n"
            "Example 2: P=False, Q=True; set P = not Q -> False\n"
            "Example 3: P=True, Q=True; set P = P and Q -> True\n"
            "Example 4: P=False, Q=False; set P = P or Q -> False\n"
        )
        prior_p = f"{fewshot}What is the final value?"
        var_pairs = [
            ("P", "Q"), ("U", "V"), ("M", "N"), ("A", "B"), ("S", "T"), ("K", "L"),
            ("C", "D"), ("E", "F"), ("G", "H"), ("J", "W"), ("R", "Z"), ("Q", "P"),
            ("V", "U"), ("N", "M"), ("B", "A"), ("T", "S"), ("L", "K"), ("D", "C"),
            ("F", "E"), ("H", "G"), ("W", "J"), ("Z", "R"), ("X1", "Y1"), ("X2", "Y2"),
            ("P1", "Q1"), ("P2", "Q2"), ("A1", "B1"), ("A2", "B2"), ("M1", "N1"), ("U1", "V1"),
        ]
        rows = []
        while len(rows) < count:
            va, vb = rng.choice(var_pairs)
            x0, y0 = rng.randrange(2), rng.randrange(2)
            op = rng.choice(["not_b", "eq_b"])
            ans = (1 - y0) if op == "not_b" else y0
            expr = f"{va} = not {vb}" if op == "not_b" else f"{va} = {vb}"
            def _mk(xi, yi):
                return f"{fewshot}Task: {va}={cands[xi]}, {vb}={cands[yi]}; set {expr}. What is the final value of {va}?"
            prompt = _mk(x0, y0)
            rid = hashlib.sha256(f"basil04|{task}|{prompt}".encode()).hexdigest()
            if rid in seen:
                continue
            seen.add(rid)
            rows.append({
                "root_id": rid, "seed": seed_start + len(rows),
                "prompt": prompt, "donor_prompt": _mk(x0, 1 - y0), "irrel_prompt": _mk(1 - x0, y0),
                "answer_idx": ans, "donor_answer_idx": 1 - ans, "intermediate_idx": x0,
            })
        return cands, prior_p, rows

    raise ValueError(f"unknown basil task: {task}")


def _move_prep(pr: dict, dst: str) -> dict:
    return {
        "prompt_len": pr["prompt_len"], "block_idx": pr["block_idx"],
        "past_kvs": [(k.to(dst, non_blocking=True), v.to(dst, non_blocking=True)) for k, v in pr["past_kvs"]],
        "xt": pr["xt"].to(dst, non_blocking=True),
        "alpha_t": pr["alpha_t"].to(dst, non_blocking=True),
        "noise_seed": pr["noise_seed"],
    }


def run_basil_scale04(args) -> dict:
    BasilConfig, BasilInference, BasilModel, X0KVCache, ChatTokenizer, load_file, _ = _import_basil()
    device = args.device
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    torch.cuda.reset_peak_memory_stats()

    snap = Path(args.snapshot)
    t_load0 = time.perf_counter()
    cfg = BasilConfig.from_json(snap / "config.json")
    model = BasilModel(cfg)
    sd = load_file(str(snap / "model.safetensors"), device="cpu")
    model.load_state_dict(sd, strict=True)
    del sd
    model.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
    tok_path = snap / "tokenizer" if (snap / "tokenizer").exists() else snap / "tokenizer.json"
    tokenizer = ChatTokenizer(tok_path, cfg.special_tokens)
    inf = BasilInference(model, tokenizer, device=device)
    load_sec = time.perf_counter() - t_load0

    backbone = inf.model.backbone
    n_loops = backbone.inference_loops
    d_model = cfg.dim
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]

    # Stage 1: Separate calibration bank (--calib roots) to measure clean accuracy & prompt prior
    calibration = {}
    for t_idx, task in enumerate(tasks):
        cands, prior_p, cal_rows = build_basil_calibrated_tasks(task, args.root_base + 50_000 + t_idx * 10_000, args.calib)
        cids = torch.tensor([tokenizer.encode_text(c)[0] for c in cands], dtype=torch.long, device=device)
        ok_cnt = 0
        with torch.no_grad():
            pr_prep = prepare_basil_root(inf, X0KVCache, prior_p, args.root_base + t_idx + 1, device)
            pr_y, _, _, _ = trace_basil_partial(inf, pr_prep, cids)
            prior_pred = int(pr_y.argmax(-1).item())
            del pr_prep
            pr_ok = 0
            for row in cal_rows:
                prep = prepare_basil_root(inf, X0KVCache, row["prompt"], row["seed"], device)
                y, _, _, _ = trace_basil_partial(inf, prep, cids)
                ok_cnt += int(y.argmax(-1).item() == row["answer_idx"])
                pr_ok += int(prior_pred == row["answer_idx"])
                del prep
        torch.cuda.empty_cache()
        acc = ok_cnt / len(cal_rows)
        calibration[task] = {
            "calib_n": len(cal_rows), "calib_clean_acc": acc,
            "calib_prior_acc": pr_ok / len(cal_rows), "capability_qualified_ge_0p90": acc >= 0.90,
        }
        print(f"[{args.model_label}/CALIB/{task}] acc={acc:.3f} prior={pr_ok/len(cal_rows):.3f} qualified={acc >= 0.90}", flush=True)
    dump(out_dir / "calibration.json", calibration)

    # Stage 2: Full SCALE-04 + SCALE-03 on fresh disjoint fit/dev splits
    all_tasks = {}
    for t_idx, task in enumerate(tasks):
        t0 = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        cands, _, all_rows = build_basil_calibrated_tasks(task, args.root_base + 700_000 + t_idx * 100_000, args.fit + args.dev)
        fit_rows = all_rows[:args.fit]
        dev_rows = all_rows[args.fit:]
        assert len({r["root_id"] for r in all_rows}) == args.fit + args.dev
        cids = torch.tensor([tokenizer.encode_text(c)[0] for c in cands], dtype=torch.long, device=device)
        n_cands = len(cands)
        head_w = backbone.output.weight.detach().index_select(0, cids).float().cpu()  # [C, d]

        fit_prep_cpu = [_move_prep(prepare_basil_root(inf, X0KVCache, r["prompt"], r["seed"], device), "cpu") for r in fit_rows]
        torch.cuda.empty_cache()

        # Bitwise forward parity check across ALL 7 BASIL_ARMS!
        prep0 = _move_prep(fit_prep_cpu[0], device)
        with torch.no_grad():
            y_ref, s_ref, _, _ = trace_basil_partial(inf, prep0, cids, BASIL_ARMS["terminal_J"])
            parity_ok = True
            for anm, rtup in BASIL_ARMS.items():
                if anm == "terminal_J":
                    continue
                y_a, s_a, _, _ = trace_basil_partial(inf, prep0, cids, rtup)
                if not torch.equal(y_ref, y_a) or not all(torch.equal(u, v) for u, v in zip(s_ref, s_a)):
                    parity_ok = False
            assert parity_ok, f"Basil partial rule forward parity failed on {args.model_label}/{task}!"
        del prep0
        torch.cuda.empty_cache()

        # Fit all 7 terminal/scoped/partial arms + record H_fit [N_fit, n_loops, d] and G_fit_r1/r4 for SCALE-03!
        maps: dict[str, torch.Tensor] = {}
        coherences: dict[str, list[float]] = {}
        H_fit = np.zeros((args.fit, n_loops, d_model), dtype=np.float32)
        G_fit_r1 = np.zeros((args.fit, n_cands, d_model), dtype=np.float32)
        G_fit_r4 = np.zeros((args.fit, n_cands, d_model), dtype=np.float32)
        norms_ref = None

        for anm, rtup in BASIL_ARMS.items():
            total = torch.zeros((n_loops, n_cands, d_model), dtype=torch.float64)
            sq_sum = torch.zeros((n_loops, n_cands), dtype=torch.float64)
            norms_all = [[] for _ in range(n_loops)]
            for fi, pr_c in enumerate(fit_prep_cpu):
                prep = _move_prep(pr_c, device)
                y, states, _, _ = trace_basil_partial(inf, prep, cids, rtup, grad=True)
                for c in range(n_cands):
                    gs = torch.autograd.grad(y[:, c].sum(), states, retain_graph=(c + 1 < n_cands))
                    g_pos0 = torch.stack([g[0, 0].detach().double().cpu() for g in gs])
                    total[:, c] += g_pos0
                    sq_sum[:, c] += g_pos0.square().sum(dim=-1)
                    if anm == "terminal_J":
                        G_fit_r1[fi, c] = g_pos0[0].float().numpy()
                        G_fit_r4[fi, c] = g_pos0[-1].float().numpy()
                for ri, st in enumerate(states):
                    vec = st[0, 0].detach().float().cpu()
                    norms_all[ri].append(float(vec.norm()))
                    if anm == "terminal_J":
                        H_fit[fi, ri] = vec.numpy()
                del y, states, gs, prep
            maps[anm] = (total / args.fit).float()
            coherences[anm] = ((total / args.fit).square().sum(dim=-1) / (sq_sum / args.fit).clamp_min(1e-30)).mean(dim=-1).float().tolist()
            med = torch.tensor([float(np.median(ns)) for ns in norms_all], dtype=torch.float32)
            if norms_ref is None:
                norms_ref = med
            else:
                assert torch.allclose(norms_ref, med, atol=1e-4)

        # Fit next_rec_J and next_rec_R
        for nm_nr, rtup_nr in (("next_rec_J", (1.0, 1.0, 1.0, 1.0)), ("next_rec_R", (0.0, 0.0, 0.0, 0.0))):
            total_nr = torch.zeros((n_loops, n_cands, d_model), dtype=torch.float64)
            for pr_c in fit_prep_cpu:
                prep = _move_prep(pr_c, device)
                _, states, _, cond = trace_basil_partial(inf, prep, cids, rtup_nr, grad=True)
                with basil_partial_rules(backbone, *rtup_nr):
                    for ri in range(n_loops - 1):
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            no = backbone.output(backbone.norm(states[ri + 1][:, 0:1, :], F.silu(cond[:, 0:1, :]), None)).float()
                            nc = no[:, 0, :].index_select(-1, cids)
                        for c in range(n_cands):
                            gr = torch.autograd.grad(nc[:, c].sum(), states[ri], retain_graph=True)[0]
                            total_nr[ri, c] += gr[0, 0].detach().double().cpu()
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        lo_out = backbone.output(backbone.norm(states[-1][:, 0:1, :], F.silu(cond[:, 0:1, :]), None)).float()
                        lc = lo_out[:, 0, :].index_select(-1, cids)
                    for c in range(n_cands):
                        gl = torch.autograd.grad(lc[:, c].sum(), states[-1], retain_graph=(c + 1 < n_cands))[0]
                        total_nr[-1, c] += gl[0, 0].detach().double().cpu()
                del states, prep
            maps[nm_nr] = (total_nr / args.fit).float()

        del fit_prep_cpu
        torch.cuda.empty_cache()

        # Fit supervised ridge probes on H_fit (answer + intermediate)
        y_fit_ans = np.array([r["answer_idx"] for r in fit_rows], dtype=np.int64)
        y_fit_int = np.array([r["intermediate_idx"] for r in fit_rows], dtype=np.int64)
        ridge_ans_W, ridge_ans_b, ridge_int_W, ridge_int_b = [], [], [], []
        for ri in range(n_loops):
            wa, ba = fit_ridge_probe(H_fit[:, ri, :], y_fit_ans, n_cands, lam=10.0)
            wi, bi = fit_ridge_probe(H_fit[:, ri, :], y_fit_int, n_cands, lam=10.0)
            ridge_ans_W.append(torch.from_numpy(wa)); ridge_ans_b.append(torch.from_numpy(ba))
            ridge_int_W.append(torch.from_numpy(wi)); ridge_int_b.append(torch.from_numpy(bi))
        maps["ridge"] = torch.stack(ridge_ans_W, dim=0)

        # SCALE-03 Subspace Bases at r1 (core entry exit) vs r4 (pre-coda interface)
        s3_ranks = [2, 4, 8, 16, 32, 64]
        Q_unemb = _orthonormal_basis_from_rows(head_w.numpy(), n_cands)
        s3_bases = {}
        for stag, ri, gsrc in (("r1_core", 0, G_fit_r1), ("r4_precoda", n_loops - 1, G_fit_r4)):
            rng_s = np.random.default_rng(args.root_base + ri * 557 + t_idx)
            q_rand, _ = np.linalg.qr(rng_s.normal(size=(d_model, max(s3_ranks))))
            s3_bases[stag] = {
                "unemb": Q_unemb,
                "ridge": _orthonormal_basis_from_rows(ridge_ans_W[ri].numpy(), n_cands),
                "act": _orthonormal_basis_from_rows(H_fit[:, ri, :], max(s3_ranks)),
                "grad": _orthonormal_basis_from_rows(gsrc.reshape(-1, d_model), max(s3_ranks)),
                "rand": q_rand.astype(np.float32),
            }
        s3_ret = {
            stag: {
                k: [] for k in (["unemb", "ridge"] + [f"{f}_r{r}" for f in ("act", "grad", "rand") for r in s3_ranks])
            }
            for stag in s3_bases
        }

        # Precompute rank-min(4, C) bases at r3 (loop 3) for donor mediation
        med_rank = min(4, n_cands)
        med_site = n_loops - 2
        med_bases = {
            nm: torch.from_numpy(_orthonormal_basis_from_rows(maps[nm][med_site].numpy(), med_rank)).to(device)
            for nm in ("terminal_J", "terminal_R", "coda_only_R", "core_a50_codaR", "ridge")
        }
        med_bases["logit"] = torch.from_numpy(_orthonormal_basis_from_rows(head_w.numpy(), med_rank)).to(device)
        rng_mb = np.random.default_rng(args.root_base + 4242 + t_idx)
        qm_sh, _ = np.linalg.qr(rng_mb.normal(size=(d_model, med_rank)))
        med_bases["sham0"] = torch.from_numpy(qm_sh.astype(np.float32)).to(device)

        # Evaluate dev roots (all 3 axes + SCALE-03)
        doses = 0.1 * norms_ref
        task_dir = out_dir / task
        task_dir.mkdir(parents=True, exist_ok=True)
        arm_order = list(BASIL_ARMS.keys()) + ["next_rec_J", "next_rec_R", "ridge", "logit", "ctx_vjp", "ctx_relp", "sham0", "sham1"]
        interv_sites = [0, n_loops - 2]
        dev_records = []
        med_records = []
        n_med = min(args.med_roots, args.dev)

        with (task_dir / "cases.jsonl").open("w", encoding="utf-8") as cf, (task_dir / "fsi_cases.jsonl").open("w", encoding="utf-8") as bf:
            for di, row in enumerate(dev_rows):
                prep = prepare_basil_root(inf, X0KVCache, row["prompt"], row["seed"], device)
                with torch.no_grad():
                    clean_c, states, _, cond = trace_basil_partial(inf, prep, cids, BASIL_ARMS["terminal_J"])
                ans = row["answer_idx"]
                inter = row["intermediate_idx"]
                g_rng = torch.Generator().manual_seed(row["seed"] + 7777777)
                foil = (1 - ans) if n_cands == 2 else (ans + int(torch.randint(1, n_cands, (), generator=g_rng))) % n_cands
                m_fn = lambda y: float(y[0, ans] - y[0, foil])
                clean_margin = m_fn(clean_c)
                clean_ok = int(clean_c.argmax(-1).item() == ans)

                # Context-specific J VJP at r1, r3, r4 (for Axis B and SCALE-03) and context-specific R at r1, r3
                yj, stj, _, _ = trace_basil_partial(inf, prep, cids, BASIL_ARMS["terminal_J"], grad=True)
                gj_all = torch.autograd.grad(yj[0, ans] - yj[0, foil], [stj[0], stj[n_loops - 2], stj[-1]])
                ctx_vjp = {0: gj_all[0][0, 0].detach().float(), n_loops - 2: gj_all[1][0, 0].detach().float(), n_loops - 1: gj_all[2][0, 0].detach().float()}
                del yj, stj, gj_all

                yr, str_l, _, _ = trace_basil_partial(inf, prep, cids, BASIL_ARMS["terminal_R"], grad=True)
                gr_all = torch.autograd.grad(yr[0, ans] - yr[0, foil], [str_l[0], str_l[n_loops - 2]])
                ctx_relp = {0: gr_all[0][0, 0].detach().float(), n_loops - 2: gr_all[1][0, 0].detach().float()}
                del yr, str_l, gr_all

                # SCALE-03 retention at r1_core and r4_precoda
                for stag, ri in (("r1_core", 0), ("r4_precoda", n_loops - 1)):
                    gv = ctx_vjp[ri].cpu().numpy()
                    gn = max(float(np.linalg.norm(gv)), 1e-12)
                    sb = s3_bases[stag]
                    s3_ret[stag]["unemb"].append(float(np.linalg.norm(sb["unemb"].T @ gv)) / gn)
                    s3_ret[stag]["ridge"].append(float(np.linalg.norm(sb["ridge"].T @ gv)) / gn)
                    for r in s3_ranks:
                        for f in ("act", "grad", "rand"):
                            s3_ret[stag][f"{f}_r{r}"].append(float(np.linalg.norm(sb[f][:, :r].T @ gv)) / gn)

                # Axis A: readouts across all loops
                readouts = []
                with torch.no_grad():
                    for ri, st in enumerate(states):
                        h = st[0, 0].float()
                        sc = {nm: maps[nm][ri].to(h) @ h for nm in maps if nm != "ridge"}
                        sc["ridge"] = ridge_ans_W[ri].to(h) @ h + ridge_ans_b[ri].to(h)
                        sc_int_ridge = ridge_int_W[ri].to(h) @ h + ridge_int_b[ri].to(h)
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            h_n = backbone.norm(st[:, 0:1, :], F.silu(cond[:, 0:1, :]), None)
                            sc["logit"] = backbone.output(h_n)[0, 0].float().index_select(-1, cids)
                        readouts.append({
                            nm: {
                                "answer_rank": rank(v, ans), "answer_top1": int(v.argmax().item() == ans),
                                "intermediate_rank": rank(sc_int_ridge, inter) if nm == "ridge" else rank(v, inter),
                                "intermediate_top1": int((sc_int_ridge if nm == "ridge" else v).argmax().item() == inter),
                            }
                            for nm, v in sc.items()
                        })

                # Axis B: interventions at r1 and r3
                interventions = {}
                with torch.no_grad():
                    for si in interv_sites:
                        dose = float(doses[si])
                        dirs = {nm: (maps[nm][si, ans] - maps[nm][si, foil]).to(device) for nm in maps}
                        dirs["logit"] = (head_w[ans] - head_w[foil]).to(device)
                        dirs["ctx_vjp"] = ctx_vjp[si]
                        dirs["ctx_relp"] = ctx_relp[si]
                        dirs["sham0"] = torch.randn(d_model, generator=torch.Generator().manual_seed(row["seed"] + si * 97 + 1)).to(device)
                        dirs["sham1"] = torch.randn(d_model, generator=torch.Generator().manual_seed(row["seed"] + si * 97 + 2)).to(device)
                        arm_res = {}
                        for nm in arm_order:
                            v = dirs[nm]
                            vn = float(v.norm())
                            if vn < 1e-12:
                                arm_res[nm] = {"margin_damage": 0.0, "bounded_damage": 0.0, "correct": clean_ok, "delivered_norm": 0.0}
                                continue
                            yp, _, deliv, _ = trace_basil_partial(inf, prep, cids, BASIL_ARMS["terminal_J"], shift=(si, -dose * v / vn))
                            dmg = clean_margin - m_fn(yp)
                            arm_res[nm] = {
                                "margin_damage": dmg, "bounded_damage": math.tanh(dmg / 2.0),
                                "correct": int(yp.argmax(-1).item() == ans), "delivered_norm": float(deliv[0].item()),
                            }
                        interventions[f"r{si+1}"] = arm_res

                # Axis C: Donor mediation at r3 (loop 3)
                if di < n_med:
                    d_prep = prepare_basil_root(inf, X0KVCache, row["donor_prompt"], row["seed"], device)
                    ir_prep = prepare_basil_root(inf, X0KVCache, row["irrel_prompt"], row["seed"], device)
                    d_ans = row["donor_answer_idx"]
                    with torch.no_grad():
                        d_log, d_st, _, _ = trace_basil_partial(inf, d_prep, cids, BASIL_ARMS["terminal_J"])
                        ir_log, ir_st, _, _ = trace_basil_partial(inf, ir_prep, cids, BASIL_ARMS["terminal_J"])
                        h_rec = states[med_site][0, 0].float()
                        h_don = d_st[med_site][0, 0].float()
                        h_ir = ir_st[med_site][0, 0].float()
                        delta_d = h_don - h_rec
                        delta_ir = h_ir - h_rec
                        m_item = {
                            "clean_rec_ok": clean_ok,
                            "clean_don_ok": int(d_log.argmax(-1).item() == d_ans),
                            "arms": {},
                        }
                        for nm, Q in med_bases.items():
                            yp_d, _, _, _ = trace_basil_partial(inf, prep, cids, BASIL_ARMS["terminal_J"], shift=(med_site, Q @ (Q.T @ delta_d)))
                            yp_ir, _, _, _ = trace_basil_partial(inf, prep, cids, BASIL_ARMS["terminal_J"], shift=(med_site, Q @ (Q.T @ delta_ir)))
                            m_item["arms"][nm] = {
                                "donor_flip": int(yp_d.argmax(-1).item() == d_ans),
                                "donor_margin_shift": float((yp_d[0, d_ans] - yp_d[0, ans]) - (clean_c[0, d_ans] - clean_c[0, ans])),
                                "irrel_offtarget": int(yp_ir.argmax(-1).item() != ans) if clean_ok else 0,
                            }
                        yp_p0, _, _, _ = trace_basil_partial(inf, prep, cids, BASIL_ARMS["terminal_J"], shift=(med_site, delta_d))
                        yp_blk, _, _, _ = trace_basil_partial(inf, prep, cids, BASIL_ARMS["terminal_J"], shift=(med_site, d_st[med_site].float() - states[med_site].float()))
                        m_item["arms"]["full_pos0"] = {
                            "donor_flip": int(yp_p0.argmax(-1).item() == d_ans),
                            "donor_margin_shift": float((yp_p0[0, d_ans] - yp_p0[0, ans]) - (clean_c[0, d_ans] - clean_c[0, ans])),
                        }
                        m_item["arms"]["full_block"] = {
                            "donor_flip": int(yp_blk.argmax(-1).item() == d_ans),
                            "donor_margin_shift": float((yp_blk[0, d_ans] - yp_blk[0, ans]) - (clean_c[0, d_ans] - clean_c[0, ans])),
                        }
                        med_records.append(m_item)
                    del d_prep, ir_prep

                rec = {
                    "root_id": row["root_id"], "seed": row["seed"],
                    "answer_idx": ans, "intermediate_idx": inter, "foil_idx": foil,
                    "clean_correct": clean_ok, "clean_margin": clean_margin,
                    "readouts": readouts, "interventions": interventions,
                }
                dev_records.append(rec)
                cf.write(json.dumps(rec, allow_nan=False) + "\n")
                a1 = interventions["r1"]
                ev = lambda nm: clean_ok * (1 - a1[nm]["correct"])
                bf.write(json.dumps({
                    "case_id": row["root_id"], "root_id": row["root_id"],
                    "candidate_correct": ev("coda_only_R"), "control_correct": ev("terminal_J"),
                }) + "\n")
                del prep

        # Emit EvalMath pilots: (1) primary HTL-01 coda_only_R vs terminal_J, (2) core_a50_codaR vs terminal_R
        def _emit_bp(fname: str, eid: str, ca: str, cb: str) -> float:
            entries = []
            for r in dev_records:
                a1 = r["interventions"]["r1"]
                entries.append({
                    "unit_id": r["root_id"],
                    "paired_effect": str((a1[ca]["bounded_damage"] - a1[cb]["bounded_damage"]) / 2.0),
                    "sham_effects": [str((a1["sham0"]["bounded_damage"] - a1["sham1"]["bounded_damage"]) / 2.0)],
                })
            dump(task_dir / fname, {
                "schema_version": 1, "experiment_id": eid,
                "independent_unit": f"fresh synthetic {task} prompt root, conditional on frozen {args.model_label}",
                "alpha": "0.05", "scientific_min_effect": "0.05", "target_effect": "0.15",
                "measurement_resolution": "0.001", "sham_quantile": "0.95", "sham_confidence": "0.95",
                "planned_comparisons": len(tasks), "confirm_units_planned": 256,
                "pilot_from_development_only": True, "heldout_sealed": False, "units_independent": True,
                "pilot": entries,
            })
            return float(np.mean([float(e["paired_effect"]) for e in entries]))

        prim_coda_vs_j = _emit_bp("pilot.json", f"SCALE04-{args.model_label}-{task}-codaR-vs-J-r1", "coda_only_R", "terminal_J")
        sec_a50_vs_r = _emit_bp("pilot_a50_vs_R.json", f"SCALE04-{args.model_label}-{task}-a50codaR-vs-R-r1", "core_a50_codaR", "terminal_R")
        dump(task_dir / "fsi_registration.json", {
            "schema_version": 1, "experiment_id": f"SCALE04-bin-{args.model_label}-{task}-codaR-vs-J-r1",
            "target_population": f"synthetic {task} roots on frozen {args.model_label}",
            "evaluation_mode": "sampled", "alpha": "0.05", "minimum_effect": "0.05",
            "planned_comparisons": len(tasks), "hypothesis_preregistered": True,
            "sealed_readout": False, "clusters_independent": True, "exchangeable_pair_labels": False,
        })

        # Summaries
        ro_agg = {
            nm: {
                "answer_top1_by_loop": [float(np.mean([r["readouts"][ri][nm]["answer_top1"] for r in dev_records])) for ri in range(n_loops)],
                "intermediate_top1_by_loop": [float(np.mean([r["readouts"][ri][nm]["intermediate_top1"] for r in dev_records])) for ri in range(n_loops)],
            }
            for nm in list(maps.keys()) + ["logit"]
        }
        iv_agg = {
            rk: {
                nm: {
                    "mean_margin_damage": float(np.mean([r["interventions"][rk][nm]["margin_damage"] for r in dev_records])),
                    "mean_bounded_damage": float(np.mean([r["interventions"][rk][nm]["bounded_damage"] for r in dev_records])),
                }
                for nm in arm_order
            }
            for rk in ("r1", f"r{n_loops-1}")
        }
        # Cosines vs terminal_J at r1
        uj0 = maps["terminal_J"][0] / maps["terminal_J"][0].norm(dim=-1, keepdim=True).clamp_min(1e-12)
        cos_vs_j_r1 = {}
        for nm in maps:
            u = maps[nm][0] / maps[nm][0].norm(dim=-1, keepdim=True).clamp_min(1e-12)
            cos_vs_j_r1[nm] = round(float((u * uj0).sum(dim=-1).mean()), 5)

        med_agg = {}
        if med_records:
            med_agg = {
                "n_pairs": len(med_records),
                "clean_rec_acc": float(np.mean([m["clean_rec_ok"] for m in med_records])),
                "clean_don_acc": float(np.mean([m["clean_don_ok"] for m in med_records])),
                "arms": {
                    nm: {
                        "donor_flip_rate": float(np.mean([m["arms"][nm]["donor_flip"] for m in med_records])),
                        "mean_donor_margin_shift": float(np.mean([m["arms"][nm]["donor_margin_shift"] for m in med_records])),
                        **({"irrel_offtarget_rate": float(np.mean([m["arms"][nm]["irrel_offtarget"] for m in med_records]))} if "irrel_offtarget" in med_records[0]["arms"][nm] else {}),
                    }
                    for nm in list(med_bases.keys()) + ["full_pos0", "full_block"]
                },
            }

        s3_agg = {stag: {k: float(np.mean(v)) for k, v in d_s.items()} for stag, d_s in s3_ret.items()}
        wall = time.perf_counter() - t0
        summary = {
            "model_label": args.model_label, "snapshot": str(snap),
            "architecture": f"P2 C5^4 D7 (dim={d_model}, block_size={cfg.block_size})",
            "task": task, "calibration": calibration[task],
            "n_fit": args.fit, "n_dev": args.dev, "forward_parity_exact": parity_ok,
            "clean_accuracy": float(np.mean([r["clean_correct"] for r in dev_records])),
            "primary_pilot_codaR_minus_J": prim_coda_vs_j,
            "secondary_pilot_a50codaR_minus_R": sec_a50_vs_r,
            "map_frob_by_arm_and_loop": {nm: [round(float(maps[nm][ri].norm()), 4) for ri in range(n_loops)] for nm in maps},
            "cos_vs_terminal_J_r1": cos_vs_j_r1,
            "fit_coherence_by_arm": coherences,
            "axis_a_readouts": ro_agg,
            "axis_b_interventions": iv_agg,
            "axis_c_mediation": med_agg,
            "scale03_basil_subspaces": s3_agg,
            "resources": {
                "load_seconds": round(load_sec, 3), "wall_seconds": round(wall, 3),
                "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 3),
                "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20, 3),
                "nvidia_smi": nvidia_smi_mem_mib(),
            },
        }
        dump(task_dir / "summary.json", summary)
        all_tasks[task] = summary
        print(
            f"[{args.model_label}/{task}] acc={summary['clean_accuracy']:.3f} codaR-J={prim_coda_vs_j:+.4f} "
            f"a50-R={sec_a50_vs_r:+.4f} peak={summary['resources']['peak_reserved_mib']:.0f} MiB ({wall:.1f}s)",
            flush=True,
        )

    dump(out_dir / "scale04_summary.json", {"model_label": args.model_label, "calibration": calibration, "tasks": all_tasks})
    del model, inf
    gc.collect()
    torch.cuda.empty_cache()
    return all_tasks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot", type=Path, default=DEFAULT_BASIL_SNAPSHOT)
    p.add_argument("--model-label", default="Basil-1B")
    p.add_argument("--tasks", default="slot_echo_fs,register_overwrite_fs,boolean_two_write_fs")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--calib", type=int, default=24)
    p.add_argument("--fit", type=int, default=24)
    p.add_argument("--dev", type=int, default=64)
    p.add_argument("--med-roots", type=int, default=24)
    p.add_argument("--root-base", type=int, default=202612350000)
    p.add_argument("--out", required=True)
    run_basil_scale04(p.parse_args())


if __name__ == "__main__":
    main()
