"""Phase D (LT-RLENS-01): Compact dense LM relevance transport & causal controls.

Supports locally cached Llama (SmolLM2-135M) and Qwen3 (Qwen3-0.6B) checkpoints
exclusively on RTX 3050 4 GB VRAM. Implements exact architecture-specific RelP
backward rules:
  - RMSNorm: detach inverse-RMS scale, preserve linear scaling + weight
  - SiLU: detach sigmoid(x) factor in x * sigmoid(x)
  - SwiGLU gate * up: exact half-product rule 0.5*(g*u.detach() + g.detach()*u)
  - Attention (including Qwen3 q_norm / k_norm): explicitly untouched
  - Forward values are bit-for-bit identical via ForwardAs autograd proxy

Uses candidate-token VJPs (never full-vocab Jacobians) and exact-answer synthetic
tasks (pointer_chase, register_overwrite, boolean_two_write) with zero external
model judges. Reports unconditional and capability-conditioned readouts,
shuffled-label and prompt-only floors, causal margin damage, and compute/VRAM cost.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager, nullcontext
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
from research_gym.scripts.rlens3050_eval_ext import nvidia_smi_mem_mib


def _relp_rmsnorm(m: nn.Module, orig_forward):
    eps = getattr(m, "variance_epsilon", getattr(m, "eps", 1e-6))

    def fwd(hidden_states: torch.Tensor) -> torch.Tensor:
        val = orig_forward(hidden_states)
        x_f = hidden_states.float()
        inv_rms = torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + eps).detach()
        proxy = (x_f * inv_rms).to(hidden_states.dtype) * m.weight
        return ForwardAs.apply(val.detach(), proxy)

    return fwd


def _relp_swiglu_mlp(mlp: nn.Module):
    def fwd(x: torch.Tensor) -> torch.Tensor:
        gate_pre = mlp.gate_proj(x)
        up = mlp.up_proj(x)
        gate_val = mlp.act_fn(gate_pre)
        sig = torch.sigmoid(gate_pre.float()).to(gate_pre.dtype).detach()
        gate_relp = ForwardAs.apply(gate_val.detach(), gate_pre * sig)
        prod_val = gate_val * up
        prod_proxy = 0.5 * (gate_relp * up.detach() + gate_relp.detach() * up)
        prod_relp = ForwardAs.apply(prod_val.detach(), prod_proxy)
        return mlp.down_proj(prod_relp)

    return fwd


@contextmanager
def dense_relevance_rules(model: nn.Module):
    """Patch RMSNorm (excluding self_attn q_norm/k_norm) and SwiGLU MLP with exact RelP rules."""
    with ExitStack() as stack:
        layers = model.model.layers
        for layer in layers:
            for attr in ("input_layernorm", "post_attention_layernorm"):
                norm_mod = getattr(layer, attr)
                stack.enter_context(patch.object(norm_mod, "forward", _relp_rmsnorm(norm_mod, norm_mod.forward)))
            mlp = layer.mlp
            stack.enter_context(patch.object(mlp, "forward", _relp_swiglu_mlp(mlp)))
        final_norm = model.model.norm
        stack.enter_context(patch.object(final_norm, "forward", _relp_rmsnorm(final_norm, final_norm.forward)))
        yield


def build_task_examples(task: str, seed_start: int, count: int) -> tuple[list[str], list[dict]]:
    """Generate deterministic exact-answer synthetic examples with 1-token candidates and zero collisions."""
    rng = random.Random(seed_start)
    seen: set[str] = set()

    if task == "pointer_chase":
        cands = [" A", " B", " C", " D", " E", " F"]
        syms = ["A", "B", "C", "D", "E", "F"]
        fewshot = (
            "Follow two arrows from the start letter.\n"
            "Map: A->C, B->E, C->D, D->F, E->A, F->B. Start: A. Two steps: D\n"
            "Map: A->F, B->A, C->E, D->B, E->C, F->D. Start: B. Two steps: F\n"
            "Map: A->D, B->C, C->A, D->E, E->F, F->B. Start: E. Two steps: B\n"
        )
        rows = []
        while len(rows) < count:
            perm = list(range(len(syms)))
            rng.shuffle(perm)
            start = rng.randrange(len(syms))
            h1 = perm[start]
            h2 = perm[h1]
            if h1 == start or h1 == h2 or h2 == start:
                continue
            order = list(range(len(syms)))
            rng.shuffle(order)
            m_str = ", ".join(f"{syms[s]}->{syms[perm[s]]}" for s in order)
            rid = hashlib.sha256(f"{task}|{m_str}|{start}".encode()).hexdigest()
            if rid in seen:
                continue
            seen.add(rid)
            idx = len(rows)
            prompt = f"{fewshot}Map: {m_str}. Start: {syms[start]}. Two steps:"
            rows.append({
                "root_id": rid, "seed": seed_start + idx, "prompt": prompt,
                "answer_idx": h2, "intermediate_idx": h1, "start_idx": start,
                "answer_str": cands[h2], "intermediate_str": cands[h1],
            })
        return cands, rows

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
        rows = []
        while len(rows) < count:
            v_old, v_other, v_new = rng.sample(range(len(syms)), 3)
            target_reg, other_reg = rng.sample(regs, 2)
            order_flip = rng.randrange(2)
            if order_flip == 0:
                stmt = f"{target_reg} = {syms[v_old]}; {other_reg} = {syms[v_other]}; {target_reg} = {syms[v_new]}."
            else:
                stmt = f"{other_reg} = {syms[v_other]}; {target_reg} = {syms[v_old]}; {target_reg} = {syms[v_new]}."
            rid = hashlib.sha256(f"{task}|{stmt}|{target_reg}".encode()).hexdigest()
            if rid in seen:
                continue
            seen.add(rid)
            idx = len(rows)
            prompt = f"{fewshot}{stmt} Value of {target_reg}:"
            rows.append({
                "root_id": rid, "seed": seed_start + idx, "prompt": prompt,
                "answer_idx": v_new, "intermediate_idx": v_old, "other_idx": v_other,
                "answer_str": cands[v_new], "intermediate_str": cands[v_old],
            })
        return cands, rows

    if task == "boolean_two_write":
        cands = [" True", " False"]
        names = ["True", "False"]
        fewshot = (
            "Compute the final Boolean value of the asked variable.\n"
            "X = True; Y = False; X = not Y. Final X: True\n"
            "X = False; Y = True; X = not Y. Final X: False\n"
            "X = True; Y = True; X = not Y. Final X: False\n"
            "X = False; Y = False; X = not Y. Final X: True\n"
        )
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
            op = rng.choice(["not_b", "eq_b", "and_ab", "or_ab"])
            x0 = rng.randrange(2)
            y0 = rng.randrange(2)
            b_x, b_y = (x0 == 0), (y0 == 0)
            if op == "not_b":
                expr = f"{va} = not {vb}"
                final_b = (not b_y)
            elif op == "eq_b":
                expr = f"{va} = {vb}"
                final_b = b_y
            elif op == "and_ab":
                expr = f"{va} = {va} and {vb}"
                final_b = (b_x and b_y)
            else:
                expr = f"{va} = {va} or {vb}"
                final_b = (b_x or b_y)
            ans_idx = 0 if final_b else 1
            stmt = f"{va} = {names[x0]}; {vb} = {names[y0]}; {expr}."
            rid = hashlib.sha256(f"{task}|{stmt}".encode()).hexdigest()
            if rid in seen:
                continue
            seen.add(rid)
            idx = len(rows)
            prompt = f"{fewshot}{stmt} Final {va}:"
            rows.append({
                "root_id": rid, "seed": seed_start + idx, "prompt": prompt,
                "answer_idx": ans_idx, "intermediate_idx": x0,
                "answer_str": cands[ans_idx], "intermediate_str": cands[x0],
            })
        return cands, rows

    raise ValueError(f"unknown task: {task}")


def trace_dense(
    model: nn.Module,
    input_ids: torch.Tensor,
    site_layers: list[int],
    cand_ids: torch.Tensor,
    relp: bool = False,
    grad: bool = False,
    shift: tuple[int, torch.Tensor] | None = None,
):
    """Run dense LM forward, capture residual states at `site_layers`, return candidate logits [B, C]."""
    captured: dict[int, torch.Tensor] = {}
    delivered: list[torch.Tensor] = []

    def make_hook(l_idx: int):
        def hook(_mod, _args, out):
            is_tup = isinstance(out, tuple)
            h = out[0] if is_tup else out
            if shift is not None and l_idx == shift[0]:
                y = h.clone()
                delta = shift[1].to(dtype=y.dtype, device=y.device)
                y[:, -1] = y[:, -1] + delta
                delivered.append((y[:, -1].float() - h[:, -1].float()).norm(dim=-1))
                h = y
            if grad:
                h.retain_grad()
            captured[l_idx] = h
            return (h,) + out[1:] if is_tup else h

        return hook

    handles = [model.model.layers[l].register_forward_hook(make_hook(l)) for l in site_layers]
    try:
        with dense_relevance_rules(model) if relp else nullcontext():
            if grad:
                # Attach requires_grad to input embeddings via hook on embed_tokens so intermediate tensors track grad
                emb_h = model.model.embed_tokens.register_forward_hook(
                    lambda _m, _a, out: out.requires_grad_(True) if not out.requires_grad else out
                )
                try:
                    out = model(input_ids=input_ids, use_cache=False)
                finally:
                    emb_h.remove()
            else:
                out = model(input_ids=input_ids, use_cache=False)
            logits_last = out.logits[:, -1, :].float()
            cand_logits = logits_last.index_select(-1, cand_ids)
    finally:
        for h in handles:
            h.remove()

    states = [captured[l] for l in site_layers]
    if len(states) != len(site_layers):
        raise RuntimeError("dense layer hook contract violated")
    return cand_logits, states, delivered


def fit_dense_maps(
    model: nn.Module,
    tok_inputs: list[torch.Tensor],
    site_layers: list[int],
    cand_ids: torch.Tensor,
    relp: bool,
    device: str,
):
    """Fit mean candidate-token VJP/RelP maps [n_sites, C, d] and median last-token norms."""
    n_sites = len(site_layers)
    n_cands = len(cand_ids)
    total = None
    norm_sq_sum = None
    norms_all = [[] for _ in range(n_sites)]

    for ids in tok_inputs:
        x = ids.to(device)
        cand_logits, states, _ = trace_dense(model, x, site_layers, cand_ids, relp=relp, grad=True)
        cols = []
        cols_sq = []
        for c in range(n_cands):
            grads = torch.autograd.grad(
                cand_logits[:, c].sum(), states, retain_graph=(c + 1 < n_cands)
            )
            g_last = torch.stack([g[0, -1].detach().double().cpu() for g in grads])  # [n_sites, d]
            cols.append(g_last)
            cols_sq.append(g_last.square().sum(dim=-1))  # [n_sites]
        a = torch.stack(cols, dim=1)  # [n_sites, C, d]
        a_sq = torch.stack(cols_sq, dim=1)  # [n_sites, C]
        total = a if total is None else total + a
        norm_sq_sum = a_sq if norm_sq_sum is None else norm_sq_sum + a_sq
        for s_idx, st in enumerate(states):
            norms_all[s_idx].append(float(st[0, -1].detach().float().norm().cpu()))
        del cand_logits, states, grads

    n_ex = len(tok_inputs)
    mean_map = (total / n_ex).float()
    coherence = ((total / n_ex).square().sum(dim=-1) / (norm_sq_sum / n_ex).clamp_min(1e-30)).mean(dim=-1).float().tolist()
    median_norms = torch.tensor([float(np.median(ns)) for ns in norms_all], dtype=torch.float32)
    return mean_map, median_norms, coherence


def run_dense_experiment(
    model_path: str,
    model_label: str,
    tasks: list[str],
    out_dir: Path,
    device: str = "cuda:0",
    dtype_name: str = "fp32",
    fit_n: int = 32,
    dev_n: int = 64,
    root_base: int = 202612130000,
    use_grad_ckpt: bool = False,
) -> dict:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(2)
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    t_load0 = time.perf_counter()
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[dtype_name]
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=dtype)
    if use_grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.to(device).eval().requires_grad_(False)
    load_sec = time.perf_counter() - t_load0

    n_layers = int(model.config.num_hidden_layers)
    d_model = int(model.config.hidden_size)
    n_params = sum(p.numel() for p in model.parameters())
    # 6 evenly spaced layers from early (~10%) to late (~93%)
    site_layers = sorted(set(int(round(f * (n_layers - 1))) for f in (0.07, 0.25, 0.43, 0.61, 0.79, 0.93)))
    early_site_idx = 0
    mid_site_idx = len(site_layers) // 2

    out_dir.mkdir(parents=True, exist_ok=True)
    all_task_results = {}

    for t_idx, task in enumerate(tasks):
        t0 = time.perf_counter()
        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()

        cands, all_rows = build_task_examples(task, root_base + t_idx * 100_000, fit_n + dev_n)
        fit_rows = all_rows[:fit_n]
        dev_rows = all_rows[fit_n:]
        assert len({r["root_id"] for r in all_rows}) == fit_n + dev_n, "fit/dev prompt collision!"

        # Verify 100% single-token candidate coverage
        cand_id_lists = [tokenizer.encode(c, add_special_tokens=False) for c in cands]
        assert all(len(ids) == 1 for ids in cand_id_lists), f"multi-token candidate in {task}: {cand_id_lists}"
        cand_ids = torch.tensor([ids[0] for ids in cand_id_lists], dtype=torch.long, device=device)

        fit_toks = [tokenizer(r["prompt"], return_tensors="pt")["input_ids"] for r in fit_rows]
        dev_toks = [tokenizer(r["prompt"], return_tensors="pt")["input_ids"] for r in dev_rows]

        # Bitwise forward parity verification (native vs J vs R)
        with torch.no_grad():
            x0 = fit_toks[0].to(device)
            nat_logits = model(input_ids=x0, use_cache=False).logits[:, -1, :].float().index_select(-1, cand_ids)
            j_logits, j_st, _ = trace_dense(model, x0, site_layers, cand_ids, relp=False)
            r_logits, r_st, _ = trace_dense(model, x0, site_layers, cand_ids, relp=True)
            fwd_parity = (
                torch.equal(nat_logits, j_logits)
                and torch.equal(j_logits, r_logits)
                and all(torch.equal(a, b) for a, b in zip(j_st, r_st))
            )
            max_fwd_diff = float((nat_logits - r_logits).abs().max())
            assert fwd_parity, f"dense forward parity failed on {model_label}/{task}: diff={max_fwd_diff}"

        # Fit J and R candidate-token maps
        t_fit0 = time.perf_counter()
        j_map, j_norms, j_coh = fit_dense_maps(model, fit_toks, site_layers, cand_ids, relp=False, device=device)
        r_map, r_norms, r_coh = fit_dense_maps(model, fit_toks, site_layers, cand_ids, relp=True, device=device)
        fit_sec = time.perf_counter() - t_fit0
        assert torch.allclose(j_norms, r_norms, atol=1e-5)
        assert torch.isfinite(j_map).all() and torch.isfinite(r_map).all()
        doses = 0.1 * j_norms

        # Shuffled-label control maps (deterministic permutation of candidate columns)
        perm_rng = torch.Generator().manual_seed(root_base + t_idx + 31415)
        shuf = torch.randperm(len(cands), generator=perm_rng)
        if torch.equal(shuf, torch.arange(len(cands))):
            shuf = torch.roll(shuf, 1)
        maps = {"J": j_map, "R": r_map, "R_shuf": r_map[:, shuf, :], "J_shuf": j_map[:, shuf, :]}

        # Native unembedding weights for candidate tokens
        lm_head_w = model.lm_head.weight.detach().index_select(0, cand_ids).float()  # [C, d]

        # Compute prior/prompt-only baseline accuracy (always predict most frequent argmax on fit bank)
        with torch.no_grad():
            fit_preds = []
            for x in fit_toks:
                cl, _, _ = trace_dense(model, x.to(device), site_layers, cand_ids, relp=False)
                fit_preds.append(int(cl.argmax(-1).item()))
        prior_class = int(np.bincount(fit_preds, minlength=len(cands)).argmax())

        # Score all dev roots
        t_eval0 = time.perf_counter()
        task_dir = out_dir / task
        task_dir.mkdir(parents=True, exist_ok=True)
        dev_records = []
        interv_sites = [early_site_idx, mid_site_idx]
        with (task_dir / "cases.jsonl").open("w", encoding="utf-8") as cf, (task_dir / "fsi_cases.jsonl").open("w", encoding="utf-8") as bf:
            for x_cpu, row in zip(dev_toks, dev_rows):
                x = x_cpu.to(device)
                with torch.no_grad():
                    clean_c, states, _ = trace_dense(model, x, site_layers, cand_ids, relp=False)
                ans = row["answer_idx"]
                inter = row["intermediate_idx"]
                g = torch.Generator().manual_seed(row["seed"] + 7777777)
                if len(cands) == 2:
                    foil = 1 - ans
                else:
                    foil = (ans + int(torch.randint(1, len(cands), (), generator=g))) % len(cands)
                m_fn = lambda y: float(y[0, ans] - y[0, foil])
                clean_margin = m_fn(clean_c)
                clean_ok = int(clean_c.argmax(-1).item() == ans)

                # Context-specific ordinary VJP at early & mid site
                yc, sc, _ = trace_dense(model, x, [site_layers[i] for i in interv_sites], cand_ids, relp=False, grad=True)
                g_ctx_list = torch.autograd.grad(yc[0, ans] - yc[0, foil], sc)
                ctx_vjp = {si: gc[0, -1].detach().float() for si, gc in zip(interv_sites, g_ctx_list)}
                del yc, sc, g_ctx_list

                rec = {
                    "root_id": row["root_id"],
                    "seed": row["seed"],
                    "seq_len": int(x.shape[1]),
                    "answer_idx": ans,
                    "intermediate_idx": inter,
                    "foil_idx": foil,
                    "clean_correct": clean_ok,
                    "prior_correct": int(prior_class == ans),
                    "clean_margin": clean_margin,
                    "readouts": [],
                    "interventions": {},
                }
                with torch.no_grad():
                    for s_idx, st in enumerate(states):
                        h = st[0, -1].float()
                        sc_dict = {nm: a[s_idx].to(h) @ h for nm, a in maps.items()}
                        # Native logit lens applies final RMSNorm before lm_head
                        h_normed = model.model.norm(st[:, -1:, :])[0, 0].float()
                        sc_dict["logit"] = lm_head_w @ h_normed
                        rec["readouts"].append({
                            nm: {
                                "answer_rank": rank(v, ans),
                                "intermediate_rank": rank(v, inter),
                                "answer_top1": int(rank(v, ans) == 1),
                                "intermediate_top1": int(rank(v, inter) == 1),
                            }
                            for nm, v in sc_dict.items()
                        })

                    for s_idx in interv_sites:
                        l_idx = site_layers[s_idx]
                        dose = float(doses[s_idx])
                        dirs = {
                            "J": (j_map[s_idx, ans] - j_map[s_idx, foil]).to(device),
                            "R": (r_map[s_idx, ans] - r_map[s_idx, foil]).to(device),
                            "R_shuf": (maps["R_shuf"][s_idx, ans] - maps["R_shuf"][s_idx, foil]).to(device),
                            "logit": (lm_head_w[ans] - lm_head_w[foil]).to(device),
                            "ctx_vjp": ctx_vjp[s_idx].to(device),
                            "sham0": torch.randn((d_model,), generator=g).to(device),
                            "sham1": torch.randn((d_model,), generator=g).to(device),
                        }
                        arm_res = {}
                        for nm, v in dirs.items():
                            vn = float(v.norm())
                            if not math.isfinite(vn) or vn < 1e-12:
                                arm_res[nm] = {"margin_damage": 0.0, "bounded_damage": 0.0, "correct": clean_ok, "delivered_norm": 0.0}
                                continue
                            y_p, _, deliv = trace_dense(model, x, [l_idx], cand_ids, relp=False, shift=(l_idx, -dose * v / vn))
                            dmg = clean_margin - m_fn(y_p)
                            arm_res[nm] = {
                                "margin_damage": dmg,
                                "bounded_damage": math.tanh(dmg / 2.0),
                                "correct": int(y_p.argmax(-1).item() == ans),
                                "delivered_norm": float(deliv[0].item()),
                            }
                        rec["interventions"][f"L{l_idx}"] = arm_res

                dev_records.append(rec)
                cf.write(json.dumps(rec, allow_nan=False) + "\n")
                a0 = rec["interventions"][f"L{site_layers[early_site_idx]}"]
                ev = lambda nm: rec["clean_correct"] * (1 - a0[nm]["correct"])
                bf.write(json.dumps({
                    "case_id": row["root_id"], "root_id": row["root_id"],
                    "candidate_correct": ev("R"), "control_correct": ev("J"),
                }) + "\n")

        eval_sec = time.perf_counter() - t_eval0
        total_sec = time.perf_counter() - t0

        # Emit EvalMath pilot.json + fsi_registration.json for early layer contrast
        early_key = f"L{site_layers[early_site_idx]}"
        pilot_entries = []
        for rec in dev_records:
            a0 = rec["interventions"][early_key]
            pilot_entries.append({
                "unit_id": rec["root_id"],
                "paired_effect": str((a0["R"]["bounded_damage"] - a0["J"]["bounded_damage"]) / 2.0),
                "sham_effects": [str((a0["sham0"]["bounded_damage"] - a0["sham1"]["bounded_damage"]) / 2.0)],
            })
        dump(task_dir / "pilot.json", {
            "schema_version": 1,
            "experiment_id": f"LT-RLENS-01-DENSE-{model_label}-{task}-{early_key}",
            "independent_unit": "fresh synthetic prompt root, conditional on frozen dense LM",
            "alpha": "0.05",
            "scientific_min_effect": "0.05",
            "target_effect": "0.15",
            "measurement_resolution": "0.001",
            "sham_quantile": "0.95",
            "sham_confidence": "0.95",
            "planned_comparisons": len(tasks),
            "confirm_units_planned": 256,
            "pilot_from_development_only": True,
            "heldout_sealed": False,
            "units_independent": True,
            "pilot": pilot_entries,
        })
        dump(task_dir / "fsi_registration.json", {
            "schema_version": 1,
            "experiment_id": f"LT-RLENS-01-DENSE-bin-{model_label}-{task}-{early_key}",
            "target_population": f"synthetic {task} roots on frozen {model_label}",
            "evaluation_mode": "sampled",
            "alpha": "0.05",
            "minimum_effect": "0.05",
            "planned_comparisons": len(tasks),
            "hypothesis_preregistered": True,
            "sealed_readout": False,
            "clusters_independent": True,
            "exchangeable_pair_labels": False,
        })

        # Aggregate unconditional AND capability-conditioned metrics
        mean_fn = lambda vs: float(sum(vs) / len(vs)) if vs else None
        ok_records = [r for r in dev_records if r["clean_correct"] == 1]

        def agg_readout(subset):
            res = {}
            for nm in ("J", "R", "logit", "R_shuf", "J_shuf"):
                res[nm] = {
                    "answer_top1_by_site": [mean_fn([r["readouts"][si][nm]["answer_top1"] for r in subset]) for si in range(len(site_layers))],
                    "intermediate_top1_by_site": [mean_fn([r["readouts"][si][nm]["intermediate_top1"] for r in subset]) for si in range(len(site_layers))],
                    "answer_mean_rank_by_site": [mean_fn([r["readouts"][si][nm]["answer_rank"] for r in subset]) for si in range(len(site_layers))],
                    "intermediate_mean_rank_by_site": [mean_fn([r["readouts"][si][nm]["intermediate_rank"] for r in subset]) for si in range(len(site_layers))],
                }
            return res

        interv_agg = {}
        for sk in (f"L{site_layers[i]}" for i in interv_sites):
            interv_agg[sk] = {}
            for nm in ("J", "R", "R_shuf", "logit", "ctx_vjp", "sham0", "sham1"):
                interv_agg[sk][nm] = {
                    "mean_margin_damage": mean_fn([r["interventions"][sk][nm]["margin_damage"] for r in dev_records]),
                    "mean_bounded_damage": mean_fn([r["interventions"][sk][nm]["bounded_damage"] for r in dev_records]),
                    "perturbed_accuracy": mean_fn([r["interventions"][sk][nm]["correct"] for r in dev_records]),
                    "clean_to_wrong_rate": mean_fn([r["clean_correct"] * (1 - r["interventions"][sk][nm]["correct"]) for r in dev_records]),
                }

        cos_rj = [
            float((r_map[si] / r_map[si].norm(dim=-1, keepdim=True).clamp_min(1e-12)
                   * (j_map[si] / j_map[si].norm(dim=-1, keepdim=True).clamp_min(1e-12))).sum(dim=-1).mean())
            for si in range(len(site_layers))
        ]

        task_summary = {
            "model_label": model_label,
            "model_path": model_path,
            "dtype": dtype_name,
            "n_params": n_params,
            "n_layers": n_layers,
            "d_model": d_model,
            "site_layers": site_layers,
            "task": task,
            "n_candidates": len(cands),
            "candidates": cands,
            "single_token_coverage": 1.0,
            "n_fit": fit_n,
            "n_dev": dev_n,
            "forward_parity_exact": fwd_parity,
            "clean_accuracy": mean_fn([r["clean_correct"] for r in dev_records]),
            "n_clean_correct": len(ok_records),
            "prior_prompt_only_accuracy": mean_fn([r["prior_correct"] for r in dev_records]),
            "chance_floor": 1.0 / len(cands),
            "primary_pilot_mean_R_minus_J": mean_fn([float(p["paired_effect"]) for p in pilot_entries]),
            "cos_R_J_by_site": cos_rj,
            "fit_coherence_J_by_site": j_coh,
            "fit_coherence_R_by_site": r_coh,
            "map_frob_J_by_site": [float(j_map[si].norm()) for si in range(len(site_layers))],
            "map_frob_R_by_site": [float(r_map[si].norm()) for si in range(len(site_layers))],
            "readout_unconditional": agg_readout(dev_records),
            "readout_capability_conditioned": agg_readout(ok_records) if ok_records else None,
            "interventions": interv_agg,
            "resources": {
                "load_seconds": round(load_sec, 3),
                "fit_seconds": round(fit_sec, 3),
                "eval_seconds": round(eval_sec, 3),
                "total_seconds": round(total_sec, 3),
                "ms_per_evaluated_root": round(total_sec * 1000.0 / max(1, dev_n), 2),
                "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 3) if device.startswith("cuda") else None,
                "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20, 3) if device.startswith("cuda") else None,
                "nvidia_smi": nvidia_smi_mem_mib(),
            },
        }
        dump(task_dir / "summary.json", task_summary)
        all_task_results[task] = task_summary
        print(f"[{model_label}/{task}] clean_acc={task_summary['clean_accuracy']:.3f} prior={task_summary['prior_prompt_only_accuracy']:.3f} R-J={task_summary['primary_pilot_mean_R_minus_J']:+.4f} peak_res={task_summary['resources']['peak_reserved_mib']} MiB ({total_sec:.1f}s)", flush=True)

    dump(out_dir / "dense_summary.json", all_task_results)
    return all_task_results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path", required=True)
    p.add_argument("--model-label", required=True)
    p.add_argument("--tasks", default="pointer_chase,register_overwrite,boolean_two_write")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dtype", choices=("fp32", "bf16"), default="fp32")
    p.add_argument("--fit", type=int, default=32)
    p.add_argument("--dev", type=int, default=64)
    p.add_argument("--root-base", type=int, default=202612130000)
    p.add_argument("--grad-ckpt", action="store_true")
    a = p.parse_args()
    run_dense_experiment(
        a.model_path, a.model_label, [t.strip() for t in a.tasks.split(",") if t.strip()],
        a.out, a.device, a.dtype, a.fit, a.dev, a.root_base, a.grad_ckpt,
    )


if __name__ == "__main__":
    main()
