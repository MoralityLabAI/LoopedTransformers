"""Stage C: Dissect and causally ablate Voltron 1.2 Mini's 3.035B Conditional N-gram Memory."""

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from quantized_ngram import quantize_ngram_modules_int8
from stage_a_profile import fast_ngram_init, patch_lfm3_cache_kwarg
from stage_b_roster import VERIFIERS, build_roster


def compute_collision_stats(ngram_ids: torch.Tensor, heads_per_ngram: int = 8) -> dict:
    """ngram_ids: [B, L, 24] -> collision stats across orders 2, 3, 4."""
    # Within-sequence unique ratio across heads
    stats = {}
    for order_idx, order in enumerate((2, 3, 4)):
        sl = ngram_ids[..., order_idx * heads_per_ngram : (order_idx + 1) * heads_per_ngram]
        flat = sl.reshape(-1)
        total = flat.numel()
        uniq = torch.unique(flat).numel()
        stats[f"order_{order}_collision_rate"] = round(1.0 - (uniq / max(total, 1)), 4)
    flat_all = ngram_ids.reshape(-1)
    stats["overall_collision_rate"] = round(1.0 - (torch.unique(flat_all).numel() / max(flat_all.numel(), 1)), 4)
    return stats


def _instrumented_extra_factory(ple, mode: str, state: dict, rng_gen: torch.Generator, seed: int):
    """Return a replacement for `ple.extra(hidden)` supporting full telemetry + causal interventions."""

    def instrumented_extra(hidden: torch.Tensor) -> torch.Tensor:
        if not ple.enabled or ple._ids is None or ple._ids.shape[1] != hidden.shape[1]:
            return hidden.new_zeros(())
        if mode == "zero":
            return hidden.new_zeros(())
        if mode.startswith("ablate_layer_") and int(mode.split("_")[-1]) == ple.embed.layer_index:
            return hidden.new_zeros(())

        B, L, H = hidden.shape
        ids = ple._ids.to(hidden.device)
        use_cache = not ple.training
        hist = ple._tok_hist if (use_cache and L == 1 and ple._tok_hist is not None and ple._tok_hist.shape[0] == B) else None

        # Run address computation explicitly so we can capture addresses & apply address/vector interventions
        emb_mod = ple.embed
        ids_long = ids.long()
        if hist is not None and hist.shape[0] == B:
            full_ids = torch.cat([hist.to(ids_long.device, dtype=torch.long), ids_long], dim=1)
        else:
            full_ids = ids_long

        if hasattr(emb_mod, "table"):
            shifted = [emb_mod._shift_window(full_ids, s, L) for s in range(emb_mod.ngram_size)]
            mults = emb_mod.layer_multipliers.to(ids_long.device)
            v_sizes = emb_mod.head_vocab_sizes.to(ids_long.device)
            offs = emb_mod.head_offsets.to(ids_long.device)
            blocks = []
            for order in range(2, emb_mod.ngram_size + 1):
                lo = (order - 2) * emb_mod.heads_per_ngram
                hi = (order - 1) * emb_mod.heads_per_ngram
                mixed = shifted[0] * mults[0]
                for p in range(1, order):
                    mixed = torch.bitwise_xor(mixed, shifted[p] * mults[p])
                vs = v_sizes[lo:hi]
                off = offs[lo:hi]
                idx = torch.remainder(mixed.unsqueeze(-1), vs.view(1, 1, -1)) + off.view(1, 1, -1)
                blocks.append(idx)
            ngram_ids = torch.cat(blocks, dim=-1)  # [B, L, 24]

            if mode == "permuted_addr" and L > 1:
                g = torch.Generator(device="cpu").manual_seed(seed + ple.embed.layer_index)
                perm = torch.randperm(L, generator=g).to(ngram_ids.device)
                ngram_ids = ngram_ids[:, perm, :]

            tbl_dev = emb_mod.table.weight.device
            if tbl_dev != ngram_ids.device:
                emb_raw = emb_mod.table(ngram_ids.to(tbl_dev)).to(device=ids_long.device, dtype=emb_mod.table.weight.dtype)
            else:
                emb_raw = emb_mod.table(ngram_ids)  # [B, L, 24, head_dim]

            if full_ids.shape[1] >= emb_mod.context_len:
                new_hist = full_ids[:, -emb_mod.context_len :]
            else:
                pad_n = emb_mod.context_len - full_ids.shape[1]
                pad_tok = full_ids.new_full((B, pad_n), emb_mod.eos_token_id)
                new_hist = torch.cat([pad_tok, full_ids], dim=1)
            new_hist = new_hist.detach()

            # Order ablations in [B, L, 24, head_dim] before flatten
            hpn = emb_mod.heads_per_ngram
            if mode == "ablate_order_2":
                emb_raw[:, :, 0:hpn, :] = 0
            elif mode == "ablate_order_3":
                emb_raw[:, :, hpn : 2 * hpn, :] = 0
            elif mode == "ablate_order_4":
                emb_raw[:, :, 2 * hpn : 3 * hpn, :] = 0
            elif mode == "only_order_2":
                emb_raw[:, :, hpn:, :] = 0
            elif mode == "only_order_3":
                emb_raw[:, :, 0:hpn, :] = 0
                emb_raw[:, :, 2 * hpn :, :] = 0
            elif mode == "only_order_4":
                emb_raw[:, :, 0 : 2 * hpn, :] = 0

            emb = emb_raw.flatten(-2)
            if mode == "shuffled_vec" and L > 1:
                g = torch.Generator(device="cpu").manual_seed(seed + 100 + ple.embed.layer_index)
                perm = torch.randperm(L, generator=g).to(emb.device)
                emb = emb[:, perm, :]
            elif mode == "permuted_addr" and L == 1:
                # For decode steps L==1, roll head embeddings randomly to disrupt lookup
                g = torch.Generator(device="cpu").manual_seed(seed + state.get("step", 0) + ple.embed.layer_index)
                perm = torch.randperm(emb.shape[-1], generator=g).to(emb.device)
                emb = emb[..., perm]
            elif mode == "shuffled_vec" and L == 1:
                emb = torch.randn_like(emb) * emb.float().std().clamp_min(1e-4).to(emb.dtype)
        else:
            # Int8NgramEmbedding path
            emb, new_hist = emb_mod(ids_long, tok_hist=hist)
            ngram_ids = None

        emb = emb.to(device=hidden.device, dtype=ple.key_proj.weight.dtype)
        k = ple.norm_key(ple.key_proj(emb))
        v = ple.value_proj(emb)
        q = ple.norm_query(hidden)

        raw_gate = (k * q).sum(-1, keepdim=True) / math.sqrt(ple.hidden_size)
        raw_gate = raw_gate.abs().clamp_min(1e-6).sqrt() * raw_gate.sign()
        alpha_ctx = torch.sigmoid(raw_gate)

        if ple.use_domain_gate:
            dom_logit = ple.domain_gate(ple.domain_norm(hidden))
            alpha_dom = torch.sigmoid(dom_logit)
            alpha = alpha_dom * alpha_ctx
        else:
            alpha_dom = torch.ones_like(alpha_ctx)
            alpha = alpha_ctx

        if mode.startswith("gate_clamp_"):
            cval = float(mode.split("_")[-1])
            alpha = torch.full_like(alpha, cval)

        gated = alpha.to(v.dtype) * v
        is_pad = (ids_long == emb_mod.pad_token_id).unsqueeze(-1) if emb_mod.pad_token_id is not None else None
        if is_pad is not None:
            gated = gated.masked_fill(is_pad, 0)
        x = gated.transpose(1, 2)

        if use_cache and L == 1 and ple._conv_state is not None and ple._conv_state.shape[0] == B:
            window = torch.cat([ple._conv_state.to(x.device, dtype=x.dtype), x], dim=-1)
            conv_out = F.conv1d(window, ple.conv.weight, bias=None, padding=0, dilation=ple.conv_dilation, groups=ple.hidden_size)
            new_conv_state = window[:, :, 1:].detach()
        else:
            padded_x = F.pad(x, (ple.conv_pad, 0))
            conv_out = ple.conv(padded_x)
            if x.shape[-1] >= ple.conv_pad:
                new_conv_state = x[:, :, -ple.conv_pad :].detach()
            else:
                pad_c = ple.conv_pad - x.shape[-1]
                new_conv_state = F.pad(x, (pad_c, 0)).detach()

        if use_cache:
            ple._tok_hist = new_hist
            ple._conv_state = new_conv_state

        out = F.silu(conv_out).transpose(1, 2)
        if ple.res_scale != 1.0:
            out = out * ple.res_scale

        if mode == "norm_matched_random":
            # Independent random direction with exact per-position L2 norm match
            noise = torch.randn(out.shape, dtype=torch.float32, device=out.device)
            noise = noise / noise.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            out = (noise * out.float().norm(dim=-1, keepdim=True)).to(out.dtype)

        # Record telemetry on prefill (or last call)
        li = ple.embed.layer_index
        if state.get("capture", False):
            rec = {
                "inject_layer": ple.inject_layer,
                "seq_len": L,
                "emb_norm_mean": round(float(emb.float().norm(dim=-1).mean().item()), 4),
                "alpha_ctx_mean": round(float(alpha_ctx.float().mean().item()), 4),
                "alpha_dom_mean": round(float(alpha_dom.float().mean().item()), 4),
                "alpha_eff_mean": round(float(alpha.float().mean().item()), 4),
                "hidden_norm_mean": round(float(hidden.float().norm(dim=-1).mean().item()), 4),
                "delta_norm_mean": round(float(out.float().norm(dim=-1).mean().item()), 4),
                "delta_over_hidden": round(float((out.float().norm(dim=-1) / hidden.float().norm(dim=-1).clamp_min(1e-8)).mean().item()), 4),
            }
            if ngram_ids is not None and L > 1:
                rec.update(compute_collision_stats(ngram_ids))
            state.setdefault("layers", {})[str(li)] = rec

        return out

    return instrumented_extra


@contextlib.contextmanager
def apply_intervention(ples, mode: str, state: dict, seed: int = 42):
    originals = [(ple, ple.extra) for ple in ples]
    rng_gen = torch.Generator().manual_seed(seed)
    for ple in ples:
        ple.extra = _instrumented_extra_factory(ple, mode, state, rng_gen, seed)
    try:
        yield
    finally:
        for ple, orig in originals:
            ple.extra = orig


def eval_prompt_tf(model, tokenizer, prompt: str, completion: str) -> dict:
    """Measure teacher-forced NLL and token entropy over `completion` given `prompt`."""
    from voltron_ngram import reset_ngram_caches

    p_ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"]
    c_ids = tokenizer(completion, return_tensors="pt", add_special_tokens=False)["input_ids"]
    full = torch.cat([p_ids, c_ids], dim=1).to(model.device)
    p_len = p_ids.shape[1]
    c_len = c_ids.shape[1]
    reset_ngram_caches(model)
    with torch.inference_mode():
        out = model(input_ids=full, use_cache=False)
    logits = out.logits[0, p_len - 1 : p_len + c_len - 1, :].float()
    targets = full[0, p_len : p_len + c_len]
    log_probs = F.log_softmax(logits, dim=-1)
    probs = log_probs.exp()
    nll = float(-log_probs.gather(-1, targets.unsqueeze(-1)).mean().item())
    entropy = float(-(probs * log_probs).sum(dim=-1).mean().item())
    top1_acc = float((logits.argmax(dim=-1) == targets).float().mean().item())
    return {"nll": round(nll, 5), "entropy": round(entropy, 5), "top1_acc": round(top1_acc, 4), "c_tokens": c_len}


def build_domain_probes() -> list[dict]:
    """Fixed probes across syntax, factual recall, math patterns, program structure, and reasoning."""
    return [
        {
            "id": "syntax_prose",
            "category": "syntax",
            "prompt": "<|startoftext|><|im_start|>user\nComplete cleanly: The committee reviewed the proposal thoroughly and decided that<|im_end|>\n<|im_start|>assistant\n<think></think>",
            "completion": " every clause in the draft agreement required revision before the final vote could take place.",
        },
        {
            "id": "factual_recall",
            "category": "factual_recall",
            "prompt": "<|startoftext|><|im_start|>user\nWhat is the chemical formula of sulfuric acid and what is the capital of Japan?<|im_end|>\n<|im_start|>assistant\n<think></think>",
            "completion": "The chemical formula of sulfuric acid is H2SO4, and the capital of Japan is Tokyo.",
        },
        {
            "id": "math_pattern",
            "category": "math_pattern",
            "prompt": "<|startoftext|><|im_start|>user\nCompute (17 * 23 + 19) mod 97 step by step.<|im_end|>\n<|im_start|>assistant\n<think></think>",
            "completion": "First, 17 * 23 = 391. Next, 391 + 19 = 410. Dividing 410 by 97 gives 4 * 97 = 388 with remainder 22. Answer: 22.",
        },
        {
            "id": "program_structure",
            "category": "program_structure",
            "prompt": "<|startoftext|><|im_start|>user\nWrite a Python binary search function.<|im_end|>\n<|im_start|>assistant\n<think></think>",
            "completion": "```python\ndef binary_search(arr: list[int], target: int) -> int:\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        if arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n```",
        },
    ]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=Path, default=Path(r"D:\models\voltron-1.2-mini"))
    p.add_argument("--table-device", default="cuda", choices=("cpu", "cuda"))
    p.add_argument("--max-new-tokens", type=int, default=768)
    p.add_argument("--disable-triton-conv", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    if args.disable_triton_conv:
        sys.modules["triton"] = None  # type: ignore[assignment]

    if str(args.model_dir) not in sys.path:
        sys.path.insert(0, str(args.model_dir))
    from voltron_ngram import load_ngram_mmap_dir, reset_ngram_caches

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir), trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(args.model_dir), dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True
    )
    with fast_ngram_init(True):
        ples = load_ngram_mmap_dir(model, str(args.model_dir / "ngram_mmap"), table_device=args.table_device)
    patch_lfm3_cache_kwarg(model)
    model.eval()
    print(f"Loaded Voltron 1.2 Mini in {time.perf_counter()-t0:.2f}s", flush=True)

    probes = build_domain_probes()
    interventions = [
        "intact",
        "zero",
        "permuted_addr",
        "shuffled_vec",
        "ablate_order_2",
        "ablate_order_3",
        "ablate_order_4",
        "only_order_2",
        "ablate_layer_0",
        "ablate_layer_1",
        "ablate_layer_2",
        "ablate_layer_3",
        "ablate_layer_4",
        "ablate_layer_5",
        "gate_clamp_0.0",
        "gate_clamp_0.5",
        "gate_clamp_1.0",
        "norm_matched_random",
    ]

    # 1. Probe NLL/entropy/telemetry across all interventions
    probe_results = {}
    for mode in interventions:
        probe_results[mode] = {}
        for pr in probes:
            state = {"capture": (mode == "intact")}
            with apply_intervention(ples, mode, state, seed=20261207):
                m = eval_prompt_tf(model, tokenizer, pr["prompt"], pr["completion"])
            if mode == "intact":
                m["telemetry"] = state.get("layers", {})
            probe_results[mode][pr["id"]] = m
        mean_nll = round(sum(v["nll"] for v in probe_results[mode].values()) / len(probes), 5)
        print(f"  [TF Probe] {mode:<22s} mean_nll={mean_nll:.5f} | syntax={probe_results[mode]['syntax_prose']['nll']:.4f} fact={probe_results[mode]['factual_recall']['nll']:.4f} math={probe_results[mode]['math_pattern']['nll']:.4f} code={probe_results[mode]['program_structure']['nll']:.4f}", flush=True)

    # 2. Generative task accuracy & token-hunger under key interventions
    roster = build_roster(seed=20261207)
    # Representative subset covering all 10 domains (2 per domain = 20 items)
    selected_ids = []
    seen_dom = {}
    for item in roster:
        c = seen_dom.get(item["domain"], 0)
        if c < 2:
            selected_ids.append(item)
            seen_dom[item["domain"]] = c + 1

    gen_arms = ["intact", "zero", "permuted_addr", "norm_matched_random"]
    gen_results = {}
    for mode in gen_arms:
        rows = []
        for idx, item in enumerate(selected_ids):
            messages = [{"role": "user", "content": item["prompt"]}]
            rendered = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=True
            )
            inputs = tokenizer(rendered, return_tensors="pt", add_special_tokens=False).to(model.device)
            p_len = int(inputs["input_ids"].shape[1])
            state = {"capture": False, "step": 0}
            reset_ngram_caches(model)
            t_g0 = time.perf_counter()
            with apply_intervention(ples, mode, state, seed=20261207), torch.inference_mode():
                out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False, use_cache=True)
            lat = time.perf_counter() - t_g0
            gen_ids = out[0][p_len:].tolist()
            resp = tokenizer.decode(gen_ids, skip_special_tokens=False)
            ok, vmsg = VERIFIERS[item["domain"]](resp, item["spec"])
            rows.append({
                "id": item["id"],
                "domain": item["domain"],
                "verified": bool(ok),
                "output_tokens": len(gen_ids),
                "latency_s": round(lat, 3),
                "verifier_msg": vmsg,
            })
        acc = round(sum(r["verified"] for r in rows) / len(rows), 4)
        mean_toks = round(sum(r["output_tokens"] for r in rows) / len(rows), 1)
        gen_results[mode] = {"accuracy": acc, "mean_output_tokens": mean_toks, "rows": rows}
        print(f"  [Gen 20-task] {mode:<22s} acc={acc*100:.1f}% mean_toks={mean_toks}", flush=True)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"model_dir": str(args.model_dir), "probe_results": probe_results, "gen_results": gen_results}, indent=2) + "\n", encoding="utf-8")

    # 3. Quantization sensitivity (INT8 n-gram tables)
    saved_bytes = quantize_ngram_modules_int8(ples, target_device="cpu")
    probe_results["int8_quantized_mem"] = {}
    for pr in probes:
        probe_results["int8_quantized_mem"][pr["id"]] = eval_prompt_tf(model, tokenizer, pr["prompt"], pr["completion"])
    mean_nll_q = round(sum(v["nll"] for v in probe_results["int8_quantized_mem"].values()) / len(probes), 5)
    print(f"  [TF Probe] int8_quantized_mem     mean_nll={mean_nll_q:.5f} (saved {saved_bytes/1e9:.2f} GB)", flush=True)

    payload = {
        "model_dir": str(args.model_dir),
        "probe_results": probe_results,
        "gen_results": gen_results,
        "int8_bytes_saved": saved_bytes,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("Saved Stage C report to", args.out)


if __name__ == "__main__":
    main()
