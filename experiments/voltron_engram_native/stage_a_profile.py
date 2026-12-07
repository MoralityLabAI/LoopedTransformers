"""Stage A: Voltron 1.2 Mini local runtime, configuration matrix, and memory/throughput profiling."""

from __future__ import annotations

import argparse
import contextlib
import functools
import gc
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import psutil
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from quantized_ngram import quantize_ngram_modules_int8

PINNED_REPO = "Akahsizrr/voltron-1.2-mini"
PINNED_REV = "431f1a60399517f28948114cc4e4655f73cda537"


def gpu_mem_info_mb() -> dict:
    if not torch.cuda.is_available():
        return {"cuda": False}
    free_b, total_b = torch.cuda.mem_get_info(0)
    return {
        "cuda": True,
        "device_name": torch.cuda.get_device_name(0),
        "free_mb": round(free_b / (1024**2), 2),
        "total_mb": round(total_b / (1024**2), 2),
        "used_mb": round((total_b - free_b) / (1024**2), 2),
        "torch_alloc_mb": round(torch.cuda.memory_allocated(0) / (1024**2), 2),
        "torch_reserved_mb": round(torch.cuda.memory_reserved(0) / (1024**2), 2),
        "torch_peak_mb": round(torch.cuda.max_memory_allocated(0) / (1024**2), 2),
    }


def proc_ram_mb() -> dict:
    vm = psutil.virtual_memory()
    p = psutil.Process(os.getpid())
    return {
        "rss_mb": round(p.memory_info().rss / (1024**2), 2),
        "vms_mb": round(p.memory_info().vms / (1024**2), 2),
        "sys_avail_mb": round(vm.available / (1024**2), 2),
        "sys_total_mb": round(vm.total / (1024**2), 2),
    }


@contextlib.contextmanager
def fast_ngram_init(enabled: bool = True):
    """Avoid allocating & filling 3.035B dummy random normals that load_ngram_mmap_dir immediately discards."""
    if not enabled:
        yield
        return
    import voltron_ngram

    orig_init = voltron_ngram.NgramEmbedding.__init__

    def patched_init(self, *args, **kwargs):
        kwargs["init_std"] = 0.0
        return orig_init(self, *args, **kwargs)

    voltron_ngram.NgramEmbedding.__init__ = patched_init
    try:
        yield
    finally:
        voltron_ngram.NgramEmbedding.__init__ = orig_init


def patch_lfm3_cache_kwarg(model):
    """Bridge transformers 5.24.1 GenerationMixin `cache=` kwarg to Lfm3ForCausalLM `past_key_values=`."""
    if getattr(model, "_patched_lfm3_cache_kwarg", False):
        return model
    orig_fwd = model.forward

    @functools.wraps(orig_fwd)
    def wrapped_fwd(*args, **kwargs):
        if kwargs.get("past_key_values") is None and "cache" in kwargs:
            kwargs["past_key_values"] = kwargs.pop("cache")
        return orig_fwd(*args, **kwargs)

    model.forward = wrapped_fwd
    model._patched_lfm3_cache_kwarg = True
    return model


def inspect_model_layout(model, ples) -> dict:
    backbone_params = sum(p.numel() for n, p in model.named_parameters() if "_voltron_ngrams" not in n)
    ngram_dense_params = 0
    ngram_table_params = 0
    layers_info = []
    if ples is not None:
        for idx, ple in enumerate(ples):
            tbl_p = ple.embed.table.weight.numel() if hasattr(ple.embed, "table") else ple.embed.q_weight.numel()
            dense_p = sum(p.numel() for n, p in ple.named_parameters() if not n.startswith("embed."))
            ngram_table_params += tbl_p
            ngram_dense_params += dense_p
            layers_info.append({
                "ple_index": idx,
                "inject_layer": ple.inject_layer,
                "layer_type": model.config.layer_types[ple.inject_layer],
                "embed_dim": ple.embed.embed_dim,
                "base_bucket": ple.embed.base_bucket,
                "total_rows": ple.embed.total_rows,
                "head_dim": ple.embed.head_dim,
                "n_heads": ple.embed.n_heads,
                "table_params": tbl_p,
                "dense_params": dense_p,
                "table_device": str(ple.embed.table.weight.device if hasattr(ple.embed, "table") else ple.embed.q_weight.device),
            })
    return {
        "attn_implementation": getattr(model.config, "_attn_implementation", None),
        "backbone_params": backbone_params,
        "ngram_table_params": ngram_table_params,
        "ngram_dense_params": ngram_dense_params,
        "total_params": backbone_params + ngram_table_params + ngram_dense_params,
        "layers": layers_info,
    }


def attach_quantized_safe(model, mmap_dir: str, table_device: str = "cpu", fast_init: bool = True):
    from voltron_ngram import attach_voltron_ngram_configs, _unwrap_core

    d = Path(mmap_dir)
    core = _unwrap_core(model)
    dev = next(core.parameters()).device
    orig_dtype = next(core.parameters()).dtype
    dtype = orig_dtype if orig_dtype in (torch.bfloat16, torch.float16, torch.float32) else torch.bfloat16
    tbl_dev = torch.device(table_device)

    meta_blob = torch.load(d / "dense_meta.pt", map_location="cpu", weights_only=True)
    configs = meta_blob["configs"]
    dense_sds = meta_blob["dense_state_dicts"]
    with fast_ngram_init(fast_init):
        ples = attach_voltron_ngram_configs(model, configs, sparse=False, table_device=tbl_dev)
    for idx, (ple, dense_sd) in enumerate(zip(ples, dense_sds)):
        emb_sd = torch.load(d / f"layer_{idx}_embed.pt", map_location=tbl_dev, weights_only=True, mmap=(tbl_dev.type == "cpu"))
        ple.embed.load_state_dict(emb_sd, assign=True)
        ple.load_state_dict(dense_sd, strict=False)
        for name, mod in ple.named_children():
            if name != "embed":
                mod.to(device=dev, dtype=dtype)
        if tbl_dev != dev:
            ple.embed.to(tbl_dev)
    return ples


def load_config_model(model_dir: Path, cfg_name: str, fast_init: bool = True, min_free_mb: float = 1200.0):
    if str(model_dir) not in sys.path:
        sys.path.insert(0, str(model_dir))
    from voltron_ngram import load_ngram_mmap_dir, set_ngram_enabled

    free_before = gpu_mem_info_mb().get("free_mb", 0.0)
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)

    if cfg_name in ("bf16_cpu_mmap", "bf16_cpu_mmap_official_startup", "bf16_backbone_only", "bf16_int8_mem_cpu", "bf16_int8_mem_cuda"):
        model = AutoModelForCausalLM.from_pretrained(
            str(model_dir), dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True
        )
        t_backbone = time.perf_counter() - t0
        use_fast = fast_init and (cfg_name != "bf16_cpu_mmap_official_startup")
        with fast_ngram_init(use_fast):
            ples = load_ngram_mmap_dir(model, str(model_dir / "ngram_mmap"), table_device="cpu")
        if cfg_name == "bf16_backbone_only":
            set_ngram_enabled(model, False)
        elif cfg_name == "bf16_int8_mem_cpu":
            quantize_ngram_modules_int8(ples, target_device="cpu")
        elif cfg_name == "bf16_int8_mem_cuda":
            quantize_ngram_modules_int8(ples, target_device="cuda")
    elif cfg_name == "bf16_cuda_tables":
        if free_before < 10800.0:
            raise RuntimeError(f"Insufficient free VRAM ({free_before} MB < 10800 MB) for bf16_cuda_tables")
        model = AutoModelForCausalLM.from_pretrained(
            str(model_dir), dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True
        )
        t_backbone = time.perf_counter() - t0
        with fast_ngram_init(fast_init):
            ples = load_ngram_mmap_dir(model, str(model_dir / "ngram_mmap"), table_device="cuda")
    elif cfg_name == "bnb_nf4_cpu_mmap":
        qcfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            str(model_dir), quantization_config=qcfg, device_map={"": 0}, trust_remote_code=True
        )
        t_backbone = time.perf_counter() - t0
        ples = attach_quantized_safe(model, str(model_dir / "ngram_mmap"), table_device="cpu", fast_init=fast_init)
    elif cfg_name == "bnb_int8_cpu_mmap":
        qcfg = BitsAndBytesConfig(load_in_8bit=True)
        model = AutoModelForCausalLM.from_pretrained(
            str(model_dir), quantization_config=qcfg, device_map={"": 0}, trust_remote_code=True
        )
        t_backbone = time.perf_counter() - t0
        ples = attach_quantized_safe(model, str(model_dir / "ngram_mmap"), table_device="cpu", fast_init=fast_init)
    else:
        raise ValueError(f"Unknown config: {cfg_name}")

    patch_lfm3_cache_kwarg(model)
    model.eval()
    t_total = time.perf_counter() - t0
    if torch.cuda.is_available():
        free_after = gpu_mem_info_mb()["free_mb"]
        if free_after < min_free_mb:
            raise RuntimeError(f"Free VRAM dropped below safety floor: {free_after} MB < {min_free_mb} MB")
    return tokenizer, model, ples, {"backbone_load_s": round(t_backbone, 3), "total_load_s": round(t_total, 3), "fast_init": fast_init and (cfg_name != "bf16_cpu_mmap_official_startup")}


def bench_forward_and_decode(model, tokenizer, prompt_ids: torch.Tensor, decode_steps: int = 32, measure_ngram_transfer: bool = False, prefill_chunk_size: int | None = None):
    from voltron_ngram import reset_ngram_caches, get_ngram_modules

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(0)
        torch.cuda.synchronize()

    B, L = prompt_ids.shape
    reset_ngram_caches(model)

    ples = get_ngram_modules(model)
    orig_forwards = []
    transfer_times_s = []
    if measure_ngram_transfer and ples is not None:
        for ple in ples:
            orig_f = ple.embed.forward
            orig_forwards.append((ple.embed, orig_f))

            def _wrap(f):
                def wrapped(*args, **kwargs):
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    t_s = time.perf_counter()
                    out = f(*args, **kwargs)
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    transfer_times_s.append(time.perf_counter() - t_s)
                    return out
                return wrapped

            ple.embed.forward = _wrap(orig_f)

    try:
        t0 = time.perf_counter()
        past = None
        with torch.inference_mode():
            if prefill_chunk_size is not None and L > prefill_chunk_size:
                out = None
                for start in range(0, L, prefill_chunk_size):
                    chunk = prompt_ids[:, start : min(start + prefill_chunk_size, L)]
                    keep = 1 if (start + prefill_chunk_size >= L) else 0
                    if keep == 0:
                        # run backbone only on intermediate chunks to avoid lm_head memory
                        core_out = model.model(input_ids=chunk, past_key_values=past, use_cache=True)
                        past = core_out.past_key_values
                    else:
                        out = model(input_ids=chunk, past_key_values=past, use_cache=True, logits_to_keep=1)
                        past = out.past_key_values
            else:
                out = model(input_ids=prompt_ids, use_cache=True, logits_to_keep=1)
                past = out.past_key_values
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        t_prefill = time.perf_counter() - t0
        prefill_ngram_s = sum(transfer_times_s)
        transfer_times_s.clear()

        last_logits = out.logits[:, -1, :].detach().float().cpu()
        next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        generated = [int(next_tok.item())]

        t_dec0 = time.perf_counter()
        with torch.inference_mode():
            for _ in range(decode_steps - 1):
                out = model(input_ids=next_tok, past_key_values=past, use_cache=True, logits_to_keep=1)
                past = out.past_key_values
                next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                generated.append(int(next_tok.item()))
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        t_decode = time.perf_counter() - t_dec0
        decode_ngram_s = sum(transfer_times_s)
    finally:
        for mod, orig_f in orig_forwards:
            mod.forward = orig_f

    mem = gpu_mem_info_mb()
    ram = proc_ram_mb()
    return {
        "prompt_len": L,
        "prefill_chunk_size": prefill_chunk_size,
        "decode_steps": decode_steps,
        "prefill_s": round(t_prefill, 4),
        "prefill_tok_s": round(L / max(t_prefill, 1e-6), 2),
        "decode_s": round(t_decode, 4),
        "decode_tok_s": round((decode_steps - 1) / max(t_decode, 1e-6), 2),
        "prefill_ngram_embed_s": round(prefill_ngram_s, 4) if measure_ngram_transfer else None,
        "decode_ngram_embed_s": round(decode_ngram_s, 4) if measure_ngram_transfer else None,
        "mem": mem,
        "ram": ram,
        "generated_preview": tokenizer.decode(generated[:24], skip_special_tokens=False),
        "last_logits": last_logits,
    }


def make_prompt_ids(tokenizer, target_len: int, device: str = "cuda") -> torch.Tensor:
    messages = [{"role": "user", "content": "Find the sum of all positive integers n such that n^2 + 12n - 2007 is a perfect square."}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    base_ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"]
    if target_len <= base_ids.shape[1]:
        return base_ids[:, :target_len].to(device)
    filler_text = "Consider integer factorization (n + 6)^2 - 2043 = k^2, hence (n + 6 - k)(n + 6 + k) = 2043 = 9 * 227. "
    filler_ids = tokenizer(filler_text, return_tensors="pt", add_special_tokens=False)["input_ids"]
    reps = (target_len - base_ids.shape[1]) // filler_ids.shape[1] + 2
    full = torch.cat([filler_ids.repeat(1, reps)[:, : target_len - base_ids.shape[1]], base_ids], dim=1)
    assert full.shape[1] == target_len
    return full.to(device)


def write_results(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=Path, default=Path(r"D:\models\voltron-1.2-mini"))
    p.add_argument("--configs", nargs="+", default=[
        "bf16_cpu_mmap",
        "bf16_backbone_only",
        "bf16_int8_mem_cpu",
        "bf16_int8_mem_cuda",
        "bnb_nf4_cpu_mmap",
        "bnb_int8_cpu_mmap",
        "bf16_cuda_tables",
    ])
    p.add_argument("--contexts", nargs="+", type=int, default=[128, 4096, 16384, 32768])
    p.add_argument("--decode-steps", type=int, default=32)
    p.add_argument("--prefill-chunk-size", type=int, default=None)
    p.add_argument("--no-fast-init", action="store_true")
    p.add_argument("--disable-triton-conv", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    try:
        import triton
        triton_ver = triton.__version__
    except Exception:
        triton_ver = None

    if args.disable_triton_conv:
        # Force lfm3_conv PyTorch fallback cleanly when WSL2 Triton CUDA _init_handles segfaults on sm_120
        sys.modules["triton"] = None  # type: ignore[assignment]
        for k, mod in list(sys.modules.items()):
            if k.endswith("lfm3_conv") and mod is not None:
                setattr(mod, "HAS_TRITON_CONV", False)

    results = {
        "repo": PINNED_REPO,
        "revision": PINNED_REV,
        "platform": platform.platform(),
        "python": sys.version,
        "torch": torch.__version__,
        "cuda_version": torch.version.cuda,
        "triton": triton_ver,
        "gpu_before": gpu_mem_info_mb(),
        "ram_before": proc_ram_mb(),
        "configs": {},
    }

    ref_logits = None
    for cfg in args.configs:
        print(f"\n=== Testing config: {cfg} ===", flush=True)
        entry = {"status": "ok", "contexts": {}}
        model = tokenizer = ples = None
        try:
            tokenizer, model, ples, load_timing = load_config_model(
                args.model_dir, cfg, fast_init=(not args.no_fast_init)
            )
            entry["load_timing"] = load_timing
            entry["layout"] = inspect_model_layout(model, ples)
            entry["mem_after_load"] = gpu_mem_info_mb()
            entry["ram_after_load"] = proc_ram_mb()
            print(f"  loaded in {load_timing['total_load_s']}s, VRAM used={entry['mem_after_load']['torch_alloc_mb']} MB", flush=True)

            # First-touch (cold) vs warm 128-token check
            ids_short = make_prompt_ids(tokenizer, 128)
            r_cold = bench_forward_and_decode(model, tokenizer, ids_short, decode_steps=args.decode_steps, measure_ngram_transfer=True)
            logits_short = r_cold.pop("last_logits")
            if cfg in ("bf16_cpu_mmap", "bf16_cpu_mmap_official_startup") and ref_logits is None:
                ref_logits = logits_short
            if ref_logits is not None:
                cos = float(F.cosine_similarity(logits_short, ref_logits, dim=-1).item())
                p_ref = F.softmax(ref_logits, dim=-1)
                p_cur = F.log_softmax(logits_short, dim=-1)
                kl = float((p_ref * (p_ref.clamp_min(1e-12).log() - p_cur)).sum().item())
                top1_match = bool(logits_short.argmax(-1).item() == ref_logits.argmax(-1).item())
                r_cold["parity_vs_bf16_cpu_mmap"] = {"cosine": round(cos, 6), "kl": round(kl, 6), "top1_match": top1_match}
            entry["contexts"]["128_cold"] = r_cold
            print(f"  128_cold: prefill={r_cold['prefill_tok_s']} tok/s, decode={r_cold['decode_tok_s']} tok/s, ngram_embed={r_cold['prefill_ngram_embed_s']}s/{r_cold['decode_ngram_embed_s']}s", flush=True)

            for ctx in args.contexts:
                try:
                    ids = make_prompt_ids(tokenizer, ctx)
                    r = bench_forward_and_decode(
                        model, tokenizer, ids,
                        decode_steps=args.decode_steps,
                        measure_ngram_transfer=(ctx <= 4096),
                        prefill_chunk_size=args.prefill_chunk_size,
                    )
                    lg = r.pop("last_logits")
                    if ctx == 128 and ref_logits is not None:
                        cos = float(F.cosine_similarity(lg, ref_logits, dim=-1).item())
                        r["parity_vs_bf16_cpu_mmap_128"] = {"cosine": round(cos, 6), "top1_match": bool(lg.argmax(-1).item() == ref_logits.argmax(-1).item())}
                    entry["contexts"][str(ctx)] = r
                    print(f"  ctx={ctx}: prefill={r['prefill_tok_s']} tok/s, decode={r['decode_tok_s']} tok/s, peak_vram={r['mem']['torch_peak_mb']} MB", flush=True)
                except Exception as exc:
                    entry["contexts"][str(ctx)] = {"error": f"{type(exc).__name__}: {exc}"}
                    print(f"  ctx={ctx}: ERROR {type(exc).__name__}: {exc}", flush=True)
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    break
        except Exception as exc:
            entry["status"] = "failed"
            entry["error"] = f"{type(exc).__name__}: {exc}"
            print(f"  CONFIG FAILED: {type(exc).__name__}: {exc}", flush=True)
        finally:
            del model, ples, tokenizer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        results["configs"][cfg] = entry
        write_results(args.out, results)

    print("\nSaved Stage A report to", args.out)


if __name__ == "__main__":
    main()
