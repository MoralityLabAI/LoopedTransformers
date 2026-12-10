"""Stage A (Native Runtime & Profiling) + Stage B (LoopScope Integration & Parity) runner for BASIL-GAUNTLET-01."""

from __future__ import annotations

import gc
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import psutil
import torch

SCRATCH = Path(r"C:\Users\patri\.gemini\antigravity\scratch")
LT_ROOT = SCRATCH / "LoopedTransformers"
OUT_ROOT = SCRATCH / "BASIL-GAUNTLET-01"
if str(LT_ROOT) not in sys.path:
    sys.path.insert(0, str(LT_ROOT))

from mechinterp.basil_loopscope.loopscope import LoopScopeConfig, LoopScopeEngine, verify_parameter_sharing
from mechinterp.basil_loopscope.runtime import (
    BasilRuntimeConfig,
    PyTorchBlockEngine,
    UPSTREAM_BASIL_COMMIT,
    import_basil_core,
    load_basil_native,
    reset_vram_peaks,
    run_mode_generation,
    snapshot_memory,
)

BASIL_1B_REV = "4a6f256d268118832c62fa6e27aa2df9c3d3bd75"
BASIL_1B_TSD_REV = "d7b35d413d3fcb9c174b7e52e7dcd61f161af283"
BASIL_1B_LOCAL = Path(
    r"D:\Research_Engine\hf_cache\hub\models--Rhine-AI--basil-1b\snapshots\4a6f256d268118832c62fa6e27aa2df9c3d3bd75"
)
BASIL_1B_TSD_LOCAL = Path(
    r"D:\Research_Engine\hf_cache\hub\models--Rhine-AI--basil-1b-tsd\snapshots\d7b35d413d3fcb9c174b7e52e7dcd61f161af283"
)


def collect_environment() -> dict[str, Any]:
    smi = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total,memory.free,compute_cap,temperature.gpu",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    vm = psutil.virtual_memory()
    lean_bin = Path(r"D:\elan\toolchains\leanprover--lean4---v4.34.1\bin\lean.exe")
    lean_ver = subprocess.check_output([str(lean_bin), "--version"], text=True).strip() if lean_bin.exists() else None
    repos = {}
    for name in ("basil", "LoopedTransformers", "BPD", "DataGoblin"):
        rpath = SCRATCH / name
        if (rpath / ".git").exists():
            sha = subprocess.check_output(["git", "-C", str(rpath), "rev-parse", "HEAD"], text=True).strip()
            branch = subprocess.check_output(
                ["git", "-C", str(rpath), "rev-parse", "--abbrev-ref", "HEAD"], text=True
            ).strip()
            repos[name] = {"commit": sha, "branch": branch}
    return {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "os": platform.platform(),
        "python": platform.python_version(),
        "cpu_logical": psutil.cpu_count(logical=True),
        "cpu_physical": psutil.cpu_count(logical=False),
        "ram_total_gib": round(vm.total / (1024**3), 3),
        "ram_available_gib": round(vm.available / (1024**3), 3),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_capability": list(torch.cuda.get_device_capability(0)),
        "gpu_vram_total_mib": round(torch.cuda.get_device_properties(0).total_memory / (1024**2), 2),
        "bf16_supported": bool(torch.cuda.is_bf16_supported()),
        "fp8_hopper_supported": bool(torch.cuda.get_device_capability(0)[0] >= 9),
        "nvidia_smi": smi,
        "lean_version": lean_ver,
        "upstream_basil_pinned_commit": UPSTREAM_BASIL_COMMIT,
        "repositories": repos,
    }


@torch.no_grad()
def verify_native_and_loopscope_parity(inf, prompt: str, seed: int = 20261210) -> dict[str, Any]:
    """Verify exact numerical parity across:
    1. Upstream ``BasilInference.extend_x0_cache`` + ``block_hidden`` + ``logits``
    2. ``PyTorchBlockEngine`` (dynamic cache, eager BF16)
    3. ``LoopScopeEngine`` (full instrumentation, zero active interventions)
    """
    model_mod, _, _ = import_basil_core()
    device = inf.device
    B_sz = inf.block_size
    prompt_ids = inf.build_prompt(prompt, 64, think=False)
    p_len = len(prompt_ids)
    assert p_len % B_sz == 0, f"Prompt not block-aligned: {p_len}"
    block_idx = p_len // B_sz

    x0 = torch.tensor([prompt_ids + [inf.pad_id] * B_sz], dtype=torch.long, device=device)
    xt = torch.randint(0, inf.vocab_size, (1, B_sz), device=device, generator=torch.Generator(device=device).manual_seed(seed))
    alpha0 = inf.noise.alpha_t(torch.tensor([[0.75]], device=device))
    alpha1 = inf.noise.alpha_t(torch.tensor([[0.50]], device=device))

    # 1. Upstream BasilInference path (extending 1 block at a time to match block-level RNG draws!)
    cache_up = model_mod.X0KVCache()
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    for pos_end in range(B_sz, p_len + 1, B_sz):
        inf.extend_x0_cache(x0, pos_end, cache_up)

    torch.manual_seed(seed + 100)
    torch.cuda.manual_seed_all(seed + 100)
    h_up0, lat_up0 = inf.block_hidden(xt, block_idx, alpha0, cache_up, latent=None, return_latent=True)
    logits_up0 = inf.logits(h_up0)

    torch.manual_seed(seed + 200)
    torch.cuda.manual_seed_all(seed + 200)
    h_up1, lat_up1 = inf.block_hidden(xt, block_idx, alpha1, cache_up, latent=lat_up0, return_latent=True)
    logits_up1 = inf.logits(h_up1)

    # 2. PyTorchBlockEngine path
    eng = PyTorchBlockEngine(inf, max_seq=p_len + 64, dynamic_cache=True, dtype=torch.bfloat16)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    eng.extend_cache(x0, p_len)

    torch.manual_seed(seed + 100)
    torch.cuda.manual_seed_all(seed + 100)
    d_e0, _, _, lat_e0, logits_e0 = eng.forward_block(xt, block_idx, alpha0, None, return_logits=True)

    torch.manual_seed(seed + 200)
    torch.cuda.manual_seed_all(seed + 200)
    d_e1, _, _, lat_e1, logits_e1 = eng.forward_block(xt, block_idx, alpha1, lat_e0, return_logits=True)

    # 3. LoopScopeEngine path (reusing same prefix cache)
    ls = LoopScopeEngine(eng, config=LoopScopeConfig(capture_full_tensors=False, compute_visit_coda_readout=True))
    torch.manual_seed(seed + 100)
    torch.cuda.manual_seed_all(seed + 100)
    d_ls0, _, _, lat_ls0, logits_ls0, _ = ls.instrumented_forward_block(xt, block_idx, 0, alpha0, None)

    torch.manual_seed(seed + 200)
    torch.cuda.manual_seed_all(seed + 200)
    d_ls1, _, _, lat_ls1, logits_ls1, _ = ls.instrumented_forward_block(xt, block_idx, 1, alpha1, lat_ls0)

    def _max_diff(a: torch.Tensor, b: torch.Tensor) -> float:
        return float((a.float() - b.float()).abs().max().item())

    result = {
        "prompt_tokens": p_len,
        "block_index": block_idx,
        "seed": seed,
        "pass0_engine_vs_upstream_logits_max_abs_diff": _max_diff(logits_up0, logits_e0),
        "pass0_engine_vs_upstream_latent_max_abs_diff": _max_diff(lat_up0, lat_e0),
        "pass0_loopscope_vs_engine_logits_max_abs_diff": _max_diff(logits_e0, logits_ls0),
        "pass0_loopscope_vs_engine_latent_max_abs_diff": _max_diff(lat_e0, lat_ls0),
        "pass0_top1_exact_match": bool(torch.equal(logits_up0.argmax(-1), d_e0) and torch.equal(d_e0, d_ls0)),
        "pass1_engine_vs_upstream_logits_max_abs_diff": _max_diff(logits_up1, logits_e1),
        "pass1_engine_vs_upstream_latent_max_abs_diff": _max_diff(lat_up1, lat_e1),
        "pass1_loopscope_vs_engine_logits_max_abs_diff": _max_diff(logits_e1, logits_ls1),
        "pass1_loopscope_vs_engine_latent_max_abs_diff": _max_diff(lat_e1, lat_ls1),
        "pass1_top1_exact_match": bool(torch.equal(logits_up1.argmax(-1), d_e1) and torch.equal(d_e1, d_ls1)),
        "loopscope_exact_bitwise_parity": bool(
            _max_diff(logits_e0, logits_ls0) == 0.0
            and _max_diff(lat_e0, lat_ls0) == 0.0
            and _max_diff(logits_e1, logits_ls1) == 0.0
            and _max_diff(lat_e1, lat_ls1) == 0.0
        ),
    }
    del cache_up, eng, ls
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    fixtures_dir = OUT_ROOT / "fixtures"
    fixtures_dir.mkdir(parents=True, exist_ok=True)

    env = collect_environment()
    (OUT_ROOT / "environment.json").write_text(json.dumps(env, indent=2) + "\n", encoding="utf-8")
    print("=== Environment recorded ===", flush=True)
    print(json.dumps({k: env[k] for k in ("gpu_name", "gpu_vram_total_mib", "torch_version", "cuda_version", "bf16_supported")}, indent=2), flush=True)

    # Load Basil-1B BF16 native on RTX 3050
    cfg = BasilRuntimeConfig(
        ckpt_or_repo=str(BASIL_1B_LOCAL),
        revision=BASIL_1B_REV,
        device="cuda",
        dtype="bf16",
        max_seq=512,
        dynamic_cache=True,
    )
    print("\n=== Loading Basil-1B (BF16, safetensors) on RTX 3050 ===", flush=True)
    inf, load_s, load_meta = load_basil_native(cfg)
    print(f"Loaded in {load_s:.2f}s | stored_params={load_meta['stored_parameters']:,} | post_load_vram={load_meta['post_load_memory']['current_vram_allocated_mib']} MiB", flush=True)

    # Verify parameter sharing
    sharing = verify_parameter_sharing(inf.model.backbone)
    print(f"Parameter sharing verified: {sharing['all_core_layers_shared']} (unique={sharing['unique_physical_parameter_count']:,})", flush=True)

    # Verify native output parity before adding hooks
    demo_prompt = "A store sells apples for $2 and oranges for $3. If Alice buys 7 fruits for $17, how many apples did she buy?"
    parity = verify_native_and_loopscope_parity(inf, demo_prompt, seed=20261210)
    print("Parity check:", json.dumps(parity, indent=2), flush=True)

    stage_a_records: list[dict[str, Any]] = []

    # 1. Context allocation sweep: 256, 512, 1024, 2048 (preallocated static KV cache AND dynamic)
    print("\n=== Stage A: Context allocation sweep (256, 512, 1024, 2048) ===", flush=True)
    for max_seq in (256, 512, 1024, 2048):
        for dynamic_cache in (False, True):
            label = f"ctx_{max_seq}_{'dynamic' if dynamic_cache else 'static'}"
            try:
                reset_vram_peaks(inf.device)
                eng = PyTorchBlockEngine(inf, max_seq=max_seq, dynamic_cache=dynamic_cache, dtype=torch.bfloat16)
                text, toks, prof = run_mode_generation(
                    eng,
                    demo_prompt,
                    mode="stepwise",
                    max_new_tokens=64,
                    think=False,
                    seed=42,
                    load_time_s=load_s,
                    checkpoint="Rhine-AI/basil-1b",
                    revision=BASIL_1B_REV,
                )
                rec = {"arm": label, "status": "ok", "dynamic_cache": dynamic_cache, "profile": prof.to_dict(), "output_preview": text[:200]}
                print(
                    f"  {label:20s}: OK | peak_alloc={prof.memory.peak_vram_allocated_mib:.1f} MiB | "
                    f"peak_res={prof.memory.peak_vram_reserved_mib:.1f} MiB | kv={prof.extra['kv_cache_mib']:.1f} MiB | "
                    f"tok={prof.generated_tokens} | tps={prof.tokens_per_second:.1f} | fwd={prof.mean_forward_ms:.1f} ms",
                    flush=True,
                )
                del eng
            except Exception as e:
                rec = {"arm": label, "status": "failed", "dynamic_cache": dynamic_cache, "max_seq": max_seq, "error": repr(e), "memory": asdict(snapshot_memory(inf.device))}
                print(f"  {label:20s}: FAILED -> {e}", flush=True)
            stage_a_records.append(rec)
            gc.collect()
            torch.cuda.empty_cache()

    # 2. Decoding mode sweep: stepwise, lossless, prefix_eb, gated_of, ancestral
    print("\n=== Stage A: Decoding mode sweep (max_seq=512, dynamic_cache=True) ===", flush=True)
    for mode in ("stepwise", "lossless", "prefix_eb", "gated_of", "ancestral"):
        try:
            reset_vram_peaks(inf.device)
            eng = PyTorchBlockEngine(inf, max_seq=512, dynamic_cache=True, dtype=torch.bfloat16)
            text, toks, prof = run_mode_generation(
                eng,
                demo_prompt,
                mode=mode,
                max_new_tokens=128,
                think=True,
                seed=42,
                load_time_s=load_s,
                checkpoint="Rhine-AI/basil-1b",
                revision=BASIL_1B_REV,
            )
            rec = {"arm": f"mode_{mode}", "status": "ok", "profile": prof.to_dict(), "output_text": text}
            print(
                f"  mode={mode:12s}: OK | tok={prof.generated_tokens:3d} | fwd={prof.forward_passes:3d} | "
                f"tps={prof.tokens_per_second:5.1f} | tpf={prof.tokens_per_forward:.2f} | "
                f"ttfo={prof.ttfo_s*1000:.0f} ms | peak_alloc={prof.memory.peak_vram_allocated_mib:.1f} MiB",
                flush=True,
            )
            del eng
        except Exception as e:
            rec = {"arm": f"mode_{mode}", "status": "failed", "mode": mode, "error": repr(e), "memory": asdict(snapshot_memory(inf.device))}
            print(f"  mode={mode:12s}: FAILED -> {e}", flush=True)
        stage_a_records.append(rec)
        gc.collect()
        torch.cuda.empty_cache()

    # 3. Stage B: LoopScope capture across 4 replay fixtures (saving full tensors for first 2!)
    print("\n=== Stage B: LoopScope activation capture across 4 fixtures ===", flush=True)
    loop_fixtures = [
        ("fx_arith", "What is 17 * 23 + 9? Give only the final integer.", False, 32),
        ("fx_ptr", "Follow pointers: A->C, B->D, C->B, D->A. Starting at A, after 3 steps where are you? Answer with one letter.", False, 32),
        ("fx_bool", "Boolean constraints: x OR y = True, NOT x OR z = True, z = False. What must (x, y, z) be?", False, 32),
        ("fx_code", "Write a one-line Python function `add(a, b)` that returns the sum of a and b.", False, 64),
    ]
    loop_metrics_path = OUT_ROOT / "loop_metrics.jsonl"
    loop_summary: list[dict[str, Any]] = []
    with loop_metrics_path.open("w", encoding="utf-8") as mf:
        for idx_fx, (fx_id, fx_prompt, fx_think, fx_max_toks) in enumerate(loop_fixtures):
            save_full = idx_fx < 2
            eng = PyTorchBlockEngine(inf, max_seq=512, dynamic_cache=True, dtype=torch.bfloat16)
            ls = LoopScopeEngine(
                eng,
                config=LoopScopeConfig(
                    capture_full_tensors=save_full,
                    compute_visit_coda_readout=True,
                    compute_effective_rank=True,
                ),
            )
            text, toks, cap = ls.generate_stepwise_traced(
                fx_prompt, max_new_tokens=fx_max_toks, think=fx_think, steps_per_block=32, seed=100 + idx_fx
            )
            for sm in cap.step_metrics:
                row = {"fixture_id": fx_id, "checkpoint": "Rhine-AI/basil-1b", **sm.to_dict()}
                mf.write(json.dumps(row) + "\n")
            if save_full:
                # Save selected key replay tensors compactly in BF16/FP32
                selected_keys = [
                    k for k in cap.full_tensors
                    if any(k.endswith(suf) for suf in (":prelude_out", ":core_out", ":coda_out", ":loophole_in", ":loophole_out"))
                    and (":t0:" in k or ":t15:" in k or ":t31:" in k)
                ]
                payload = {k: cap.full_tensors[k] for k in selected_keys}
                torch.save(payload, fixtures_dir / f"{fx_id}_replay_tensors.pt")
            total_revisions = sum(m.positions_revised_before_commit for m in cap.step_metrics)
            mean_v0_ent = sum(m.visit_metrics[0]["coda_lens_entropy"] for m in cap.step_metrics) / max(len(cap.step_metrics), 1)
            mean_v3_ent = sum(m.visit_metrics[-1]["coda_lens_entropy"] for m in cap.step_metrics) / max(len(cap.step_metrics), 1)
            mean_v3_disp = sum(m.visit_metrics[-1]["cos_disp_from_prev_visit"] for m in cap.step_metrics) / max(len(cap.step_metrics), 1)
            srow = {
                "fixture_id": fx_id,
                "steps_captured": len(cap.step_metrics),
                "addresses_logged": len(cap.address_catalog),
                "total_revisions_before_commit": total_revisions,
                "mean_visit0_coda_entropy": round(mean_v0_ent, 4),
                "mean_visit3_coda_entropy": round(mean_v3_ent, 4),
                "mean_visit3_cos_disp": round(mean_v3_disp, 5),
                "full_tensors_saved": save_full,
                "output_text": text,
            }
            loop_summary.append(srow)
            print(
                f"  {fx_id:10s}: steps={len(cap.step_metrics)} | rev={total_revisions} | "
                f"H(r=0)={mean_v0_ent:.3f} -> H(r=3)={mean_v3_ent:.3f} | cos_disp(r=3)={mean_v3_disp:.4f} | out={text[:60]!r}",
                flush=True,
            )
            del eng, ls
            gc.collect()
            torch.cuda.empty_cache()

    # 4. Separate optional weight-only INT8 arm (explicitly separated from reference BF16!)
    print("\n=== Stage A (Separate Quantization Arm): Weight-only INT8 ===", flush=True)
    del inf
    gc.collect()
    torch.cuda.empty_cache()
    cfg_int8 = BasilRuntimeConfig(
        ckpt_or_repo=str(BASIL_1B_LOCAL),
        revision=BASIL_1B_REV,
        device="cuda",
        dtype="bf16",
        max_seq=512,
        dynamic_cache=True,
        quantization="int8_weight_only",
    )
    inf_i8, load_i8_s, meta_i8 = load_basil_native(cfg_int8)
    eng_i8 = PyTorchBlockEngine(inf_i8, max_seq=512, dynamic_cache=True, dtype=torch.bfloat16)
    text_i8, _, prof_i8 = run_mode_generation(
        eng_i8,
        demo_prompt,
        mode="stepwise",
        max_new_tokens=64,
        think=False,
        seed=42,
        load_time_s=load_i8_s,
        checkpoint="Rhine-AI/basil-1b",
        revision=BASIL_1B_REV,
        quantization="int8_weight_only",
    )
    stage_a_records.append({"arm": "experimental_int8_weight_only_stepwise", "status": "ok", "profile": prof_i8.to_dict(), "output_preview": text_i8[:200]})
    print(
        f"  INT8 weight-only: peak_alloc={prof_i8.memory.peak_vram_allocated_mib:.1f} MiB | "
        f"post_load={meta_i8['post_load_memory']['current_vram_allocated_mib']:.1f} MiB | "
        f"tps={prof_i8.tokens_per_second:.1f} | fwd={prof_i8.mean_forward_ms:.1f} ms",
        flush=True,
    )
    del eng_i8, inf_i8
    gc.collect()
    torch.cuda.empty_cache()

    # 5. Repeat quick Stage A verification on Basil-1B-TSD if downloaded
    tsd_summary = None
    if (BASIL_1B_TSD_LOCAL / "model.safetensors").exists():
        print("\n=== Stage A: Basil-1B-TSD verification ===", flush=True)
        cfg_tsd = BasilRuntimeConfig(
            ckpt_or_repo=str(BASIL_1B_TSD_LOCAL),
            revision=BASIL_1B_TSD_REV,
            device="cuda",
            dtype="bf16",
            max_seq=512,
            dynamic_cache=True,
        )
        inf_tsd, load_tsd_s, meta_tsd = load_basil_native(cfg_tsd)
        tsd_modes = {}
        for mode in ("stepwise", "prefix_eb", "gated_of"):
            reset_vram_peaks(inf_tsd.device)
            eng_t = PyTorchBlockEngine(inf_tsd, max_seq=512, dynamic_cache=True, dtype=torch.bfloat16)
            txt_t, _, prof_t = run_mode_generation(
                eng_t,
                demo_prompt,
                mode=mode,
                max_new_tokens=128,
                think=True,
                seed=42,
                load_time_s=load_tsd_s,
                checkpoint="Rhine-AI/basil-1b-tsd",
                revision=BASIL_1B_TSD_REV,
            )
            tsd_modes[mode] = {"profile": prof_t.to_dict(), "output_text": txt_t}
            print(
                f"  TSD mode={mode:10s}: tok={prof_t.generated_tokens:3d} | fwd={prof_t.forward_passes:3d} | "
                f"tps={prof_t.tokens_per_second:5.1f} | tpf={prof_t.tokens_per_forward:.2f} | peak_alloc={prof_t.memory.peak_vram_allocated_mib:.1f} MiB",
                flush=True,
            )
            del eng_t
            gc.collect()
            torch.cuda.empty_cache()
        tsd_summary = {"load_time_s": round(load_tsd_s, 3), "load_meta": meta_tsd, "modes": tsd_modes}
        del inf_tsd
        gc.collect()
        torch.cuda.empty_cache()

    receipt = {
        "stage": "A_and_B",
        "load_time_s": round(load_s, 3),
        "load_meta": load_meta,
        "parameter_sharing": sharing,
        "parity": parity,
        "stage_a_records": stage_a_records,
        "stage_b_summary": loop_summary,
        "tsd_verification": tsd_summary,
    }
    (OUT_ROOT / "stage_a_b_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print("\n=== Stage A & B complete! Wrote stage_a_b_receipt.json and loop_metrics.jsonl ===", flush=True)


if __name__ == "__main__":
    main()
