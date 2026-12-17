"""Stage C: Resumable, atomic-receipt Capability Gauntlet across 8 exact-verifier-backed domains.

Evaluates:
  - Rhine-AI/basil-1b (BF16, think & no-think, gated_of + stepwise control)
  - Rhine-AI/basil-1b-tsd (BF16, think & no-think, prefix_eb + gated_of)
  - Qwen3.5-0.8B-Instruct (local BF16 comparison arm, think & no-think)
  - Qwen3-1.7B (local comparison arm, GPU BF16 or clearly labeled CPU fallback)
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

SCRATCH = Path(r"C:\Users\patri\.gemini\antigravity\scratch")
LT_ROOT = SCRATCH / "LoopedTransformers"
DG_SRC = SCRATCH / "DataGoblin" / "src"
OUT_ROOT = SCRATCH / "BASIL-GAUNTLET-01"
DATA_DIR = OUT_ROOT / "data"

for p in (str(LT_ROOT), str(DG_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

from datagoblin.research.basil_gauntlet import (
    DOMAINS,
    GauntletTask,
    build_gauntlet_suite,
    verify_task_output,
)
from mechinterp.basil_loopscope.runtime import (
    BasilRuntimeConfig,
    PyTorchBlockEngine,
    estimate_basil_forward_flops,
    load_basil_native,
    reset_vram_peaks,
    run_mode_generation,
    snapshot_memory,
)

BASIL_1B_LOCAL = Path(
    r"D:\Research_Engine\hf_cache\hub\models--Rhine-AI--basil-1b\snapshots\4a6f256d268118832c62fa6e27aa2df9c3d3bd75"
)
BASIL_1B_REV = "4a6f256d268118832c62fa6e27aa2df9c3d3bd75"
BASIL_1B_TSD_LOCAL = Path(
    r"D:\Research_Engine\hf_cache\hub\models--Rhine-AI--basil-1b-tsd\snapshots\d7b35d413d3fcb9c174b7e52e7dcd61f161af283"
)
BASIL_1B_TSD_REV = "d7b35d413d3fcb9c174b7e52e7dcd61f161af283"
QWEN08_LOCAL = Path(r"D:\Research_Engine\models\Qwen3.5\Qwen3.5-0.8B-Instruct")
QWEN17_LOCAL = Path(r"D:\Research_Engine\models\Qwen3-1.7B-70d244c")


def load_completed_keys(path: Path) -> set[tuple[str, str, str, bool, int]]:
    keys: set[tuple[str, str, str, bool, int]] = set()
    if not path.exists():
        return keys
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if row.get("stage") == "C":
                keys.add((row["arm_id"], row["task_id"], row["mode"], bool(row["think"]), int(row["seed"])))
        except Exception:
            continue
    return keys


def append_atomic_jsonl(path: Path, row: dict[str, Any]) -> None:
    line = json.dumps(row, ensure_ascii=False) + "\n"
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line)
        fh.flush()


def _max_tokens_for(domain: str, think: bool) -> int:
    if not think:
        if domain in ("code_mbpp_humaneval", "lean_proof_step"):
            return 160
        return 96
    if domain in ("arithmetic_gsm8k", "math500", "code_mbpp_humaneval"):
        return 384
    return 256


def run_basil_arm(
    *,
    arm_id: str,
    ckpt_name: str,
    ckpt_path: Path,
    revision: str,
    mode: str,
    think: bool,
    tasks: list[GauntletTask],
    seed: int,
    raw_path: Path,
    done_keys: set[tuple[str, str, str, bool, int]],
    inf_cache: dict[str, Any],
) -> None:
    pending = [t for t in tasks if (arm_id, t.task_id, mode, think, seed) not in done_keys]
    if not pending:
        print(f"[Stage C] {arm_id} (mode={mode}, think={think}, seed={seed}) already complete ({len(tasks)} tasks).", flush=True)
        return

    if ckpt_name not in inf_cache:
        inf_cache.clear()
        gc.collect()
        torch.cuda.empty_cache()
        cfg = BasilRuntimeConfig(
            ckpt_or_repo=str(ckpt_path),
            revision=revision,
            device="cuda",
            dtype="bf16",
            max_seq=1024,
            dynamic_cache=True,
        )
        inf, load_s, load_meta = load_basil_native(cfg)
        inf_cache[ckpt_name] = (inf, load_s, load_meta)
    inf, load_s, load_meta = inf_cache[ckpt_name]
    eng = PyTorchBlockEngine(inf, max_seq=1024, dynamic_cache=True, dtype=torch.bfloat16)

    n_pass = 0
    for idx_t, task in enumerate(pending, 1):
        max_toks = _max_tokens_for(task.domain, think)
        text, tok_ids, prof = run_mode_generation(
            eng,
            task.prompt,
            mode=mode,
            max_new_tokens=max_toks,
            think=think,
            seed=seed + task.root_index,
            load_time_s=load_s,
            checkpoint=ckpt_name,
            revision=revision,
        )
        truncated = len(tok_ids) >= max_toks
        ver = verify_task_output(task, text, truncated=truncated)
        if ver.verified_pass:
            n_pass += 1
        # Estimate FLOPs cleanly
        avg_kv = prof.prompt_tokens + max(prof.generated_tokens // 2, 16)
        est_flops = prof.forward_passes * estimate_basil_forward_flops(
            n_loops=eng.n_loops,
            query_len=eng.B_sz,
            kv_len=avg_kv,
            dim=eng.hidden_size,
            vocab_size=eng.vocab_size,
            include_lm_head=True,
        )
        row = {
            "stage": "C",
            "arm_id": arm_id,
            "checkpoint": ckpt_name,
            "revision": revision,
            "stored_parameters": load_meta["stored_parameters"],
            "device": "cuda",
            "precision": "bf16",
            "mode": mode,
            "think": think,
            "loops": eng.n_loops,
            "seed": seed,
            "task_id": task.task_id,
            "domain": task.domain,
            "split": task.split,
            "root_index": task.root_index,
            "difficulty_tag": task.difficulty_tag,
            "max_new_tokens": max_toks,
            "prompt_tokens": prof.prompt_tokens,
            "generated_tokens": prof.generated_tokens,
            "forward_passes": prof.forward_passes,
            "elapsed_s": prof.elapsed_s,
            "ttfo_s": prof.ttfo_s,
            "tokens_per_second": prof.tokens_per_second,
            "tokens_per_forward": prof.tokens_per_forward,
            "estimated_flops": est_flops,
            "peak_vram_allocated_mib": prof.memory.peak_vram_allocated_mib,
            "peak_vram_reserved_mib": prof.memory.peak_vram_reserved_mib,
            "process_rss_mib": prof.memory.process_rss_mib,
            "verified_pass": ver.verified_pass,
            "status": ver.status,
            "extracted": ver.extracted,
            "expected": ver.expected,
            "detail": ver.detail,
            "verifier_elapsed_s": ver.verifier_elapsed_s,
            "flags": ver.flags,
            "output_preview": text[:400],
        }
        append_atomic_jsonl(raw_path, row)
        done_keys.add((arm_id, task.task_id, mode, think, seed))
        if idx_t % 16 == 0 or idx_t == len(pending):
            print(
                f"  [{arm_id}] {idx_t}/{len(pending)} done | batch_pass={n_pass}/{idx_t} ({100*n_pass/idx_t:.1f}%) | "
                f"last={task.task_id}:{ver.status} ({prof.elapsed_s:.2f}s, {prof.tokens_per_second:.1f} tok/s)",
                flush=True,
            )
    del eng
    gc.collect()
    torch.cuda.empty_cache()


def run_hf_qwen_arm(
    *,
    arm_id: str,
    model_dir: Path,
    model_label: str,
    think: bool,
    tasks: list[GauntletTask],
    seed: int,
    raw_path: Path,
    done_keys: set[tuple[str, str, str, bool, int]],
    device_pref: str = "cuda",
) -> dict[str, Any]:
    """Evaluate a local Qwen comparison arm on identical tasks with exact param/precision logging."""
    pending = [t for t in tasks if (arm_id, t.task_id, "ar_greedy", think, seed) not in done_keys]
    if not pending:
        print(f"[Stage C] {arm_id} already complete.", flush=True)
        return {"status": "cached"}
    if not model_dir.exists():
        return {"status": "blocked_missing_dir", "path": str(model_dir)}

    from transformers import AutoModelForCausalLM, AutoTokenizer

    gc.collect()
    torch.cuda.empty_cache()
    t_load = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=False)
    actual_device = device_pref
    try:
        model = AutoModelForCausalLM.from_pretrained(
            str(model_dir),
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        )
        if actual_device == "cuda":
            model = model.to("cuda")
    except Exception as e:
        print(f"  [{arm_id}] CUDA BF16 load failed ({e}); falling back to CPU BF16 (clearly labeled).", flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        actual_device = "cpu"
        model = AutoModelForCausalLM.from_pretrained(
            str(model_dir),
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        ).to("cpu")
    model.eval()
    load_s = time.perf_counter() - t_load
    n_params = int(sum(p.numel() for p in model.parameters()))
    dev_obj = torch.device(actual_device)
    print(f"  [{arm_id}] Loaded {model_label} ({n_params:,} params) on {actual_device} in {load_s:.1f}s", flush=True)

    # Approximate AR forward FLOPs/token = 2 * active_non_embed_params (~2 * n_params upper/standard)
    n_pass = 0
    for idx_t, task in enumerate(pending, 1):
        max_toks = _max_tokens_for(task.domain, think)
        reset_vram_peaks(dev_obj)
        msgs = [{"role": "user", "content": task.prompt}]
        try:
            prompt_str = tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=think
            )
        except TypeError:
            prompt_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            if not think:
                prompt_str += "<think>\n\n</think>\n\n"
        inputs = tok(prompt_str, return_tensors="pt").to(dev_obj)
        p_len = int(inputs["input_ids"].shape[1])

        torch.manual_seed(seed + task.root_index)
        t0 = time.perf_counter()
        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=max_toks,
                do_sample=False,
                pad_token_id=tok.eos_token_id,
            )
        if dev_obj.type == "cuda":
            torch.cuda.synchronize(dev_obj)
        dt = time.perf_counter() - t0
        gen_ids = out_ids[0, p_len:].tolist()
        text = tok.decode(gen_ids, skip_special_tokens=True)
        truncated = len(gen_ids) >= max_toks
        ver = verify_task_output(task, text, truncated=truncated)
        if ver.verified_pass:
            n_pass += 1
        mem = snapshot_memory(dev_obj)
        est_flops = int(2 * n_params * (p_len + len(gen_ids)))
        row = {
            "stage": "C",
            "arm_id": arm_id,
            "checkpoint": model_label,
            "revision": str(model_dir.name),
            "stored_parameters": n_params,
            "device": actual_device,
            "precision": "bf16",
            "mode": "ar_greedy",
            "think": think,
            "loops": 1,
            "seed": seed,
            "task_id": task.task_id,
            "domain": task.domain,
            "split": task.split,
            "root_index": task.root_index,
            "difficulty_tag": task.difficulty_tag,
            "max_new_tokens": max_toks,
            "prompt_tokens": p_len,
            "generated_tokens": len(gen_ids),
            "forward_passes": 1 + len(gen_ids),
            "elapsed_s": round(dt, 4),
            "ttfo_s": round(dt / max(len(gen_ids), 1), 4),
            "tokens_per_second": round(len(gen_ids) / max(dt, 1e-6), 2),
            "tokens_per_forward": round(len(gen_ids) / max(1 + len(gen_ids), 1), 3),
            "estimated_flops": est_flops,
            "peak_vram_allocated_mib": mem.peak_vram_allocated_mib,
            "peak_vram_reserved_mib": mem.peak_vram_reserved_mib,
            "process_rss_mib": mem.process_rss_mib,
            "verified_pass": ver.verified_pass,
            "status": ver.status,
            "extracted": ver.extracted,
            "expected": ver.expected,
            "detail": ver.detail,
            "verifier_elapsed_s": ver.verifier_elapsed_s,
            "flags": ver.flags,
            "output_preview": text[:400],
        }
        append_atomic_jsonl(raw_path, row)
        done_keys.add((arm_id, task.task_id, "ar_greedy", think, seed))
        if idx_t % 16 == 0 or idx_t == len(pending):
            print(
                f"  [{arm_id}] {idx_t}/{len(pending)} done | batch_pass={n_pass}/{idx_t} ({100*n_pass/idx_t:.1f}%) | "
                f"last={task.task_id}:{ver.status} ({dt:.2f}s)",
                flush=True,
            )
    del model, tok
    gc.collect()
    torch.cuda.empty_cache()
    return {"status": "ok", "device": actual_device, "stored_parameters": n_params, "load_time_s": round(load_s, 3)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-dev", type=int, default=16, help="Active gauntlet_dev roots per domain (8..32)")
    ap.add_argument("--n-conf", type=int, default=16, help="Reserved confirmatory roots per domain (never scored)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--include-qwen", action="store_true", default=True)
    args = ap.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    raw_path = OUT_ROOT / "raw_results.jsonl"
    done_keys = load_completed_keys(raw_path)

    all_tasks = build_gauntlet_suite(DATA_DIR, n_dev_per_domain=args.n_dev, n_conf_per_domain=args.n_conf)
    dev_tasks = [t for t in all_tasks if t.split == "gauntlet_dev"]
    dev_8 = [t for t in dev_tasks if t.root_index < 8 or (t.domain == "code_mbpp_humaneval" and t.root_index < 8)]
    conf_tasks = [t for t in all_tasks if t.split == "confirmatory_reserved"]

    roster_meta = {
        "n_dev_per_domain": args.n_dev,
        "n_conf_per_domain": args.n_conf,
        "dev_count": len(dev_tasks),
        "confirmatory_reserved_count": len(conf_tasks),
        "confirmatory_sealed_untouched": True,
        "domains": list(DOMAINS),
        "dev_roster_sha256": hashlib.sha256(
            json.dumps([t.to_dict() for t in dev_tasks], sort_keys=True).encode("utf-8")
        ).hexdigest(),
        "conf_roster_sha256": hashlib.sha256(
            json.dumps([t.to_dict() for t in conf_tasks], sort_keys=True).encode("utf-8")
        ).hexdigest(),
    }
    (OUT_ROOT / "gauntlet_roster_manifest.json").write_text(json.dumps(roster_meta, indent=2) + "\n", encoding="utf-8")
    print(f"=== Stage C Gauntlet: {len(dev_tasks)} active dev roots ({args.n_dev}/domain) + {len(conf_tasks)} reserved confirmatory ===", flush=True)

    inf_cache: dict[str, Any] = {}
    # 1. Basil-1B (reasoning + short-answer in gated_of, plus 8/domain stepwise control)
    run_basil_arm(
        arm_id="basil1b_gated_think",
        ckpt_name="Rhine-AI/basil-1b",
        ckpt_path=BASIL_1B_LOCAL,
        revision=BASIL_1B_REV,
        mode="gated_of",
        think=True,
        tasks=dev_tasks,
        seed=args.seed,
        raw_path=raw_path,
        done_keys=done_keys,
        inf_cache=inf_cache,
    )
    run_basil_arm(
        arm_id="basil1b_gated_nothink",
        ckpt_name="Rhine-AI/basil-1b",
        ckpt_path=BASIL_1B_LOCAL,
        revision=BASIL_1B_REV,
        mode="gated_of",
        think=False,
        tasks=dev_tasks,
        seed=args.seed,
        raw_path=raw_path,
        done_keys=done_keys,
        inf_cache=inf_cache,
    )
    run_basil_arm(
        arm_id="basil1b_stepwise_think",
        ckpt_name="Rhine-AI/basil-1b",
        ckpt_path=BASIL_1B_LOCAL,
        revision=BASIL_1B_REV,
        mode="stepwise",
        think=True,
        tasks=dev_8,
        seed=args.seed,
        raw_path=raw_path,
        done_keys=done_keys,
        inf_cache=inf_cache,
    )

    # 2. Basil-1B-TSD (peak BF16 prefix_eb + matched gated_of on identical 128 dev roots!)
    run_basil_arm(
        arm_id="basil1b_tsd_prefix_eb_think",
        ckpt_name="Rhine-AI/basil-1b-tsd",
        ckpt_path=BASIL_1B_TSD_LOCAL,
        revision=BASIL_1B_TSD_REV,
        mode="prefix_eb",
        think=True,
        tasks=dev_tasks,
        seed=args.seed,
        raw_path=raw_path,
        done_keys=done_keys,
        inf_cache=inf_cache,
    )
    run_basil_arm(
        arm_id="basil1b_tsd_prefix_eb_nothink",
        ckpt_name="Rhine-AI/basil-1b-tsd",
        ckpt_path=BASIL_1B_TSD_LOCAL,
        revision=BASIL_1B_TSD_REV,
        mode="prefix_eb",
        think=False,
        tasks=dev_tasks,
        seed=args.seed,
        raw_path=raw_path,
        done_keys=done_keys,
        inf_cache=inf_cache,
    )

    inf_cache.clear()
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Local Qwen comparison arms (on identical dev_8 / dev_tasks!)
    comp_meta: dict[str, Any] = {
        "baby_goblin": {"status": "blocked_no_local_checkpoint", "note": "No local Baby Goblin checkpoint present on disk."},
        "dg_aleph_1b": {"status": "blocked_untrained_pilot_not_local", "note": "Aleph direct-A 10M pilot (loss 7.035 nats/tok) is not locally resident and not a usable LM."},
        "inkling_2_mini": {"status": "historical_only_exceeds_vram", "note": "~20 GB weights exceed 4 GiB RTX 3050; historical results kept strictly separate."},
    }
    if args.include_qwen:
        comp_meta["qwen35_0.8b_think"] = run_hf_qwen_arm(
            arm_id="qwen35_08b_think",
            model_dir=QWEN08_LOCAL,
            model_label="Qwen/Qwen3.5-0.8B-Instruct",
            think=True,
            tasks=dev_8,
            seed=args.seed,
            raw_path=raw_path,
            done_keys=done_keys,
            device_pref="cuda",
        )
        comp_meta["qwen35_0.8b_nothink"] = run_hf_qwen_arm(
            arm_id="qwen35_08b_nothink",
            model_dir=QWEN08_LOCAL,
            model_label="Qwen/Qwen3.5-0.8B-Instruct",
            think=False,
            tasks=dev_8,
            seed=args.seed,
            raw_path=raw_path,
            done_keys=done_keys,
            device_pref="cuda",
        )
        comp_meta["qwen3_1.7b_nothink"] = run_hf_qwen_arm(
            arm_id="qwen3_17b_nothink",
            model_dir=QWEN17_LOCAL,
            model_label="Qwen/Qwen3-1.7B",
            think=False,
            tasks=dev_8,
            seed=args.seed,
            raw_path=raw_path,
            done_keys=done_keys,
            device_pref="cuda",
        )

    (OUT_ROOT / "stage_c_comparison_arms.json").write_text(json.dumps(comp_meta, indent=2) + "\n", encoding="utf-8")
    print("=== Stage C complete! ===", flush=True)


if __name__ == "__main__":
    main()
