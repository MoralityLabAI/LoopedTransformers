"""Stage B: Native capability evaluation runner for Voltron 1.2 Mini (and optional 1.1 Mini)."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from stage_a_profile import fast_ngram_init, gpu_mem_info_mb, patch_lfm3_cache_kwarg, proc_ram_mb
from stage_b_roster import VERIFIERS, build_roster

PINNED_REPO = "Akahsizrr/voltron-1.2-mini"
PINNED_REV = "431f1a60399517f28948114cc4e4655f73cda537"


def count_thinking_tokens(tokenizer, out_ids: list[int]) -> tuple[int, int]:
    """Return (reasoning_tokens, answer_tokens) split at `</think>` token if present."""
    end_think_ids = tokenizer.encode("</think>", add_special_tokens=False)
    if len(end_think_ids) == 1:
        tid = end_think_ids[0]
        if tid in out_ids:
            idx = out_ids.index(tid)
            return idx + 1, len(out_ids) - (idx + 1)
    # Fallback via text search
    txt = tokenizer.decode(out_ids, skip_special_tokens=False)
    if "</think>" in txt:
        pre, _ = txt.split("</think>", 1)
        r_toks = len(tokenizer.encode(pre + "</think>", add_special_tokens=False))
        return r_toks, max(0, len(out_ids) - r_toks)
    return 0, len(out_ids)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=Path, default=Path(r"D:\models\voltron-1.2-mini"))
    p.add_argument("--table-device", default="cpu", choices=("cpu", "cuda", "none"))
    p.add_argument("--max-new-tokens", type=int, default=1536)
    p.add_argument("--enable-thinking", action="store_true", default=True)
    p.add_argument("--no-thinking", dest="enable_thinking", action="store_false")
    p.add_argument("--domains", nargs="*", default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--seed", type=int, default=20261207)
    p.add_argument("--disable-triton-conv", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    if args.disable_triton_conv:
        sys.modules["triton"] = None  # type: ignore[assignment]

    roster = build_roster(seed=args.seed)
    if args.domains:
        roster = [r for r in roster if r["domain"] in set(args.domains)]
    if args.limit:
        roster = roster[: args.limit]

    if str(args.model_dir) not in sys.path:
        sys.path.insert(0, str(args.model_dir))
    has_ngram = (args.model_dir / "voltron_ngram.py").exists() and args.table_device != "none"

    t_load0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir), trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(args.model_dir), dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True
    )
    if has_ngram:
        from voltron_ngram import load_ngram_mmap_dir, reset_ngram_caches

        with fast_ngram_init(True):
            load_ngram_mmap_dir(model, str(args.model_dir / "ngram_mmap"), table_device=args.table_device)
    else:
        reset_ngram_caches = lambda m: None
    patch_lfm3_cache_kwarg(model)
    model.eval()
    load_s = round(time.perf_counter() - t_load0, 3)

    cfg_obj = {
        "model_dir": str(args.model_dir),
        "repo": PINNED_REPO,
        "revision": PINNED_REV,
        "table_device": args.table_device,
        "has_ngram": has_ngram,
        "max_new_tokens": args.max_new_tokens,
        "enable_thinking": args.enable_thinking,
        "greedy": True,
        "seed": args.seed,
    }
    cfg_sha256 = hashlib.sha256(json.dumps(cfg_obj, sort_keys=True).encode()).hexdigest()

    records = []
    done_ids = set()
    if args.resume and args.out.exists():
        prev = json.loads(args.out.read_text(encoding="utf-8"))
        records = prev.get("records", [])
        done_ids = {r["id"] for r in records}
        print(f"Resuming with {len(done_ids)} completed items from {args.out}", flush=True)
    for idx, item in enumerate(roster):
        if item["id"] in done_ids:
            continue
        messages = [{"role": "user", "content": item["prompt"]}]
        rendered = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=args.enable_thinking
        )
        inputs = tokenizer(rendered, return_tensors="pt", add_special_tokens=False).to(model.device)
        prompt_len = int(inputs["input_ids"].shape[1])

        torch.cuda.reset_peak_memory_stats(0)
        torch.cuda.synchronize()
        reset_ngram_caches(model)
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                use_cache=True,
            )
            torch.cuda.synchronize()
        latency_s = time.perf_counter() - t0
        gen_ids = out[0][prompt_len:].tolist()
        resp_text = tokenizer.decode(gen_ids, skip_special_tokens=False)
        reason_toks, ans_toks = count_thinking_tokens(tokenizer, gen_ids)

        ok, vmsg = VERIFIERS[item["domain"]](resp_text, item["spec"])
        peak_vram_mb = round(torch.cuda.max_memory_allocated(0) / (1024**2), 2)
        rec = {
            "id": item["id"],
            "domain": item["domain"],
            "source": item["source"],
            "prompt_sha256": item["prompt_sha256"],
            "config_sha256": cfg_sha256,
            "prompt_tokens": prompt_len,
            "output_tokens": len(gen_ids),
            "reasoning_tokens": reason_toks,
            "answer_tokens": ans_toks,
            "latency_s": round(latency_s, 3),
            "tok_per_s": round(len(gen_ids) / max(latency_s, 1e-6), 2),
            "peak_vram_mb": peak_vram_mb,
            "verified": bool(ok),
            "verifier_msg": vmsg,
            "response": resp_text,
        }
        records.append(rec)
        print(f"[{idx+1}/{len(roster)}] {item['id']} ({item['domain']}): ok={ok} toks={len(gen_ids)} (think={reason_toks}) {latency_s:.1f}s | {vmsg}", flush=True)

        # Incremental save
        _write_report(args.out, cfg_obj, cfg_sha256, load_s, records)

    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()


def _write_report(out_path: Path, cfg_obj: dict, cfg_sha256: str, load_s: float, records: list[dict]):
    by_domain = {}
    for d in sorted(set(r["domain"] for r in records)):
        sub = [r for r in records if r["domain"] == d]
        by_domain[d] = {
            "n": len(sub),
            "correct": sum(r["verified"] for r in sub),
            "accuracy": round(sum(r["verified"] for r in sub) / len(sub), 4),
            "mean_output_tokens": round(sum(r["output_tokens"] for r in sub) / len(sub), 1),
            "mean_reasoning_tokens": round(sum(r["reasoning_tokens"] for r in sub) / len(sub), 1),
            "mean_latency_s": round(sum(r["latency_s"] for r in sub) / len(sub), 2),
        }
    by_source = {}
    for s in sorted(set(r["source"] for r in records)):
        sub = [r for r in records if r["source"] == s]
        by_source[s] = {
            "n": len(sub),
            "correct": sum(r["verified"] for r in sub),
            "accuracy": round(sum(r["verified"] for r in sub) / len(sub), 4),
        }
    payload = {
        "config": cfg_obj,
        "config_sha256": cfg_sha256,
        "load_s": load_s,
        "overall": {
            "n": len(records),
            "correct": sum(r["verified"] for r in records),
            "accuracy": round(sum(r["verified"] for r in records) / max(len(records), 1), 4),
            "total_output_tokens": sum(r["output_tokens"] for r in records),
            "total_reasoning_tokens": sum(r["reasoning_tokens"] for r in records),
            "total_latency_s": round(sum(r["latency_s"] for r in records), 2),
        },
        "by_domain": by_domain,
        "by_source": by_source,
        "records": records,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
