"""GPU/CPU trainer for Track B Lean 4 Math scaling ladder (1M -> 200M, flat & looped RLT).

Supports:
- Exact automatic resume from `latest.pt` (for `vramorama --guard-power --restart`)
- `bf16` autocast + fused AdamW + SDPA Flash/CuDNN attention + gradient checkpointing
- Exact UTF-8 bits-per-byte (`bpb`) validation loss independent of tokenizer vocab size
- Separate accounting for `distinct_corpus_tokens` vs `seen_tokens` (eq. epochs)
- Clean wall-time cap (`--max-wall-s`) that always saves `latest.pt` + `summary.json`
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tokenizers import Tokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from model_lean_lm import LeanDecoderLM, LeanLMConfig, PRESETS


def cosine_lr(step: int, total_steps: int, warmup_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    if step >= total_steps:
        return min_lr
    prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


@torch.no_grad()
def eval_val_bpb(
    model: LeanDecoderLM,
    val_arr: np.ndarray,
    seq_len: int,
    batch_size: int,
    device: torch.device,
    use_bf16: bool,
    val_bytes_per_tok: float,
    max_batches: int = 32,
) -> dict[str, float]:
    model.eval()
    n_tok = len(val_arr) - 1
    stride = seq_len * batch_size
    n_possible = max(1, n_tok // stride)
    n_batches = min(max_batches, n_possible)
    # Deterministically spread across the entire val stream (covers tactic, proof, and file!)
    step_off = max(1, (n_tok - seq_len) // max(1, n_batches * batch_size))
    tot_nll = 0.0
    tot_preds = 0
    for bi in range(n_batches):
        xs, ys = [], []
        for si in range(batch_size):
            pos = (bi * batch_size + si) * step_off
            if pos + seq_len + 1 > len(val_arr):
                break
            chunk = val_arr[pos : pos + seq_len + 1]
            xs.append(chunk[:-1])
            ys.append(chunk[1:])
        if not xs:
            break
        x = torch.from_numpy(np.asarray(xs, dtype=np.int64)).to(device, non_blocking=True)
        y = torch.from_numpy(np.asarray(ys, dtype=np.int64)).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16 and device.type == "cuda"):
            _, loss = model(x, y)
        cnt = int(y.numel())
        tot_nll += float(loss.item()) * cnt
        tot_preds += cnt
    mean_nll = tot_nll / max(1, tot_preds)
    bpb = mean_nll / (math.log(2.0) * max(1e-9, val_bytes_per_tok))
    model.train()
    return {"val_loss_nats": round(mean_nll, 5), "val_bpb": round(bpb, 5), "val_pred_toks": tot_preds}


def sample_batch(
    rng: np.random.Generator,
    arr: np.memmap,
    seq_len: int,
    batch_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    max_start = len(arr) - seq_len - 1
    starts = rng.integers(0, max_start, size=batch_size)
    buf = np.empty((batch_size, seq_len + 1), dtype=np.int64)
    for i, s in enumerate(starts):
        buf[i] = arr[s : s + seq_len + 1]
    t = torch.from_numpy(buf).to(device, non_blocking=True)
    return t[:, :-1], t[:, 1:]


def save_ckpt(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", required=True, choices=sorted(PRESETS.keys()))
    ap.add_argument("--corpus-dir", default=r"D:\lean_math_scale_01\data\corpus_v1")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=30_000_000)
    ap.add_argument("--max-wall-s", type=float, default=3600.0)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--keep-latest", action="store_true")
    ap.add_argument("--no-bf16", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    corpus_dir = Path(args.corpus_dir)
    manifest = json.loads((corpus_dir / "corpus_manifest.json").read_text(encoding="utf-8"))

    # Exact bytes-per-token on val stream (re-measured cleanly from val_tokens.bin!)
    train_arr = np.memmap(corpus_dir / "train_tokens.bin", dtype=np.uint16, mode="r")
    val_arr = np.fromfile(corpus_dir / "val_tokens.bin", dtype=np.uint16)
    val_bpt = float(manifest["val_utf8_bytes"]) / max(1, int(manifest["val_tokens"]))
    distinct_tok = int(len(train_arr))

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.device == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    else:
        device = torch.device("cpu")

    use_bf16 = (device.type == "cuda") and (not args.no_bf16) and torch.cuda.is_bf16_supported()
    p_kw = dict(PRESETS[args.preset])
    cfg = LeanLMConfig(
        vocab_size=int(manifest["vocab_size"]),
        max_seq_len=args.seq_len,
        grad_ckpt=args.grad_ckpt,
        **p_kw,
    )
    model = LeanDecoderLM(cfg).to(device)
    n_params = model.n_params()

    # Separate decay vs no-decay parameter groups
    decay_p, nodecay_p = [], []
    seen_ids: set[int] = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen_ids:
            continue
        seen_ids.add(id(p))
        if p.ndim >= 2 and "norm" not in name and "visit_emb" not in name:
            decay_p.append(p)
        else:
            nodecay_p.append(p)
    opt_kw: dict[str, Any] = dict(lr=args.lr, betas=(0.9, 0.95), eps=1e-8)
    if device.type == "cuda":
        opt_kw["fused"] = True
    optimizer = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": args.weight_decay}, {"params": nodecay_p, "weight_decay": 0.0}],
        **opt_kw,
    )

    toks_per_step = args.micro_batch * args.grad_accum * args.seq_len
    total_steps = max(1, math.ceil(args.max_tokens / toks_per_step))
    warmup_steps = max(5, int(total_steps * args.warmup_frac))
    min_lr = args.lr * args.min_lr_ratio

    rng = np.random.default_rng(args.seed)
    start_step = 0
    seen_tokens = 0
    best_val_bpb = float("inf")
    prev_wall_s = 0.0
    history: list[dict[str, Any]] = []

    latest_path = out_dir / "latest.pt"
    best_path = out_dir / "best.pt"
    if latest_path.exists():
        ckpt = torch.load(latest_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = int(ckpt["step"])
        seen_tokens = int(ckpt["seen_tokens"])
        best_val_bpb = float(ckpt.get("best_val_bpb", float("inf")))
        prev_wall_s = float(ckpt.get("wall_s", 0.0))
        if "rng_state" in ckpt:
            rng.bit_generator.state = ckpt["rng_state"]
        print(f"[RESUME] {args.preset} step={start_step}/{total_steps} seen_tok={seen_tokens:,} best_bpb={best_val_bpb:.5f}", flush=True)
    else:
        print(
            f"[START] {args.preset} params={n_params:,} eff_layers={cfg.n_layers*cfg.n_loops} "
            f"device={device} bf16={use_bf16} grad_ckpt={args.grad_ckpt} "
            f"seq={args.seq_len} mb={args.micro_batch} ga={args.grad_accum} tok/step={toks_per_step:,} "
            f"steps={total_steps} target_tok={args.max_tokens:,} distinct_corpus={distinct_tok:,}",
            flush=True,
        )

    # Initial step-0 baseline eval if fresh
    log_path = out_dir / "train_log.jsonl"
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t_run0 = time.perf_counter()

    if start_step == 0:
        ev0 = eval_val_bpb(model, val_arr, args.seq_len, min(args.micro_batch, 8), device, use_bf16, val_bpt)
        rec0 = {"step": 0, "seen_tokens": 0, "wall_s": 0.0, **ev0}
        with log_path.open("a", encoding="utf-8") as lf:
            lf.write(json.dumps(rec0) + "\n")
        history.append(rec0)
        print(f"  step    0 | val_bpb={ev0['val_bpb']:.5f} (loss={ev0['val_loss_nats']:.4f})", flush=True)
        best_val_bpb = ev0["val_bpb"]
        save_ckpt(best_path, {
            "cfg": cfg.to_dict(),
            "preset": args.preset,
            "n_params": n_params,
            "step": 0,
            "seen_tokens": 0,
            "val_bpb": ev0["val_bpb"],
            "model": {k: (v.bfloat16() if v.is_floating_point() else v) for k, v in model.state_dict().items()},
        })

    model.train()
    stop_reason = "completed"
    t_win = time.perf_counter()
    tok_win = 0
    loss_win = 0.0
    n_win = 0

    for step in range(start_step + 1, total_steps + 1):
        lr = cosine_lr(step - 1, total_steps, warmup_steps, args.lr, min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.grad_accum):
            x, y = sample_batch(rng, train_arr, args.seq_len, args.micro_batch, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                _, loss = model(x, y)
                scaled = loss / args.grad_accum
            scaled.backward()
            step_loss += float(loss.item()) / args.grad_accum

        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item())
        optimizer.step()

        seen_tokens += toks_per_step
        tok_win += toks_per_step
        loss_win += step_loss
        n_win += 1

        elapsed_run = time.perf_counter() - t_run0
        total_wall = prev_wall_s + elapsed_run

        if step % args.log_every == 0 or step == total_steps:
            dt = max(1e-6, time.perf_counter() - t_win)
            tps = tok_win / dt
            avg_loss = loss_win / max(1, n_win)
            tr_bpb = avg_loss / (math.log(2.0) * max(1e-9, val_bpt))
            vram_mb = (torch.cuda.max_memory_allocated(device) / (1024**2)) if device.type == "cuda" else 0.0
            rec = {
                "step": step,
                "seen_tokens": seen_tokens,
                "lr": round(lr, 7),
                "train_loss": round(avg_loss, 5),
                "train_bpb_est": round(tr_bpb, 5),
                "grad_norm": round(grad_norm, 3),
                "tok_per_s": round(tps, 1),
                "peak_vram_mb": round(vram_mb, 1),
                "wall_s": round(total_wall, 1),
            }
            with log_path.open("a", encoding="utf-8") as lf:
                lf.write(json.dumps(rec) + "\n")
            print(
                f"  step {step:4d}/{total_steps} | tok={seen_tokens/1e6:6.2f}M | loss={avg_loss:.4f} | "
                f"bpb~{tr_bpb:.3f} | gnorm={grad_norm:.2f} | {tps:,.0f} tok/s | vram={vram_mb:.0f}MB | {total_wall:.0f}s",
                flush=True,
            )
            t_win = time.perf_counter()
            tok_win = 0
            loss_win = 0.0
            n_win = 0

        if step % args.eval_every == 0 or step == total_steps or elapsed_run >= args.max_wall_s:
            ev = eval_val_bpb(model, val_arr, args.seq_len, min(args.micro_batch, 8), device, use_bf16, val_bpt)
            rec_e = {"step": step, "seen_tokens": seen_tokens, "wall_s": round(total_wall, 1), **ev}
            with log_path.open("a", encoding="utf-8") as lf:
                lf.write(json.dumps(rec_e) + "\n")
            history.append(rec_e)
            print(f"  [EVAL] step {step:4d} | tok={seen_tokens/1e6:6.2f}M | val_bpb={ev['val_bpb']:.5f} (best={min(best_val_bpb, ev['val_bpb']):.5f})", flush=True)
            if ev["val_bpb"] < best_val_bpb:
                best_val_bpb = ev["val_bpb"]
                save_ckpt(best_path, {
                    "cfg": cfg.to_dict(),
                    "preset": args.preset,
                    "n_params": n_params,
                    "step": step,
                    "seen_tokens": seen_tokens,
                    "val_bpb": best_val_bpb,
                    "model": {k: (v.bfloat16() if v.is_floating_point() else v) for k, v in model.state_dict().items()},
                })

        if step % args.save_every == 0 or step == total_steps or elapsed_run >= args.max_wall_s:
            save_ckpt(latest_path, {
                "cfg": cfg.to_dict(),
                "preset": args.preset,
                "n_params": n_params,
                "step": step,
                "seen_tokens": seen_tokens,
                "best_val_bpb": best_val_bpb,
                "wall_s": total_wall,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "rng_state": rng.bit_generator.state,
            })

        if elapsed_run >= args.max_wall_s and step < total_steps:
            stop_reason = "wall_time_cap"
            print(f"[STOP] hit max_wall_s={args.max_wall_s} at step={step}/{total_steps}", flush=True)
            break

    final_step = step if total_steps > start_step else start_step
    final_wall = prev_wall_s + (time.perf_counter() - t_run0)
    peak_vram_mb = (torch.cuda.max_memory_allocated(device) / (1024**2)) if device.type == "cuda" else 0.0
    summary = {
        "preset": args.preset,
        "cfg": cfg.to_dict(),
        "n_params": n_params,
        "eff_layers": cfg.n_layers * cfg.n_loops,
        "seed": args.seed,
        "device": str(device),
        "bf16": use_bf16,
        "grad_ckpt": args.grad_ckpt,
        "seq_len": args.seq_len,
        "micro_batch": args.micro_batch,
        "grad_accum": args.grad_accum,
        "tokens_per_step": toks_per_step,
        "distinct_corpus_tokens": distinct_tok,
        "target_tokens": args.max_tokens,
        "seen_tokens": seen_tokens,
        "eq_epochs": round(seen_tokens / max(1, distinct_tok), 4),
        "tokens_per_param": round(seen_tokens / max(1, n_params), 4),
        "steps_done": final_step,
        "total_steps": total_steps,
        "stop_reason": stop_reason,
        "best_val_bpb": round(best_val_bpb, 5),
        "final_val_bpb": history[-1]["val_bpb"] if history else None,
        "wall_s": round(final_wall, 1),
        "mean_tok_per_s": round((seen_tokens - start_step * toks_per_step) / max(1.0, time.perf_counter() - t_run0), 1),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "best_ckpt": str(best_path),
        "best_ckpt_mb": round(best_path.stat().st_size / (1024**2), 2) if best_path.exists() else 0.0,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    # Clean up bulky optimizer state once completed (unless --keep-latest) to preserve D: disk space
    if stop_reason == "completed" and not args.keep_latest and latest_path.exists():
        latest_path.unlink(missing_ok=True)
    print(f"[DONE] {args.preset}: val_bpb={summary['best_val_bpb']:.5f} seen={seen_tokens/1e6:.2f}M wall={summary['wall_s']}s vram={summary['peak_vram_mb']}MB", flush=True)


if __name__ == "__main__":
    main()
