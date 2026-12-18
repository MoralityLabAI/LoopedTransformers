"""Reproducible local RTX 3050 trainer for LT-RLENS-01 matched controls.

Trains missing LOOPSCOPE (answer-only lam=0 and intermediate-supervised lam>0),
variable-horizon fixed-target LoopedChase, width/param-matched UntiedChase, and
CodaChase controls using the exact `make_batch` generator and AdamW recipe from
`research_gym.scripts.loopscope_toy`. Checkpoints are saved strictly outside
committed git trees (e.g., `tmp/trained_ckpts/`) while lightweight JSON training
receipts with SHA-256 hashes are written to `experiments/lt_rlens_01/`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from research_gym.scripts.loopscope_toy import LoopedChase, make_batch, count_params, power_limit_watts
from research_gym.scripts.rlens3050_models import UntiedChase, CodaChase


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def lr_at(step: int, steps: int, lr: float, warm: int) -> float:
    if step < warm:
        return lr * (step + 1) / warm
    p = (step - warm) / max(1, steps - warm)
    return lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * p)))


def train_model(args) -> dict:
    dev = args.device
    torch.manual_seed(args.seed)
    if dev.startswith("cuda"):
        torch.cuda.manual_seed_all(args.seed)
        torch.cuda.reset_peak_memory_stats()

    arch = args.arch
    if arch == "LoopedChase":
        model = LoopedChase(args.n_nodes, args.d, args.layers, args.heads).to(dev)
    elif arch == "UntiedChase":
        model = UntiedChase(args.n_nodes, args.d, args.layers, args.heads, args.loops).to(dev)
    elif arch == "CodaChase":
        model = CodaChase(
            args.n_nodes, args.d, args.prelude_layers, args.core_layers, args.coda_layers, args.heads
        ).to(dev)
    else:
        raise ValueError(f"unknown arch: {arch}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.98))
    multibudget = [int(x) for x in args.multibudget.split(",")] if args.multibudget else None
    fixed_depth = not bool(multibudget) and args.fixed_depth

    cfg = {
        "arch": arch,
        "name": args.name,
        "n_nodes": args.n_nodes,
        "d": args.d,
        "layers": args.layers,
        "heads": args.heads,
        "prelude_layers": args.prelude_layers if arch == "CodaChase" else 0,
        "core_layers": args.core_layers if arch == "CodaChase" else args.layers,
        "coda_layers": args.coda_layers if arch == "CodaChase" else 0,
        "max_train_depth": args.max_train_depth,
        "loops": args.loops,
        "max_loops": args.loops,
        "fixed_depth": fixed_depth,
        "multibudget": multibudget,
        "lam": args.lam,
        "seed": args.seed,
        "steps": args.steps,
        "batch": args.batch,
        "lr": args.lr,
        "warmup": args.warmup,
        "curriculum_frac": args.curriculum_frac,
    }

    K = args.max_train_depth
    T = args.loops
    B = args.batch
    t0 = time.perf_counter()
    recent_losses = []
    # Fixed independent validation batch (seed far from dev/fit root_base 202612130000)
    val_seed = 777000 + args.seed * 97
    if multibudget:
        val_depth = torch.full((256,), 2, dtype=torch.long)
        val_x, val_hops = make_batch(args.n_nodes, 256, val_seed, max(multibudget), val_depth)
    else:
        val_depth = None if fixed_depth else torch.full((256,), K, dtype=torch.long)
        val_x, val_hops = make_batch(args.n_nodes, 256, val_seed, max(K, T), val_depth)
    val_x, val_hops = val_x.to(dev), val_hops.to(dev)

    model.train()
    eval_history = []
    for step in range(args.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, args.steps, args.lr, args.warmup)

        if multibudget:
            g_rng = torch.Generator().manual_seed(args.seed * 7_000_033 + step)
            T_step = multibudget[int(torch.randint(0, len(multibudget), (), generator=g_rng))]
            k_hi = min(K, T_step)
            depth = torch.randint(1, k_hi + 1, (B,), generator=g_rng)
            tokens, hops = make_batch(args.n_nodes, B, args.seed * 1_000_003 + step, T_step, depth)
            tokens, hops, depth = tokens.to(dev), hops.to(dev), depth.to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16) if dev.startswith("cuda") else torch.autocast("cpu", enabled=False):
                states = model(tokens, T_step)
                logits = model.readout(states).float()
            j = torch.arange(1, T_step + 1, device=dev)[:, None]
            target = hops.t().gather(0, (torch.minimum(j, depth[None]) - 1).expand(T_step, B))
            ce = F.cross_entropy(logits.reshape(-1, args.n_nodes), target.reshape(-1), reduction="none").view(T_step, B)
            w = torch.where(j == T_step, torch.ones_like(ce), args.lam * torch.ones_like(ce))
            loss = (w * ce).sum(0).mean()
        else:
            if fixed_depth:
                # Optional smooth depth curriculum for lam=0 convergence at deep T:
                # ramp target loop/hop from 2 to T during curriculum_frac if requested.
                if args.curriculum_frac > 0:
                    frac = min(1.0, step / max(1.0, args.curriculum_frac * args.steps))
                    T_step = 2 + int((T - 2) * frac)
                else:
                    T_step = T
                depth = torch.full((B,), T_step, dtype=torch.long)
                tokens, hops = make_batch(args.n_nodes, B, args.seed * 1_000_003 + step, T_step, None)
            else:
                T_step = T
                g_rng = torch.Generator().manual_seed(args.seed * 7_000_033 + step)
                kmax = K if args.curriculum_frac <= 0 else 1 + int((K - 1) * min(1.0, step / (args.curriculum_frac * args.steps)))
                depth = torch.randint(1, kmax + 1, (B,), generator=g_rng)
                tokens, hops = make_batch(args.n_nodes, B, args.seed * 1_000_003 + step, T_step, depth)
            tokens, hops, depth = tokens.to(dev), hops.to(dev), depth.to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16) if dev.startswith("cuda") else torch.autocast("cpu", enabled=False):
                if isinstance(model, CodaChase):
                    states = model(tokens, T_step, return_coda_states=(args.lam > 0))
                else:
                    states = model(tokens, T_step)
                logits = model.readout(states).float()
            j = torch.arange(1, T_step + 1, device=dev)[:, None]
            target = hops.t().gather(0, (torch.minimum(j, depth[None]) - 1).expand(T_step, B))
            ce = F.cross_entropy(logits.reshape(-1, args.n_nodes), target.reshape(-1), reduction="none").view(T_step, B)
            w = torch.where(j == T_step, torch.ones_like(ce), args.lam * torch.ones_like(ce))
            loss = (w * ce).sum(0).mean()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if (step + 1) % 50 == 0:
            recent_losses.append(float(loss.item()))

        if (step + 1) % args.log_every == 0 or (step + 1) == args.steps:
            model.eval()
            with torch.no_grad():
                if multibudget:
                    accs = {}
                    for tb in multibudget:
                        with torch.autocast("cuda", dtype=torch.bfloat16) if dev.startswith("cuda") else torch.autocast("cpu", enabled=False):
                            vl = model.readout(model(val_x, tb)[-1]).float()
                        accs[str(tb)] = float((vl.argmax(-1) == val_hops[:, 1]).float().mean())
                    val_acc = min(accs.values())
                    print(f"[{args.name}] step {step+1}/{args.steps} loss={loss.item():.4f} val_accs(k=2)={accs} ({time.perf_counter()-t0:.1f}s)", flush=True)
                    eval_history.append({"step": step + 1, "loss": float(loss.item()), "val_accs": accs})
                else:
                    with torch.autocast("cuda", dtype=torch.bfloat16) if dev.startswith("cuda") else torch.autocast("cpu", enabled=False):
                        vl = model.readout(model(val_x, T)[-1]).float()
                    val_acc = float((vl.argmax(-1) == val_hops[:, K - 1]).float().mean())
                    print(f"[{args.name}] step {step+1}/{args.steps} loss={loss.item():.4f} val_acc={val_acc:.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)
                    eval_history.append({"step": step + 1, "loss": float(loss.item()), "val_acc": val_acc})
            model.train()
            if dev.startswith("cuda"):
                pl = power_limit_watts()
                if pl is not None and pl < 40.0:
                    raise RuntimeError(f"GPU power cap {pl}W < 40W")
            if args.early_stop_acc > 0 and step + 1 >= args.min_steps and val_acc >= args.early_stop_acc and loss.item() < 0.02:
                print(f"[{args.name}] early stop reached at step {step+1} (val_acc={val_acc:.4f}, loss={loss.item():.5f})", flush=True)
                cfg["steps_executed"] = step + 1
                break
    else:
        cfg["steps_executed"] = args.steps

    wall = time.perf_counter() - t0
    model.eval()
    ckpt_path = Path(args.ckpt_out)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": {k: v.cpu() for k, v in model.state_dict().items()}, "cfg": cfg}, ckpt_path)

    peak_alloc = torch.cuda.max_memory_allocated() / 2**20 if dev.startswith("cuda") else None
    peak_res = torch.cuda.max_memory_reserved() / 2**20 if dev.startswith("cuda") else None
    receipt = {
        "name": args.name,
        "arch": arch,
        "config": cfg,
        "params": count_params(model),
        "wall_seconds": round(wall, 3),
        "peak_allocated_mib": round(peak_alloc, 3) if peak_alloc is not None else None,
        "peak_reserved_mib": round(peak_res, 3) if peak_res is not None else None,
        "final_loss_mean": float(np.mean(recent_losses[-10:])) if recent_losses else None,
        "eval_history": eval_history,
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": sha256_file(ckpt_path),
        "torch": torch.__version__,
        "device": dev,
    }
    if args.receipt_out:
        rpath = Path(args.receipt_out)
        rpath.parent.mkdir(parents=True, exist_ok=True)
        rpath.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--arch", choices=("LoopedChase", "UntiedChase", "CodaChase"), default="LoopedChase")
    p.add_argument("--ckpt-out", required=True)
    p.add_argument("--receipt-out", default=None)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--n-nodes", type=int, default=16)
    p.add_argument("--d", type=int, default=128)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--prelude-layers", type=int, default=1)
    p.add_argument("--core-layers", type=int, default=2)
    p.add_argument("--coda-layers", type=int, default=2)
    p.add_argument("--max-train-depth", type=int, default=8)
    p.add_argument("--loops", type=int, default=8)
    p.add_argument("--fixed-depth", action="store_true")
    p.add_argument("--multibudget", default=None, help="comma-separated terminal loop budgets, e.g. 2,4,8,16")
    p.add_argument("--lam", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--steps", type=int, default=8000)
    p.add_argument("--min-steps", type=int, default=1500)
    p.add_argument("--early-stop-acc", type=float, default=0.995)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--warmup", type=int, default=250)
    p.add_argument("--curriculum-frac", type=float, default=0.0)
    p.add_argument("--log-every", type=int, default=500)
    train_model(p.parse_args())


if __name__ == "__main__":
    main()
