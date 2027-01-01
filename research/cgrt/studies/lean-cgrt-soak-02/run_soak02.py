"""Thin CPU-gym orchestrator for LEAN-CGRT-SOAK-02.

Strictly reuses the canonical `lcgrt` (`ProofNet`, `TacticLM`, `lcgrt.train`,
`lcgrt.branch`, `lcgrt.evaluate`, `lcgrt.certify`) and `ppt_gym`
(`PlasticProofTransformer`, `supervised_loss`) modules without forking a trainer.

Enforces a hard 5 GiB process-tree commit cap and idle priority on Windows via
`lcgrt.ramcap.Job` (and logs resident/commit telemetry every stage).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

STUDY_DIR = Path(__file__).resolve().parent
CANON_DIR = STUDY_DIR.parents[2] / "lean_cgrt_hrm400"
if str(CANON_DIR) not in sys.path:
    sys.path.insert(0, str(CANON_DIR))
if str(STUDY_DIR) not in sys.path:
    sys.path.insert(0, str(STUDY_DIR))

import presets as soak_presets  # noqa: E402
from lcgrt import config as lcgrt_cfg  # noqa: E402
from lcgrt import branch as lcgrt_branch  # noqa: E402
from lcgrt import evaluate as lcgrt_eval  # noqa: E402
from lcgrt import tactic_lm as lcgrt_tlm  # noqa: E402
from lcgrt import train as lcgrt_train  # noqa: E402
from lcgrt.model import count_parameters, flops_per_decision  # noqa: E402
from lcgrt.ramcap import Job, parse_size  # noqa: E402
from ppt_gym.core import PlasticProofTransformer, supervised_loss  # noqa: E402


def _setup_job(ram_cap: str, priority: str, threads: int) -> Job | None:
    os.environ.update(
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS=str(threads),
        MKL_NUM_THREADS=str(threads),
        OPENBLAS_NUM_THREADS=str(threads),
        PYTHONIOENCODING="utf-8",
    )
    torch.set_num_threads(threads)
    if sys.platform == "win32":
        job = Job(parse_size(ram_cap), priority=priority)
        job.assign_self()
        return job
    return None


def _job_telemetry(job: Job | None) -> dict[str, Any]:
    if job is None:
        return {}
    return {
        "commit_cap_gib": round(job.limit / 2**30, 3),
        "now_commit_gib": round(job.committed_bytes() / 2**30, 3),
        "now_resident_gib": round(job.resident_bytes() / 2**30, 3),
        "peak_commit_gib": round(job.peak_bytes() / 2**30, 3),
        "processes": len(job.pids()),
    }


def _compute_exposure(distinct_tokens: int, tokens_seen: int, n_params: int) -> dict[str, Any]:
    return {
        "distinct_corpus_tokens": int(distinct_tokens),
        "training_tokens_seen": int(tokens_seen),
        "exposure_per_param": round(tokens_seen / max(1, n_params), 3),
        "corpus_epochs_equiv": round(tokens_seen / max(1, distinct_tokens), 3),
    }


def _install_low_mem_validate(val_batch: int = 32) -> None:
    """Keep `lcgrt.train.validate` inside the 5 GiB commit cap on larger graphs."""
    @torch.no_grad()
    def _validate(model, store, device, n=4096, seed=0):
        model.eval()
        rng = np.random.default_rng(seed)
        idx = np.arange(store.n_states) if store.n_states <= n else rng.choice(store.n_states, n, replace=False)
        hits = hard_hits = None
        atom_ok = atom_n = 0
        hard = store.s_n_opt[idx] < store.s_n_legal[idx]
        for i in range(0, len(idx), val_batch):
            b = store.batch(idx[i:i + val_batch], rng, 0.0, device)
            outs = model(b)
            hm = torch.from_numpy(hard[i:i + val_batch]).to(device)
            h = [b["optimal"].gather(1, o["logits"].argmax(-1, keepdim=True)).squeeze(1) for o in outs]
            tot = [int(x.sum()) for x in h]
            hh = [int((x & hm).sum()) for x in h]
            hits = tot if hits is None else [a + c for a, c in zip(hits, tot)]
            hard_hits = hh if hard_hits is None else [a + c for a, c in zip(hard_hits, hh)]
            lab = b["atom_label"]
            known = lab >= 0
            atom_ok += int(((outs[-1]["atom"][known] > 0).long() == lab[known]).sum())
            atom_n += int(known.sum())
        model.train()
        nh = int(hard.sum())
        return {
            "states": len(idx),
            "top1_by_tick": [round(x / len(idx), 4) for x in hits],
            "choice_states": nh,
            "choice_top1_by_tick": [round(x / max(1, nh), 4) for x in hard_hits],
            "atom_acc": round(atom_ok / max(1, atom_n), 4),
        }

    lcgrt_train.validate = _validate


def run_proofnet(args: argparse.Namespace, job: Job | None) -> dict[str, Any]:
    """Run canonical `lcgrt.train` on a soak-02 ProofNet preset."""
    soak_presets.register_all()
    _install_low_mem_validate(val_batch=min(32, args.batch))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    # Count distinct corpus tokens once from packed train split
    store = lcgrt_train.load_split(args.data, "train")
    distinct_toks = int(store.t_n_tok[store.s_thm].sum())
    mean_toks = float(store.t_n_tok[store.s_thm].mean())
    argv = [
        "--data", args.data,
        "--preset", args.preset,
        "--steps", str(args.steps),
        "--batch", str(args.batch),
        "--token-budget", str(args.token_budget),
        "--lr", str(args.lr),
        "--warmup", str(args.warmup),
        "--weight-decay", str(args.weight_decay),
        "--seed", str(args.seed),
        "--device", "cpu",
        "--threads", str(args.threads),
        "--log-every", str(args.log_every),
        "--eval-every", str(args.eval_every),
        "--save-every", str(args.save_every),
        "--guard-every", str(args.guard_every),
        "--min-disk-gib", "5",
        "--allow-battery",
        "--out", str(out),
    ]
    if args.fast_steps:
        argv += ["--fast-steps", str(args.fast_steps)]
    if args.random_depth:
        argv += ["--random-depth", str(args.random_depth[0]), str(args.random_depth[1])]
    if args.no_graph:
        argv.append("--no-graph")

    t0 = time.perf_counter()
    a = lcgrt_train.parser().parse_args(argv)
    a.no_graph = bool(a.no_graph)
    a.graph = not a.no_graph
    cfg = lcgrt_train.preset(a.preset)
    a.width, a.layers = cfg.width, cfg.layers
    rc = lcgrt_train.train(a)
    wall = time.perf_counter() - t0

    # Derive exact training tokens seen from metrics / batch size
    cfg_json = json.loads((out / "config.json").read_text()) if (out / "config.json").exists() else {}
    n_params = cfg_json.get("parameters", {}).get("total", 0)
    tokens_seen = int(round(args.steps * args.batch * mean_toks))
    summary = {
        "runner": "lcgrt.train",
        "preset": args.preset,
        "data": args.data,
        "seed": args.seed,
        "returncode": rc,
        "wall_s": round(wall, 2),
        "n_params": n_params,
        "flops_per_decision_24": round(flops_per_decision(cfg, 24) / 1e6, 3),
        "exposure": _compute_exposure(distinct_toks, tokens_seen, n_params),
        "telemetry": _job_telemetry(job),
        "out": str(out),
    }
    if (out / "metrics.jsonl").exists():
        lines = [json.loads(l) for l in (out / "metrics.jsonl").read_text().splitlines() if l.strip()]
        if lines:
            summary["first_metric"] = lines[0]
            summary["last_metric"] = lines[-1]
    (out / "soak_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def run_tactic_lm(args: argparse.Namespace, job: Job | None) -> dict[str, Any]:
    """Run canonical `lcgrt.tactic_lm` on a soak-02 TacticLM preset."""
    soak_presets.register_all()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    p = lcgrt_tlm.pack(args.data, "train")
    st = lcgrt_tlm.Store(p)
    distinct_toks = int(st.el.sum() + st.dl.sum())
    mean_toks = float((st.el + st.dl).mean())
    argv = [
        "--data", args.data,
        "--preset", args.preset,
        "--steps", str(args.steps),
        "--batch", str(args.batch),
        "--val-batch", str(min(64, args.batch)),
        "--val-items", str(args.val_items),
        "--lr", str(args.lr),
        "--warmup", str(args.warmup),
        "--weight-decay", str(args.weight_decay),
        "--seed", str(args.seed),
        "--device", "cpu",
        "--threads", str(args.threads),
        "--log-every", str(args.log_every),
        "--eval-every", str(args.eval_every),
        "--save-every", str(args.save_every),
        "--guard-every", str(args.guard_every),
        "--min-disk-gib", "5",
        "--allow-battery",
        "--out", str(out),
    ]
    if args.random_depth:
        argv += ["--random-depth", str(args.random_depth[0]), str(args.random_depth[1])]

    t0 = time.perf_counter()
    a = lcgrt_tlm.parser().parse_args(argv)
    a.random_depth = list(a.random_depth) if a.random_depth else None
    rc = lcgrt_tlm.train(a)
    wall = time.perf_counter() - t0

    cfg_json = json.loads((out / "config.json").read_text()) if (out / "config.json").exists() else {}
    n_params = cfg_json.get("parameters", {}).get("total", 0)
    tokens_seen = int(round(args.steps * args.batch * mean_toks))
    summary = {
        "runner": "lcgrt.tactic_lm",
        "preset": args.preset,
        "data": args.data,
        "seed": args.seed,
        "returncode": rc,
        "wall_s": round(wall, 2),
        "n_params": n_params,
        "exposure": _compute_exposure(distinct_toks, tokens_seen, n_params),
        "telemetry": _job_telemetry(job),
        "out": str(out),
    }
    if (out / "metrics.jsonl").exists():
        lines = [json.loads(l) for l in (out / "metrics.jsonl").read_text().splitlines() if l.strip()]
        if lines:
            summary["first_metric"] = lines[0]
            summary["last_metric"] = lines[-1]
    (out / "soak_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def run_ppt(args: argparse.Namespace, job: Job | None) -> dict[str, Any]:
    """Train native `ppt_gym.core.PlasticProofTransformer` on `soak02-ppt` pools.

    Reuses `PlasticProofTransformer`, `supervised_loss`, and `lcgrt.train.save` /
    `load_verified` for SHA-256-verified atomic restartable checkpoints.
    """
    soak_presets.register_all()
    cfg = soak_presets.PPT_SPECS[args.preset]
    data_dir = lcgrt_cfg.DATA_ROOT / args.data
    train_rows = [json.loads(l) for l in (data_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    val_rows = [json.loads(l) for l in (data_dir / "val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    distinct_toks = sum(len(r["goal"].encode("utf-8")) + sum(len(c.encode("utf-8")) for c in r["candidates"]) for r in train_rows)
    mean_toks = distinct_toks / max(1, len(train_rows))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    model = PlasticProofTransformer(cfg)
    n_params = model.parameter_count()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    ident = {"preset": args.preset, "data": args.data, "steps": args.steps, "batch": args.batch,
             "lr": args.lr, "seed": args.seed, "depth": args.fast_steps or 4}
    ident_hash = hashlib.sha256(json.dumps(ident, sort_keys=True).encode()).hexdigest()[:16]
    first = 0
    which, ck = lcgrt_train.load_verified(out, "cpu")
    if ck is not None and ck.get("identity_hash") == ident_hash:
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        first = ck["step"]

    depth = args.fast_steps or 4
    def eval_ppt(rows):
        model.eval()
        top1 = n_ok = pos_scores = neg_scores = 0
        pos_list, neg_list = [], []
        losses_v = []
        with torch.no_grad():
            for r in rows:
                outs = model(r["goal"], r["candidates"], depth=depth, checks_remaining=min(8, max(1, r.get("checks_remaining", 4))), return_all=True)
                losses_v.append(float(supervised_loss(outs, tuple(r["labels"]))))
                lg = outs[-1]["logits"]
                idx = int(lg.argmax().item())
                if r["labels"][idx] == 1:
                    top1 += 1
                n_ok += 1
                for s, y in zip(lg.tolist(), r["labels"]):
                    if y == 1:
                        pos_list.append(s)
                    elif y == 0:
                        neg_list.append(s)
        # AUROC via rank sum
        auc = 0.5
        if pos_list and neg_list:
            combined = np.array(pos_list + neg_list)
            order = np.argsort(combined)
            ranks = np.empty(len(combined)); ranks[order] = np.arange(1, len(combined) + 1)
            np_ = len(pos_list); nn_ = len(neg_list)
            auc = float((ranks[:np_].sum() - np_ * (np_ + 1) / 2) / (np_ * nn_))
        model.train()
        return {
            "loss": round(float(np.mean(losses_v)), 4),
            "top1": round(top1 / max(1, n_ok), 4),
            "auroc": round(auc, 4),
            "n": n_ok,
        }

    t0 = time.perf_counter()
    log = (out / "metrics.jsonl").open("a", encoding="utf-8")
    rng = np.random.default_rng(args.seed)
    # Advance RNG deterministically if resuming
    for _ in range(first):
        rng.integers(0, len(train_rows), args.batch)
    (out / "config.json").write_text(json.dumps({
        "identity": ident, "identity_hash": ident_hash, "model": model.architecture(),
        "train_rows": len(train_rows), "val_rows": len(val_rows), "torch": torch.__version__,
    }, indent=2) + "\n")

    for step in range(first, args.steps):
        p = step / max(1, args.steps)
        lr_now = args.lr * (min(1.0, (step + 1) / max(1, args.warmup)) if step < args.warmup
                            else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))
        for g in opt.param_groups:
            g["lr"] = lr_now
        idxs = rng.integers(0, len(train_rows), args.batch)
        opt.zero_grad(set_to_none=True)
        tot_loss = 0.0
        for i in idxs:
            r = train_rows[int(i)]
            outs = model(
                r["goal"], r["candidates"], depth=depth,
                checks_remaining=min(8, max(1, r.get("checks_remaining", 4))),
                return_all=True,
            )
            lv = supervised_loss(outs, tuple(r["labels"])) / len(idxs)
            lv.backward()
            tot_loss += float(lv.detach())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        done = step + 1
        if done == 1 or done % args.log_every == 0 or done == args.steps:
            row = {"step": done, "loss": round(tot_loss, 4), "lr": lr_now, "unix": int(time.time())}
            if done == 1 or done % args.eval_every == 0 or done == args.steps:
                row["val"] = eval_ppt(val_rows)
            log.write(json.dumps(row) + "\n"); log.flush()
            print(json.dumps(row), flush=True)
        if done % args.save_every == 0 or done == args.steps:
            lcgrt_train.save(out, {
                "model": model.state_dict(), "opt": opt.state_dict(), "step": done,
                "identity": ident, "identity_hash": ident_hash, "config": model.architecture(),
            })
    log.close()
    wall = time.perf_counter() - t0
    digest = lcgrt_train.sha256(out / "latest.pt")
    (out / "complete.json").write_text(json.dumps({"event": "complete", "step": args.steps, "checkpoint_sha256": digest, "wall_s": round(wall, 2)}, indent=2) + "\n")
    tokens_seen = int(round(args.steps * args.batch * mean_toks))
    summary = {
        "runner": "ppt_gym.core",
        "preset": args.preset,
        "data": args.data,
        "seed": args.seed,
        "wall_s": round(wall, 2),
        "n_params": n_params,
        "exposure": _compute_exposure(distinct_toks, tokens_seen, n_params),
        "telemetry": _job_telemetry(job),
        "out": str(out),
    }
    (out / "soak_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("proofnet", "tactic_lm", "ppt"))
    ap.add_argument("--data", required=True)
    ap.add_argument("--preset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--token-budget", type=int, default=64 * 80)
    ap.add_argument("--val-items", type=int, default=512)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--fast-steps", type=int, default=None)
    ap.add_argument("--random-depth", type=int, nargs=2, default=None)
    ap.add_argument("--no-graph", action="store_true")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--ram-cap", default="5G")
    ap.add_argument("--priority", default="idle", choices=("idle", "below_normal"))
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--guard-every", type=int, default=50)
    a = ap.parse_args(argv)
    job = _setup_job(a.ram_cap, a.priority, a.threads)
    if a.mode == "proofnet":
        res = run_proofnet(a, job)
    elif a.mode == "tactic_lm":
        res = run_tactic_lm(a, job)
    else:
        res = run_ppt(a, job)
    print(json.dumps({"event": "soak_summary", **res}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
